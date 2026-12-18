import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from charm.toolbox.pairinggroup import G1

from obibe import OBIBE
from ots import SchnorrOTS_PreComp
from primitives import (
    LAMBDA_BYTES,
    PRF,
    SKE,
    TCRHash,
    TF,
    TWO_LAMBDA_BYTES,
    H_id,
    RandomnessExtractor,
    pack_bytes,
)

# Failure sentinels distinguishing invalid input ciphertexts (\bot) from server tampering (\bot^*)
BOT = None
SERVER_BOT = "⊥*"


def _to_bytes(val: Union[str, bytes]) -> bytes:
    if isinstance(val, bytes):
        return val
    if isinstance(val, str):
        return val.encode("utf-8")
    raise TypeError(f"Expected str or bytes, got {type(val).__name__}")


def _serialize_ch(group: Any, ch_ob: Tuple[Any, Any, Any]) -> bytes:
    """Deterministically serializes an O-BIBE ciphertext header CH_OB = (C1, C2, C3)."""
    c1, c2, c3 = ch_ob
    return pack_bytes(
        group.serialize(c1),
        group.serialize(c2),
        group.serialize(c3),
    )


class VOBE:
    r"""
    Section 4.2: Verifiable Outsourced Broadcast Encryption (VOBE).
    Implements Setup, Encrypt, Decrypt, Delegate, Transform, and Recover.
    """

    def __init__(self, curve: str = "BN254"):
        self.obibe = OBIBE(curve)
        self.group = self.obibe.group
        self._ots_cache: Dict[bytes, SchnorrOTS_PreComp] = {}

    def _get_ots(self, g_elem: Any) -> SchnorrOTS_PreComp:
        """Returns a cached SchnorrOTS_PreComp instance for the given generator."""
        g_bytes = self.group.serialize(g_elem)
        ots = self._ots_cache.get(g_bytes)
        if ots is None:
            ots = SchnorrOTS_PreComp(self.group, g=g_elem)
            self._ots_cache[g_bytes] = ots
        return ots

    def _ots_message(
        self,
        bl_bytes: bytes,
        ch_ob: Tuple[Any, Any, Any],
        ct_ske: bytes,
        eta: bytes,
        s_tf: bytes,
    ) -> bytes:
        """Packs (BL || CH_OB || CT_SKE || eta || s) for OTS signing and verification."""
        return pack_bytes(
            bl_bytes,
            _serialize_ch(self.group, ch_ob),
            ct_ske,
            eta,
            s_tf,
        )

    def _derive_symmetric_key(
        self,
        s_ext: bytes,
        ck_ob: Any,
        ots_id: bytes,
        bl_bytes: bytes,
    ) -> bytes:
        """Computes K = PRF(Ext_r(CK_OB), ID || BL) (256-bit key for AES-256-CTR)."""
        k_ext = RandomnessExtractor.extract(self.group, s_ext, ck_ob)
        return PRF(k_ext, ots_id, bl_bytes)

    def _compute_tag(
        self,
        s_tf: bytes,
        ck_ob: Any,
        ots_id: bytes,
        bl_bytes: bytes,
    ) -> bytes:
        """Computes eta = TF_s(CK_OB || ID || BL) using the per-ciphertext TCR seed s."""
        return TF(
            s_tf,
            self.group.serialize(ck_ob),
            ots_id,
            bl_bytes,
        )

    def setup(self, max_batch_size: int) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        r"""
        VOBE.Setup(1^\lambda, 1^B) -> (MK, EK, PK)
        """
        mk_ob, ek_ob, pk_ob = self.obibe.setup(max_batch_size=max_batch_size)
        s_ext = RandomnessExtractor.setup()  # 256-bit (32-byte) seed r for Ext_r

        # Ensure ots_g is a valid non-identity generator in G1
        identity_g1 = self.group.init(G1)
        candidate_g = ek_ob.get("g") if isinstance(ek_ob, dict) else None
        if candidate_g is None or candidate_g == identity_g1:
            ots_g = self.group.random(G1)
        else:
            ots_g = candidate_g

        # Sanity-check that OTS keygen produces distinct serialized verification keys
        ots = self._get_ots(ots_g)
        vk_probe_1, _ = ots.keygen()
        vk_probe_2, _ = ots.keygen()
        if ots.serialize_vk(vk_probe_1) == ots.serialize_vk(vk_probe_2):
            raise RuntimeError(
                "SchnorrOTS_PreComp produced identical serialized verification keys; "
                "check keygen() and serialize_vk() in ots.py."
            )

        mk = mk_ob
        ek = {
            "B": max_batch_size,
            "ek_ob": ek_ob,
            "s_ext": s_ext,
            "ots_g": ots_g,
        }
        pk = {
            "B": max_batch_size,
            "pk_ob": pk_ob,
            "s_ext": s_ext,
            "ots_g": ots_g,
        }
        return mk, ek, pk

    def encrypt(
        self,
        ek: Dict[str, Any],
        message: Union[str, bytes],
        batch_label: Union[str, bytes],
        ) -> Dict[str, Any]:
        r"""
        VOBE.Encrypt(EK, M, BL) -> CT = (VK_OTS, CH_OB, CT_SKE, eta, s, sigma)
        """
        bl_bytes = _to_bytes(batch_label)

        # 1. Generate OTS keypair (SK_OTS, VK_OTS) and derive ID = HF(VK_OTS)
        ots = self._get_ots(ek["ots_g"])
        vk_ots, sk_ots = ots.keygen()
        ots_id = H_id(ots.serialize_vk(vk_ots))

        # 2. O-BIBE.Encaps(EK_OB, ID, BL) -> (CH_OB, CK_OB), derive K, sample s <- S_TCR, compute eta
        ch_ob, ck_ob = self.obibe.encaps(ek["ek_ob"], ots_id, bl_bytes)
        k_sym = self._derive_symmetric_key(ek["s_ext"], ck_ob, ots_id, bl_bytes)
        s_tf = TCRHash.setup()  # Fresh 128-bit (16-byte) TCR seed s per ciphertext
        eta = self._compute_tag(s_tf, ck_ob, ots_id, bl_bytes)

        # 3. Encrypt message M under K and sign (BL || CH_OB || CT_SKE || eta || s)
        ct_ske = SKE.encrypt(k_sym, message)
        sigma = ots.sign(sk_ots, self._ots_message(bl_bytes, ch_ob, ct_ske, eta, s_tf))

        # 4. Output ciphertext CT
        return {
            "vk_ots": vk_ots,
            "ch_ob": ch_ob,
            "ct_ske": ct_ske,
            "eta": eta,
            "s_tf": s_tf,
            "sigma": sigma,
        }

    def decrypt(
        self,
        pk: Dict[str, Any],
        mk: Dict[str, Any],
        ciphertexts: Sequence[Dict[str, Any]],
        batch_label: Union[str, bytes],
    ) -> List[Optional[bytes]]:
        r"""
        VOBE.Decrypt(PK, MK, (CT_i)_{i \in [B]}, BL) -> (M_i)_{i \in [B]}
        """
        num_cts = len(ciphertexts)
        if num_cts == 0 or num_cts > pk["B"]:
            raise ValueError(f"Batch size must be between 1 and B={pk['B']}.")

        bl_bytes = _to_bytes(batch_label)
        ots = self._get_ots(pk["ots_g"])

        messages: List[Optional[bytes]] = [BOT] * num_cts
        valid_indices: List[int] = []
        valid_ids: List[bytes] = []
        seen_ids: Set[bytes] = set()

        # 1. Verify OTS signature over (BL || CH_{i,OB} || CT_{i,SKE} || eta_i || s_i) for i \in [B]
        for idx, ct in enumerate(ciphertexts):
            msg_to_verify = self._ots_message(
                bl_bytes, ct["ch_ob"], ct["ct_ske"], ct["eta"], ct["s_tf"]
            )
            if not ots.verify(ct["vk_ots"], msg_to_verify, ct["sigma"]):
                messages[idx] = BOT
                continue

            ots_id = H_id(ots.serialize_vk(ct["vk_ots"]))
            if ots_id in seen_ids:
                messages[idx] = BOT
                continue

            seen_ids.add(ots_id)
            valid_indices.append(idx)
            valid_ids.append(ots_id)

        if not valid_indices:
            return messages

        # 2. Compute DIG and DK_OB over valid identity set S
        dig = self.obibe.digest(pk["pk_ob"], valid_ids)
        dk_ob = self.obibe.compute_key(mk, dig, bl_bytes)

        # 3. Decapsulate CK_{i,OB}, derive K_i, and decrypt CT_{i,SKE} for i \in U
        for idx, ots_id in zip(valid_indices, valid_ids):
            ct = ciphertexts[idx]
            ck_ob = self.obibe.decaps(
                pk["pk_ob"], dk_ob, valid_ids, ct["ch_ob"], ots_id, bl_bytes
            )
            k_sym = self._derive_symmetric_key(pk["s_ext"], ck_ob, ots_id, bl_bytes)
            messages[idx] = SKE.decrypt(k_sym, ct["ct_ske"])

        # 4. Output (M_i)_{i \in [B]}
        return messages

    def delegate(
        self,
        pk: Dict[str, Any],
        mk: Dict[str, Any],
        ciphertexts: Sequence[Dict[str, Any]],
        batch_label: Union[str, bytes],
    ) -> Tuple[Dict[str, Any], Any, List[Tuple[Any, Dict[str, Any]]]]:
        r"""
        VOBE.Delegate(PK, MK, (CT_i)_{i \in [B]}, BL) -> (RT, TK, (WT_i)_{i \in U})
        """
        num_cts = len(ciphertexts)
        if num_cts == 0 or num_cts > pk["B"]:
            raise ValueError(f"Batch size must be between 1 and B={pk['B']}.")

        bl_bytes = _to_bytes(batch_label)
        ots = self._get_ots(pk["ots_g"])

        valid_indices: List[int] = []
        valid_ids: List[bytes] = []
        valid_chs: List[Tuple[Any, Any, Any]] = []
        seen_ids: Set[bytes] = set()

        # 1. Verify OTS signature over (BL || CH_{i,OB} || CT_{i,SKE} || eta_i || s_i) for i \in [B]
        for idx, ct in enumerate(ciphertexts):
            msg_to_verify = self._ots_message(
                bl_bytes, ct["ch_ob"], ct["ct_ske"], ct["eta"], ct["s_tf"]
            )
            if not ots.verify(ct["vk_ots"], msg_to_verify, ct["sigma"]):
                continue

            ots_id = H_id(ots.serialize_vk(ct["vk_ots"]))
            if ots_id in seen_ids:
                continue

            seen_ids.add(ots_id)
            valid_indices.append(idx)
            valid_ids.append(ots_id)
            valid_chs.append(ct["ch_ob"])

        if not valid_indices:
            rt = {
                "batch_len": num_cts,
                "s_ext": pk["s_ext"],
                "rk_ob": None,
                "records": [],
                "bl": bl_bytes,
            }
            return rt, None, []

        # 2. Compute DIG and DK_OB over valid identity set S
        dig = self.obibe.digest(pk["pk_ob"], valid_ids)
        dk_ob = self.obibe.compute_key(mk, dig, bl_bytes)

        # 3. Generate O-BIBE delegation tokens (RK_OB, TK_OB, (WT_{i,OB})_{i \in U})
        rk_ob, tk_ob, wt_ob_list = self.obibe.delegate(
            pk["pk_ob"], dk_ob, valid_chs, bl_bytes
        )

        # 4. Construct RT = (RK_OB, (ID_i, CT_{i,SKE}, eta_i, s_i)_{i \in U}, BL), TK, and WT_i
        records = [
            {
                "index": idx,
                "id": ots_id,
                "ct_ske": ciphertexts[idx]["ct_ske"],
                "eta": ciphertexts[idx]["eta"],
                "s_tf": ciphertexts[idx]["s_tf"],
            }
            for idx, ots_id in zip(valid_indices, valid_ids)
        ]

        rt = {
            "batch_len": num_cts,
            "s_ext": pk["s_ext"],
            "rk_ob": rk_ob,
            "records": records,
            "bl": bl_bytes,
        }
        tk = tk_ob
        wt_list = [
            (wt_ob, ciphertexts[idx]["vk_ots"])
            for wt_ob, idx in zip(wt_ob_list, valid_indices)
        ]

        # 5. Output (RT, TK, (WT_i)_{i \in U})
        return rt, tk, wt_list

    def transform(
        self,
        pk: Dict[str, Any],
        tk: Any,
        wt_list: Sequence[Tuple[Any, Dict[str, Any]]],
        batch_label: Union[str, bytes],
    ) -> List[Tuple[Any, Any]]:
        r"""
        VOBE.Transform(PK, TK, (WT_i)_{i \in U}, BL) -> (TT_i)_{i \in U}
        """
        if not wt_list or tk is None:
            return []

        bl_bytes = _to_bytes(batch_label)
        ots = self._get_ots(pk["ots_g"])

        # 1. Compute ID_i = HF(VK_{i,OTS}) for all i \in U
        id_list = [H_id(ots.serialize_vk(vk_ots)) for _, vk_ots in wt_list]
        wt_ob_list = [wt_ob for wt_ob, _ in wt_list]

        # 2. Obtain (TT_{i,OB})_{i \in U} from O-BIBE.Transform
        tt_list = self.obibe.transform(
            pk["pk_ob"], tk, wt_ob_list, id_list, bl_bytes
        )

        # 3. Output (TT_i)_{i \in U}
        return tt_list

    def recover(
        self,
        rt: Dict[str, Any],
        tt_list: Sequence[Tuple[Any, Any]],
    ) -> List[Union[bytes, str, None]]:
        r"""
        VOBE.Recover(RT, (TT_i)_{i \in U}) -> (M_i)_{i \in [B]} \in M_{\bot^*}^B
        """
        batch_len = rt["batch_len"]
        messages: List[Union[bytes, str, None]] = [BOT] * batch_len

        records = rt["records"]
        if not records:
            return messages

        if len(tt_list) != len(records):
            for rec in records:
                messages[rec["index"]] = SERVER_BOT
            return messages

        # 1. Recover capsule keys (CK_{i,OB})_{i \in U} <- O-BIBE.Recover(RK_OB, (TT_{i,OB})_{i \in U})
        ck_ob_list = self.obibe.recover(rt["rk_ob"], list(tt_list))
        bl_bytes = rt["bl"]
        s_ext = rt["s_ext"]

        # 2. Verify eta_i == TF_{s_i}(CK_{i,OB} || ID_i || BL) and decrypt M_i for i \in U
        for rec, ck_ob in zip(records, ck_ob_list):
            idx = rec["index"]
            ots_id = rec["id"]

            eta_prime = self._compute_tag(rec["s_tf"], ck_ob, ots_id, bl_bytes)
            if eta_prime != rec["eta"]:
                messages[idx] = SERVER_BOT
                continue

            k_sym = self._derive_symmetric_key(s_ext, ck_ob, ots_id, bl_bytes)
            pt = SKE.decrypt(k_sym, rec["ct_ske"])
            messages[idx] = pt if pt is not None else SERVER_BOT

        # 3. Output (M_i)_{i \in [B]}
        return messages


# ==============================================================================
# Verification & Benchmark Suite
# ==============================================================================
def run_vobe_tests() -> None:
    B = 8
    print(f"=== VOBE Section 4.2 Verification & Benchmark (Curve: BN254, B={B}) ===")
    vobe = VOBE("BN254")

    # 1. Setup
    t0 = time.perf_counter()
    mk, ek, pk = vobe.setup(B)
    t_setup = (time.perf_counter() - t0) * 1000.0
    assert len(pk["s_ext"]) == TWO_LAMBDA_BYTES, "s_ext must be 256 bits (32 bytes)."
    assert "s_tf" not in pk, "TCR seed s_i must be sampled per ciphertext, not in Setup."

    batch_label = "epoch_2026_12_10_batch_01"
    plaintexts = [f"Secret broadcast payload #{i} for Sejong Univ.".encode("utf-8") for i in range(B)]

    # 2. Encrypt B ciphertexts independently under shared BL
    t0 = time.perf_counter()
    ciphertexts = [vobe.encrypt(ek, m_i, batch_label) for m_i in plaintexts]
    t_encrypt = (time.perf_counter() - t0) * 1000.0

    # Verify independent OTS keys, fresh per-ciphertext 128-bit TCR seeds, and tag lengths
    ots = vobe._get_ots(pk["ots_g"])
    vk_hashes = [H_id(ots.serialize_vk(ct["vk_ots"])) for ct in ciphertexts]
    tcr_seeds = [ct["s_tf"] for ct in ciphertexts]
    assert len(set(vk_hashes)) == B, "Each VOBE.Encrypt call must generate a fresh OTS keypair."
    assert len(set(tcr_seeds)) == B, "Each VOBE.Encrypt call must sample a fresh TCR seed s_i."
    assert len(ciphertexts[0]["s_tf"]) == LAMBDA_BYTES, "TCR seed s_i must be 128 bits (16 bytes)."
    assert len(ciphertexts[0]["eta"]) == LAMBDA_BYTES, "TCR tag eta_i must be 128 bits (16 bytes)."
    assert len(ciphertexts[0]["ct_ske"]) == SKE.IV_BYTES + len(plaintexts[0])
    print("[PASS] 1. Fresh OTS keypair, per-ciphertext TCR seed s_i, and 128-bit tag verified.")

    # 3. Direct VOBE.Decrypt
    t0 = time.perf_counter()
    dec_messages = vobe.decrypt(pk, mk, ciphertexts, batch_label)
    t_decrypt = (time.perf_counter() - t0) * 1000.0
    assert dec_messages == plaintexts, "VOBE.Decrypt failed to recover original plaintexts."
    print("[PASS] 2. VOBE.Decrypt recovered all B plaintexts accurately.")

    # 4. Outsourced VOBE.Delegate -> VOBE.Transform -> VOBE.Recover
    t0 = time.perf_counter()
    rt, tk, wt_list = vobe.delegate(pk, mk, ciphertexts, batch_label)
    t_delegate = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    tt_list = vobe.transform(pk, tk, wt_list, batch_label)
    t_transform = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    rec_messages = vobe.recover(rt, tt_list)
    t_recover = (time.perf_counter() - t0) * 1000.0
    assert rec_messages == plaintexts, "VOBE.Recover failed to recover original plaintexts."
    print("[PASS] 3. Outsourced VOBE.Delegate -> Transform -> Recover verified.")

    # 5. Verifiability Test: Malicious cloud server tampers with TT_1
    tampered_tt = list(tt_list)
    e1, e2 = tampered_tt[1]
    tampered_tt[1] = (e1 * e2, e2)
    rec_tampered = vobe.recover(rt, tampered_tt)
    assert rec_tampered[1] == SERVER_BOT, "Tampered TT_1 must yield SERVER_BOT (⊥*)."
    assert rec_tampered[0] == plaintexts[0] and rec_tampered[2:] == plaintexts[2:]
    print("[PASS] 4. Cloud server tampering on TT_1 detected (yielded ⊥* without affecting valid items).")

    # 6. CCA / OTS Integrity Test: Ciphertext index 2 or 3 modified prior to Decrypt/Delegate
    tampered_cts = list(ciphertexts)
    bad_ct = dict(tampered_cts[2])
    bad_ct["ct_ske"] = bad_ct["ct_ske"][:-1] + bytes([bad_ct["ct_ske"][-1] ^ 0xFF])
    tampered_cts[2] = bad_ct

    bad_seed_ct = dict(tampered_cts[3])
    bad_seed_ct["s_tf"] = bytes([bad_seed_ct["s_tf"][0] ^ 0xFF]) + bad_seed_ct["s_tf"][1:]
    tampered_cts[3] = bad_seed_ct

    dec_partial = vobe.decrypt(pk, mk, tampered_cts, batch_label)
    assert dec_partial[2] is BOT and dec_partial[3] is BOT and dec_partial[0] == plaintexts[0]

    rt_p, tk_p, wt_p = vobe.delegate(pk, mk, tampered_cts, batch_label)
    tt_p = vobe.transform(pk, tk_p, wt_p, batch_label)
    rec_partial = vobe.recover(rt_p, tt_p)
    assert rec_partial[2] is BOT and rec_partial[3] is BOT and rec_partial[0] == plaintexts[0]
    print("[PASS] 5. Tampered CT_SKE or TCR seed s_i rejected as ⊥ by OTS verification.")

    print("\n--- VOBE Execution Time Summary (ms) ---")
    print(f"Setup (B={B})           : {t_setup:8.2f} ms")
    print(f"Encrypt (all {B})       : {t_encrypt:8.2f} ms")
    print(f"Decrypt (all {B})       : {t_decrypt:8.2f} ms")
    print(f"Client Delegate (all) : {t_delegate:8.2f} ms")
    print(f"Server Transform (all): {t_transform:8.2f} ms")
    print(f"Client Recover (all)  : {t_recover:8.2f} ms")


if __name__ == "__main__":
    run_vobe_tests()
