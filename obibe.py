import time
from typing import Any, Dict, List, Sequence, Tuple, Union

from charm.toolbox.pairinggroup import G1, G2, PairingGroup, ZR, pair


class OBIBE:
    r"""
    Section 3.2: Outsourced Batched Identity-Based Encryption (O-BIBE).
    Implements Setup, Encaps, Digest, ComputeKey, Decaps, Delegate, Transform, and Recover.
    """

    def __init__(self, curve_name: str = "BN254"):
        self.group = PairingGroup(curve_name)

    def _to_zr(self, val: Union[bytes, str, int, Any]) -> Any:
        """Deterministically maps an identity (ID) or batch label (BL) to an element in Z_p."""
        if isinstance(val, bytes):
            return self.group.hash(val.hex(), ZR)
        if isinstance(val, str):
            return self.group.hash(val, ZR)
        if isinstance(val, int):
            return self.group.init(ZR, val)
        return val
        
    def _poly_from_roots(self, roots: Sequence[Any]) -> List[Any]:
        r"""
        Expands F(x) = \prod_{r \in roots} (x - r) = \sum_{k=0}^{d} f_k x^k
        and returns the coefficient list [f_0, f_1, ..., f_d] in Z_p.
        """
        coeffs = [self.group.init(ZR, 1)]
        for r in roots:
            new_coeffs = [self.group.init(ZR, 0)] * (len(coeffs) + 1)
            for i, c in enumerate(coeffs):
                new_coeffs[i] -= c * r
                new_coeffs[i + 1] += c
            coeffs = new_coeffs
        return coeffs

    def setup(
        self, max_batch_size: int
        ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        r"""
        O-BIBE.Setup(1^\lambda, 1^B) -> (MK, EK, PK)
        """
        if max_batch_size < 1:
            raise ValueError("Maximum batch size B must be at least 1.")

        g = self.group.random(G1)
        g_hat = self.group.random(G2)

        tau = self.group.random(ZR)
        alpha = self.group.random(ZR)
        w = self.group.random(ZR)
        u_prime = self.group.random(ZR)
        h_prime = self.group.random(ZR)

        u = g ** u_prime
        h = g ** h_prime
        u_hat = g_hat ** u_prime
        h_hat = g_hat ** h_prime

        g_w = g ** w
        g_tau_w = g ** (tau * w)
        g_tau = g ** tau
        omega = pair(g, g_hat) ** alpha

        # Precompute [\hat{g}^{\tau^0}, \hat{g}^{\tau^1}, ..., \hat{g}^{\tau^B}]
        g_hat_powers = []
        curr_tau_power = self.group.init(ZR, 1)
        for _ in range(max_batch_size + 1):
            g_hat_powers.append(g_hat ** curr_tau_power)
            curr_tau_power *= tau

        mk = {
            "g": g,
            "g_hat": g_hat,
            "u_hat": u_hat,
            "h_hat": h_hat,
            "alpha": alpha,
            "w": w,
        }
        ek = {
            "g": g,
            "g_hat": g_hat,
            "g_w": g_w,
            "g_tau_w": g_tau_w,
            "u": u,
            "h": h,
            "omega": omega,
        }
        pk = {
            "B": max_batch_size,
            "g": g,
            "g_hat": g_hat,
            "g_tau": g_tau,
            "g_hat_powers": g_hat_powers,
            "u_hat": u_hat,
            "h_hat": h_hat,
        }
        return mk, ek, pk

    def encaps(
        self, ek: Dict[str, Any], identity: Any, batch_label: Any
        ) -> Tuple[Tuple[Any, Any, Any], Any]:
        r"""
        O-BIBE.Encaps(EK, ID, BL) -> (CH = (C_1, C_2, C_3), CK)
        """
        id_zr = self._to_zr(identity)
        bl_zr = self._to_zr(batch_label)

        t = self.group.random(ZR)
        c1 = ek["g"] ** t
        # C_2 = (g^{\tau w})^t * (g^w)^{-ID * t} = g^{(\tau - ID) w t}
        c2 = (ek["g_tau_w"] ** t) * (ek["g_w"] ** (-id_zr * t))
        c3 = ((ek["u"] ** bl_zr) * ek["h"]) ** t

        ch = (c1, c2, c3)
        ck = ek["omega"] ** t
        return ch, ck

    def digest(self, pk: Dict[str, Any], id_set: Sequence[Any]) -> Any:
        r"""
        O-BIBE.Digest(PK, S) -> DIG = \hat{g}^{F_S(\tau)}
        """
        if len(id_set) > pk["B"]:
            raise ValueError(
                f"Set size {len(id_set)} exceeds maximum batch size B={pk['B']}."
            )

        roots = [self._to_zr(idx) for idx in id_set]
        if len(set(roots)) != len(roots):
            raise ValueError("Identity set S must not contain duplicate elements.")

        coeffs = self._poly_from_roots(roots)
        dig = self.group.init(G2, 1)
        for k, f_k in enumerate(coeffs):
            dig *= pk["g_hat_powers"][k] ** f_k
        return dig

    def compute_key(
        self, mk: Dict[str, Any], dig: Any, batch_label: Any
        ) -> Tuple[Any, Any, Any]:
        r"""
        O-BIBE.ComputeKey(MK, DIG, BL) -> DK = (K_1, K_2, y)
        """
        bl_zr = self._to_zr(batch_label)
        r = self.group.random(ZR)
        y = self.group.random(ZR)
        while y == self.group.init(ZR, 0):
            y = self.group.random(ZR)

        g_hat = mk["g_hat"]
        k1 = (
            (g_hat ** mk["alpha"])
            * (dig ** (mk["w"] * y))
            * (((mk["u_hat"] ** bl_zr) * mk["h_hat"]) ** r)
        )
        k2 = g_hat ** r
        return (k1, k2, y)

    def _compute_witness(
        self, pk: Dict[str, Any], id_set: Sequence[Any], target_id: Any
        ) -> Any:
        r"""
        Computes the polynomial witness \pi = \hat{g}^{F_{S \setminus \{ID\}}(\tau)}.
        """
        if len(id_set) > pk["B"]:
            raise ValueError(
                f"Set size {len(id_set)} exceeds maximum batch size B={pk['B']}."
            )

        target_zr = self._to_zr(target_id)
        roots = [self._to_zr(idx) for idx in id_set]
        if len(set(roots)) != len(roots):
            raise ValueError("Identity set S must not contain duplicate elements.")

        remaining_roots = [r for r in roots if r != target_zr]
        if len(remaining_roots) != len(roots) - 1:
            raise ValueError("Target identity ID is not in identity set S.")

        coeffs = self._poly_from_roots(remaining_roots)
        pi = self.group.init(G2, 1)
        for k, f_k in enumerate(coeffs):
            pi *= pk["g_hat_powers"][k] ** f_k
        return pi

    def decaps(
        self,
        pk: Dict[str, Any],
        dk: Tuple[Any, Any, Any],
        id_set: Sequence[Any],
        ch: Tuple[Any, Any, Any],
        identity: Any,
        batch_label: Any,
        ) -> Any:
        r"""
        O-BIBE.Decaps(PK, DK, S, CH, ID, BL) -> CK
        """
        _ = self._to_zr(batch_label)
        k1, k2, y = dk
        c1, c2, c3 = ch
        pi = self._compute_witness(pk, id_set, identity)

        ck = pair(c1, k1) * (pair(c2, pi) ** (-y)) * (pair(c3, k2) ** (-1))
        return ck

    def delegate(
        self,
        pk: Dict[str, Any],
        dk: Tuple[Any, Any, Any],
        ch_list: Sequence[Tuple[Any, Any, Any]],
        batch_label: Any,
        ) -> Tuple[Tuple[Any, Any], Tuple[Any, Any, Any], List[Tuple[Any, Any, Any]]]:
        r"""
        O-BIBE.Delegate(PK, DK, (CH_i)_{i \in U}, BL) -> (RK, TK, (WT_i)_{i \in U})
        """
        if len(ch_list) > pk["B"]:
            raise ValueError(
                f"Batch size {len(ch_list)} exceeds maximum batch size B={pk['B']}."
            )

        k1, k2, y = dk
        bl_zr = self._to_zr(batch_label)

        y1 = self.group.random(ZR)
        while y1 == self.group.init(ZR, 0):
            y1 = self.group.random(ZR)
        z1 = self.group.random(ZR)
        z2 = self.group.random(ZR)

        g_hat = pk["g_hat"]
        rk = (y1, z1)

        v1 = (
            (k1 ** y1)
            * (g_hat ** z1)
            * (((pk["u_hat"] ** bl_zr) * pk["h_hat"]) ** z2)
        )
        v2 = (k2 ** y1) * (g_hat ** z2)
        y_n = y * y1
        tk = (v1, v2, y_n)

        # WT_i = (D_{i,1}, D_{i,2}, D_{i,3}) = CH_i
        wt_list = list(ch_list)
        return rk, tk, wt_list

    def transform(
        self,
        pk: Dict[str, Any],
        tk: Tuple[Any, Any, Any],
        wt_list: Sequence[Tuple[Any, Any, Any]],
        id_list: Sequence[Any],
        batch_label: Any,
        ) -> List[Tuple[Any, Any]]:
        r"""
        O-BIBE.Transform(PK, TK, (WT_i)_{i \in U}, (ID_i)_{i \in U}, BL) -> (TT_i)_{i \in U}
        """
        if len(wt_list) != len(id_list):
            raise ValueError("Length mismatch between work tasks and identity list.")
        if len(id_list) > pk["B"]:
            raise ValueError(
                f"Batch size {len(id_list)} exceeds maximum batch size B={pk['B']}."
            )

        _ = self._to_zr(batch_label)
        v1, v2, y_n = tk
        g_hat = pk["g_hat"]

        tt_list: List[Tuple[Any, Any]] = []
        for wt_i, id_i in zip(wt_list, id_list):
            d1, d2, d3 = wt_i
            pi_i = self._compute_witness(pk, id_list, id_i)

            e1 = pair(d1, v1) * (pair(d2, pi_i) ** (-y_n)) * (pair(d3, v2) ** (-1))
            e2 = pair(d1, g_hat)
            tt_list.append((e1, e2))

        return tt_list

    def recover(
        self,
        rk: Tuple[Any, Any],
        tt_list: Sequence[Tuple[Any, Any]],
        ) -> List[Any]:
        r"""
        O-BIBE.Recover(RK, (TT_i)_{i \in U}) -> (CK_i)_{i \in U}
        """
        y1, z1 = rk
        y1_inv = y1 ** (-1)

        ck_list: List[Any] = []
        for e1, e2 in tt_list:
            ck_i = (e1 * (e2 ** (-z1))) ** y1_inv
            ck_list.append(ck_i)
        return ck_list


# ==============================================================================
# Verification & Benchmark Suite
# ==============================================================================
def run_verification_test(batch_size: int = 8) -> None:
    print(f"=== O-BIBE Section 3.2 Verification & Benchmark (Curve: BN254, B={batch_size}) ===")
    obibe = OBIBE("BN254")

    # 1. Setup
    t0 = time.perf_counter()
    mk, ek, pk = obibe.setup(max_batch_size=batch_size)
    t_setup = (time.perf_counter() - t0) * 1000.0

    # 2. Encaps for B identities under shared BL
    batch_label = "epoch_2026_12_10_block_001"
    id_set = [f"tx_sender_vk_{i}" for i in range(batch_size)]
    ch_list = []
    ck_orig_list = []

    t0 = time.perf_counter()
    for id_i in id_set:
        ch_i, ck_i = obibe.encaps(ek, id_i, batch_label)
        ch_list.append(ch_i)
        ck_orig_list.append(ck_i)
    t_encaps = (time.perf_counter() - t0) * 1000.0

    # 3. Digest & ComputeKey(MK, DIG, BL)
    t0 = time.perf_counter()
    dig = obibe.digest(pk, id_set)
    dk = obibe.compute_key(mk, dig, batch_label)
    t_keygen = (time.perf_counter() - t0) * 1000.0

    # 4. Local Decaps check
    t0 = time.perf_counter()
    ck_local_list = [
        obibe.decaps(pk, dk, id_set, ch_list[i], id_set[i], batch_label)
        for i in range(batch_size)
    ]
    t_decaps = (time.perf_counter() - t0) * 1000.0
    assert ck_orig_list == ck_local_list, "Local Decaps mismatch!"
    print("[PASS] 1. Local Decaps matches original Capsule Keys (CK).")

    # 5. Outsourced Decryption (Delegate -> Transform -> Recover)
    t0 = time.perf_counter()
    rk, tk, wt_list = obibe.delegate(pk, dk, ch_list, batch_label)
    t_delegate = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    tt_list = obibe.transform(pk, tk, wt_list, id_set, batch_label)
    t_transform = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ck_rec_list = obibe.recover(rk, tt_list)
    t_recover = (time.perf_counter() - t0) * 1000.0

    assert ck_orig_list == ck_rec_list, "Outsourced Recover mismatch!"
    print("[PASS] 2. Outsourced Recover matches original Capsule Keys (CK).")

    # 6. Negative test: Mismatched Batch Label rejection
    dk_wrong = obibe.compute_key(mk, dig, "wrong_label")
    ck_wrong_bl = obibe.decaps(pk, dk_wrong, id_set, ch_list[0], id_set[0], "wrong_label")
    assert ck_wrong_bl != ck_orig_list[0], "Security check failed: wrong BL decrypted valid CK!"
    print("[PASS] 3. Mismatched Batch Label rejection verified.")

    print("\n--- Execution Time Summary (ms) ---")
    print(f"Setup (B={batch_size})         : {t_setup:8.2f} ms")
    print(f"Encaps (total {batch_size})    : {t_encaps:8.2f} ms")
    print(f"Digest + ComputeKey : {t_keygen:8.2f} ms")
    print(f"Local Decaps (all)  : {t_decaps:8.2f} ms")
    print(f"Client Delegate     : {t_delegate:8.2f} ms")
    print(f"Server Transform    : {t_transform:8.2f} ms")
    print(f"Client Recover      : {t_recover:8.2f} ms")


if __name__ == "__main__":
    run_verification_test(batch_size=8)
