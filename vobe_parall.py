import argparse
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from charm.toolbox.pairinggroup import pair

from primitives import H_id, SKE
from vobe import BOT, VOBE, _to_bytes

_CHARM_TAG = "__CHARM_SERIALIZED__"

# Worker-local global state initialized once per worker process
_WORKER_VOBE: Optional[VOBE] = None
_WORKER_PK_OB_CACHE: Dict[Tuple[int, bytes], Dict[str, Any]] = {}


def _pack_charm(group: Any, obj: Any) -> Any:
    """Recursively converts Charm PairingElements into picklable byte tuples."""
    if obj is None or isinstance(obj, (bytes, bytearray, str, int, float, bool)):
        return obj
    if isinstance(obj, tuple):
        return tuple(_pack_charm(group, item) for item in obj)
    if isinstance(obj, list):
        return [_pack_charm(group, item) for item in obj]
    if isinstance(obj, dict):
        return {k: _pack_charm(group, v) for k, v in obj.items()}

    # Charm-Crypto PairingElement serialization
    return (_CHARM_TAG, group.serialize(obj))


def _unpack_charm(group: Any, obj: Any) -> Any:
    """Recursively restores Charm PairingElements from serialized byte tuples."""
    if obj is None or isinstance(obj, (bytes, bytearray, str, int, float, bool)):
        return obj
    if isinstance(obj, tuple):
        if len(obj) == 2 and obj[0] == _CHARM_TAG:
            return group.deserialize(obj[1])
        return tuple(_unpack_charm(group, item) for item in obj)
    if isinstance(obj, list):
        return [_unpack_charm(group, item) for item in obj]
    if isinstance(obj, dict):
        return {k: _unpack_charm(group, v) for k, v in obj.items()}
    return obj


def _chunk_list(items: Sequence[Any], num_chunks: int) -> List[List[Any]]:
    """Splits a sequence into at most num_chunks balanced contiguous chunks."""
    n = len(items)
    if n == 0:
        return []
    k = max(1, min(num_chunks, n))
    chunk_size = math.ceil(n / k)
    return [list(items[i : i + chunk_size]) for i in range(0, n, chunk_size)]


def _init_worker(curve: str) -> None:
    """Initializes a persistent VOBE instance inside each worker process."""
    global _WORKER_VOBE, _WORKER_PK_OB_CACHE
    _WORKER_VOBE = VOBE(curve=curve)
    _WORKER_PK_OB_CACHE = {}


def _get_unpacked_pk_ob(group: Any, packed_pk_ob: Dict[str, Any]) -> Dict[str, Any]:
    """Deserializes pk_ob once per (B, g_hat) key and caches it in worker memory."""
    cache_key = (packed_pk_ob["B"], packed_pk_ob["g_hat"][1])
    cached = _WORKER_PK_OB_CACHE.get(cache_key)
    if cached is None:
        cached = _unpack_charm(group, packed_pk_ob)
        _WORKER_PK_OB_CACHE[cache_key] = cached
    return cached


def _worker_verify_ots_chunk(
    packed_ots_g: Any,
    bl_bytes: bytes,
    packed_chunk: List[Tuple[int, Any]],
) -> List[Tuple[int, bool, Optional[bytes], bytes, bytes]]:
    """
    Worker task for per-ciphertext OTS verification (used in Decrypt and Delegate).
    Returns (idx, is_valid, ots_id, vk_bytes, signed_msg) per ciphertext.
    """
    assert _WORKER_VOBE is not None, "Worker VOBE instance is not initialized."
    group = _WORKER_VOBE.group
    ots_g = _unpack_charm(group, packed_ots_g)
    ots = _WORKER_VOBE._get_ots(ots_g)

    results: List[Tuple[int, bool, Optional[bytes], bytes, bytes]] = []
    for idx, packed_ct in packed_chunk:
        ct = _unpack_charm(group, packed_ct)
        msg_to_verify = _WORKER_VOBE._ots_message(
            bl_bytes, ct["ch_ob"], ct["ct_ske"], ct["eta"], ct["s_tf"]
        )
        vk_bytes = ots.serialize_vk(ct["vk_ots"])
        if not ots.verify(ct["vk_ots"], msg_to_verify, ct["sigma"]):
            results.append((idx, False, None, vk_bytes, msg_to_verify))
        else:
            ots_id = H_id(vk_bytes)
            results.append((idx, True, ots_id, vk_bytes, msg_to_verify))
    return results


def _worker_decaps_decrypt_chunk(
    packed_pk_ob: Dict[str, Any],
    s_ext: bytes,
    packed_dk_ob: Any,
    valid_ids: List[bytes],
    bl_bytes: bytes,
    packed_chunk: List[Tuple[int, bytes, Any, bytes]],
) -> List[Tuple[int, Optional[bytes]]]:
    """Worker task for Step 3 of VOBE.Decrypt: decapsulates CK_OB and decrypts CT_SKE."""
    assert _WORKER_VOBE is not None, "Worker VOBE instance is not initialized."
    group = _WORKER_VOBE.group
    pk_ob = _get_unpacked_pk_ob(group, packed_pk_ob)
    dk_ob = _unpack_charm(group, packed_dk_ob)

    results: List[Tuple[int, Optional[bytes]]] = []
    for idx, ots_id, packed_ch_ob, ct_ske in packed_chunk:
        ch_ob = _unpack_charm(group, packed_ch_ob)
        ck_ob = _WORKER_VOBE.obibe.decaps(
            pk_ob, dk_ob, valid_ids, ch_ob, ots_id, bl_bytes
        )
        k_sym = _WORKER_VOBE._derive_symmetric_key(s_ext, ck_ob, ots_id, bl_bytes)
        pt = SKE.decrypt(k_sym, ct_ske)
        results.append((idx, pt))
    return results


def _worker_transform_chunk(
    packed_pk_ob: Dict[str, Any],
    packed_tk: Any,
    all_ids: List[bytes],
    packed_chunk: List[Tuple[Any, bytes]],
) -> List[Any]:
    """
    Worker task for server-side VOBE.Transform over a chunk of (WT_{i,OB}, ID_i)
    using the complete valid identity set S (all_ids) for witness computation.
    """
    assert _WORKER_VOBE is not None, "Worker VOBE instance is not initialized."
    group = _WORKER_VOBE.group
    obibe = _WORKER_VOBE.obibe
    pk_ob = _get_unpacked_pk_ob(group, packed_pk_ob)
    v1, v2, y_n = _unpack_charm(group, packed_tk)
    g_hat = pk_ob["g_hat"]

    packed_tt_chunk: List[Any] = []
    for packed_wt_ob, id_i in packed_chunk:
        d1, d2, d3 = _unpack_charm(group, packed_wt_ob)
        pi_i = obibe._compute_witness(pk_ob, all_ids, id_i)

        e1 = pair(d1, v1) * (pair(d2, pi_i) ** (-y_n)) * (pair(d3, v2) ** (-1))
        e2 = pair(d1, g_hat)
        packed_tt_chunk.append(_pack_charm(group, (e1, e2)))

    return packed_tt_chunk


def _worker_recover_chunk(
    packed_rk_ob: Any,
    packed_tt_chunk: List[Any],
) -> List[Any]:
    """Worker task for O-BIBE.Recover over a chunk of transformed tokens TT_i."""
    assert _WORKER_VOBE is not None, "Worker VOBE instance is not initialized."
    group = _WORKER_VOBE.group
    rk_ob = _unpack_charm(group, packed_rk_ob)
    tt_chunk = _unpack_charm(group, packed_tt_chunk)
    ck_chunk = _WORKER_VOBE.obibe.recover(rk_ob, tt_chunk)
    return _pack_charm(group, ck_chunk)


class _PreverifiedOTSProxy:
    """Proxy object serving pre-verified OTS signature outcomes to VOBE.delegate."""

    def __init__(self, base_ots: Any, verified_map: Dict[Tuple[bytes, bytes], bool]):
        self._base_ots = base_ots
        self._verified_map = verified_map

    def verify(self, vk: Any, message: bytes, signature: Any) -> bool:
        key = (self._base_ots.serialize_vk(vk), message)
        if key in self._verified_map:
            return self._verified_map[key]
        return self._base_ots.verify(vk, message, signature)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base_ots, name)


class _PrecomputedOBIBERecoverProxy:
    """Proxy object serving parallel-recovered O-BIBE capsule keys to VOBE.recover."""

    def __init__(self, base_obibe: Any, precomputed_cks: List[Any]):
        self._base_obibe = base_obibe
        self._precomputed_cks = precomputed_cks

    def recover(self, rk: Tuple[Any, Any], tt_list: Sequence[Tuple[Any, Any]]) -> List[Any]:
        if len(tt_list) == len(self._precomputed_cks):
            return self._precomputed_cks
        return self._base_obibe.recover(rk, tt_list)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base_obibe, name)


class ParallelVOBE(VOBE):
    r"""
    Parallelized VOBE wrapper preserving vobe.py and obibe.py untouched.
    - Parallelizes per-ciphertext verification & decryption in VOBE.Decrypt.
    - Parallelizes per-ciphertext OTS signature verification in VOBE.Delegate.
    - Parallelizes server-side work task transformation in VOBE.Transform.
    - Parallelizes O-BIBE capsule key recovery in VOBE.Recover.
    """

    def __init__(
        self,
        curve: str = "BN254",
        max_workers: Optional[int] = None,
        min_batch_threshold: int = 8,
    ):
        super().__init__(curve=curve)
        self.curve = curve
        self.max_workers = max_workers or (os.cpu_count() or 4)
        self.min_batch_threshold = min_batch_threshold

        # Use 'spawn' context so PBC/GMP C memory state in parent never collides with workers
        ctx = mp.get_context("spawn")
        self._pool = ProcessPoolExecutor(
            max_workers=self.max_workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(self.curve,),
        )

    def shutdown(self, wait: bool = True) -> None:
        """Cleanly terminates worker processes."""
        self._pool.shutdown(wait=wait)

    def __enter__(self) -> "ParallelVOBE":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.shutdown(wait=True)

    def _parallel_verify_ots(
        self,
        ots_g: Any,
        ciphertexts: Sequence[Dict[str, Any]],
        bl_bytes: bytes,
    ) -> List[Tuple[int, bool, Optional[bytes], bytes, bytes]]:
        """Dispatches per-ciphertext OTS signature verification across worker chunks."""
        packed_ots_g = _pack_charm(self.group, ots_g)
        indexed_cts = [(idx, _pack_charm(self.group, ct)) for idx, ct in enumerate(ciphertexts)]
        verify_chunks = _chunk_list(indexed_cts, self.max_workers)

        verify_futures = [
            self._pool.submit(_worker_verify_ots_chunk, packed_ots_g, bl_bytes, chunk)
            for chunk in verify_chunks
        ]

        outcomes: List[Tuple[int, bool, Optional[bytes], bytes, bytes]] = []
        for fut in verify_futures:
            outcomes.extend(fut.result())
        return outcomes

    def decrypt(
        self,
        pk: Dict[str, Any],
        mk: Dict[str, Any],
        ciphertexts: Sequence[Dict[str, Any]],
        batch_label: Union[str, bytes],
    ) -> List[Optional[bytes]]:
        r"""
        Parallel VOBE.Decrypt across ciphertexts using worker chunks.
        """
        num_cts = len(ciphertexts)
        if num_cts == 0 or num_cts > pk["B"]:
            raise ValueError(f"Batch size must be between 1 and B={pk['B']}.")

        if num_cts < self.min_batch_threshold or self.max_workers <= 1:
            return super().decrypt(pk, mk, ciphertexts, batch_label)

        bl_bytes = _to_bytes(batch_label)
        messages: List[Optional[bytes]] = [BOT] * num_cts

        # 1. Parallel OTS signature verification across chunks
        outcomes = self._parallel_verify_ots(pk["ots_g"], ciphertexts, bl_bytes)

        valid_indices: List[int] = []
        valid_ids: List[bytes] = []
        seen_ids: Set[bytes] = set()

        for idx, is_valid, ots_id, _, _ in outcomes:
            if not is_valid or ots_id is None or ots_id in seen_ids:
                messages[idx] = BOT
                continue
            seen_ids.add(ots_id)
            valid_indices.append(idx)
            valid_ids.append(ots_id)

        if not valid_indices:
            return messages

        # 2. Sequential digest and delegation key derivation over valid identity set S
        dig = self.obibe.digest(pk["pk_ob"], valid_ids)
        dk_ob = self.obibe.compute_key(mk, dig, bl_bytes)

        if len(valid_indices) < self.min_batch_threshold:
            for idx, ots_id in zip(valid_indices, valid_ids):
                ct = ciphertexts[idx]
                ck_ob = self.obibe.decaps(
                    pk["pk_ob"], dk_ob, valid_ids, ct["ch_ob"], ots_id, bl_bytes
                )
                k_sym = self._derive_symmetric_key(pk["s_ext"], ck_ob, ots_id, bl_bytes)
                messages[idx] = SKE.decrypt(k_sym, ct["ct_ske"])
            return messages

        # 3. Parallel decapsulation and symmetric decryption across chunks
        packed_pk_ob = _pack_charm(self.group, pk["pk_ob"])
        packed_dk_ob = _pack_charm(self.group, dk_ob)
        decaps_items = [
            (idx, ots_id, _pack_charm(self.group, ciphertexts[idx]["ch_ob"]), ciphertexts[idx]["ct_ske"])
            for idx, ots_id in zip(valid_indices, valid_ids)
        ]
        decaps_chunks = _chunk_list(decaps_items, self.max_workers)

        decaps_futures = [
            self._pool.submit(
                _worker_decaps_decrypt_chunk,
                packed_pk_ob,
                pk["s_ext"],
                packed_dk_ob,
                valid_ids,
                bl_bytes,
                chunk,
            )
            for chunk in decaps_chunks
        ]

        for fut in decaps_futures:
            for idx, pt in fut.result():
                messages[idx] = pt

        return messages

    def delegate(
        self,
        pk: Dict[str, Any],
        mk: Dict[str, Any],
        ciphertexts: Sequence[Dict[str, Any]],
        batch_label: Union[str, bytes],
    ) -> Tuple[Any, Any, List[Tuple[Any, Dict[str, Any]]]]:
        r"""
        Parallel VOBE.Delegate: verifies per-ciphertext OTS signatures in parallel,
        then derives (RT, TK, WT_list) using exact VOBE.delegate logic.
        """
        num_cts = len(ciphertexts)
        if num_cts == 0 or num_cts > pk["B"]:
            raise ValueError(f"Batch size must be between 1 and B={pk['B']}.")

        if num_cts < self.min_batch_threshold or self.max_workers <= 1:
            return super().delegate(pk, mk, ciphertexts, batch_label)

        bl_bytes = _to_bytes(batch_label)
        outcomes = self._parallel_verify_ots(pk["ots_g"], ciphertexts, bl_bytes)

        verified_map: Dict[Tuple[bytes, bytes], bool] = {
            (vk_bytes, msg_bytes): is_valid
            for _, is_valid, _, vk_bytes, msg_bytes in outcomes
        }

        base_ots = self._get_ots(pk["ots_g"])
        proxy_ots = _PreverifiedOTSProxy(base_ots, verified_map)

        orig_get_ots = self._get_ots
        try:
            self._get_ots = lambda _ots_g: proxy_ots  # type: ignore[method-assign]
            return super().delegate(pk, mk, ciphertexts, batch_label)
        finally:
            self._get_ots = orig_get_ots  # type: ignore[method-assign]

    def transform(
        self,
        pk: Dict[str, Any],
        tk: Any,
        wt_list: Sequence[Tuple[Any, Dict[str, Any]]],
        batch_label: Union[str, bytes],
    ) -> List[Tuple[Any, Any]]:
        r"""
        Parallel server-side VOBE.Transform across work tasks (WT_i)_{i \in U}.
        """
        if not wt_list or tk is None:
            return []

        if len(wt_list) < self.min_batch_threshold or self.max_workers <= 1:
            return super().transform(pk, tk, wt_list, batch_label)

        _ = _to_bytes(batch_label)
        ots = self._get_ots(pk["ots_g"])

        # Compute full valid identity set S = (ID_i)_{i \in U} required for witness polynomials
        all_ids = [H_id(ots.serialize_vk(vk_ots)) for _, vk_ots in wt_list]
        packed_items = [
            (_pack_charm(self.group, wt_ob), id_i)
            for (wt_ob, _), id_i in zip(wt_list, all_ids)
        ]

        packed_pk_ob = _pack_charm(self.group, pk["pk_ob"])
        packed_tk = _pack_charm(self.group, tk)
        wt_chunks = _chunk_list(packed_items, self.max_workers)

        futures = [
            self._pool.submit(_worker_transform_chunk, packed_pk_ob, packed_tk, all_ids, chunk)
            for chunk in wt_chunks
        ]

        tt_list: List[Tuple[Any, Any]] = []
        for fut in futures:
            packed_tt_chunk = fut.result()
            tt_list.extend(_unpack_charm(self.group, packed_tt_chunk))

        return tt_list

    def recover(
        self,
        rt: Any,
        tt_list: Sequence[Tuple[Any, Any]],
    ) -> List[Optional[bytes]]:
        r"""
        Parallel VOBE.Recover: recovers O-BIBE capsule keys in G_T across workers,
        then completes tag verification and SKE decryption via VOBE.recover.
        """
        if rt is None or not tt_list:
            return super().recover(rt, tt_list)

        if len(tt_list) < self.min_batch_threshold or self.max_workers <= 1:
            return super().recover(rt, tt_list)

        # Extract O-BIBE recovery key rk_ob = (y1, z1) from RT structure
        if isinstance(rt, dict):
            rk_ob = rt.get("rk_ob") if "rk_ob" in rt else rt.get("rk")
        elif isinstance(rt, (tuple, list)) and len(rt) > 0:
            rk_ob = rt[0]
        else:
            rk_ob = None

        if rk_ob is None:
            return super().recover(rt, tt_list)

        packed_rk_ob = _pack_charm(self.group, rk_ob)
        packed_tt_list = [_pack_charm(self.group, tt) for tt in tt_list]
        tt_chunks = _chunk_list(packed_tt_list, self.max_workers)

        futures = [
            self._pool.submit(_worker_recover_chunk, packed_rk_ob, chunk)
            for chunk in tt_chunks
        ]

        ck_list: List[Any] = []
        for fut in futures:
            packed_ck_chunk = fut.result()
            ck_list.extend(_unpack_charm(self.group, packed_ck_chunk))

        orig_obibe = self.obibe
        try:
            self.obibe = _PrecomputedOBIBERecoverProxy(orig_obibe, ck_list)  # type: ignore[assignment]
            return super().recover(rt, tt_list)
        finally:
            self.obibe = orig_obibe


# ==============================================================================
# CLI Argument Parser & Speedup Benchmark Suite
# ==============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Sequential vs. Parallel VOBE (Decrypt, Delegate, Transform, Recover)."
    )
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=[1, 8, 16, 32, 64, 128],
        help="Batch sizes B to benchmark (default: 1 8 16 32 64 128)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes (default: all logical CPU cores)",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=8,
        help="Minimum batch size threshold to dispatch tasks to worker pool (default: 8)",
    )
    return parser.parse_args()


def run_parallel_benchmark(
    batches: Sequence[int] = (1, 8, 16, 32, 64, 128),
    max_workers: Optional[int] = None,
    min_batch_threshold: int = 8,
) -> None:
    if not batches:
        raise ValueError("At least one batch size must be provided.")
    if any(b < 1 for b in batches):
        raise ValueError("All batch sizes must be positive integers (>= 1).")

    num_workers = max_workers or (os.cpu_count() or 4)
    print(f"=== Sequential vs. Parallel VOBE Benchmark (BN254, Workers={num_workers}) ===")

    seq_vobe = VOBE("BN254")
    with ParallelVOBE(
        "BN254",
        max_workers=num_workers,
        min_batch_threshold=min_batch_threshold,
    ) as par_vobe:
        # Warm up worker pool once before timing using minimal threshold batch size
        warmup_b = max(1, min_batch_threshold)
        mk_w, ek_w, pk_w = par_vobe.setup(warmup_b)
        cts_w = [par_vobe.encrypt(ek_w, b"warmup", "warmup_bl") for _ in range(warmup_b)]
        rt_w, tk_w, wt_w = par_vobe.delegate(pk_w, mk_w, cts_w, "warmup_bl")
        _ = par_vobe.decrypt(pk_w, mk_w, cts_w, "warmup_bl")
        tt_w = par_vobe.transform(pk_w, tk_w, wt_w, "warmup_bl")
        _ = par_vobe.recover(rt_w, tt_w)

        header = (
            f"{'B':>4} | "
            f"{'Seq Dec':>8} {'Par Dec':>8} {'Spd':>6} | "
            f"{'Seq Del':>8} {'Par Del':>8} {'Spd':>6} | "
            f"{'Seq Trf':>8} {'Par Trf':>8} {'Spd':>6} | "
            f"{'Seq Rec':>8} {'Par Rec':>8} {'Spd':>6}"
        )
        sep = "-" * len(header)
        print(sep)
        print(header)
        print(sep)

        for b in batches:
            batch_label = f"par_bench_B{b}"
            plaintexts = [f"Payload #{i} for parallel VOBE test".encode("utf-8") for i in range(b)]

            mk, ek, pk = seq_vobe.setup(b)
            ciphertexts = [seq_vobe.encrypt(ek, m_i, batch_label) for m_i in plaintexts]

            # 1. Sequential vs Parallel Decrypt
            t0 = time.perf_counter()
            seq_dec = seq_vobe.decrypt(pk, mk, ciphertexts, batch_label)
            t_seq_dec = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            par_dec = par_vobe.decrypt(pk, mk, ciphertexts, batch_label)
            t_par_dec = (time.perf_counter() - t0) * 1000.0
            assert seq_dec == par_dec == plaintexts, f"Parallel Decrypt mismatch at B={b}"

            # 2. Sequential vs Parallel Delegate
            t0 = time.perf_counter()
            seq_rt, seq_tk, seq_wt_list = seq_vobe.delegate(pk, mk, ciphertexts, batch_label)
            t_seq_del = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            par_rt, par_tk, par_wt_list = par_vobe.delegate(pk, mk, ciphertexts, batch_label)
            t_par_del = (time.perf_counter() - t0) * 1000.0

            # 3. Sequential vs Parallel Transform
            t0 = time.perf_counter()
            seq_tt = seq_vobe.transform(pk, seq_tk, seq_wt_list, batch_label)
            t_seq_trf = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            par_tt = par_vobe.transform(pk, par_tk, par_wt_list, batch_label)
            t_par_trf = (time.perf_counter() - t0) * 1000.0

            # 4. Sequential vs Parallel Recover
            t0 = time.perf_counter()
            seq_rec = seq_vobe.recover(seq_rt, seq_tt)
            t_seq_rec = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            par_rec = par_vobe.recover(par_rt, par_tt)
            t_par_rec = (time.perf_counter() - t0) * 1000.0

            assert seq_rec == par_rec == plaintexts, f"Parallel Recover mismatch at B={b}"

            spd_dec = t_seq_dec / t_par_dec if t_par_dec > 0 else 0.0
            spd_del = t_seq_del / t_par_del if t_par_del > 0 else 0.0
            spd_trf = t_seq_trf / t_par_trf if t_par_trf > 0 else 0.0
            spd_rec = t_seq_rec / t_par_rec if t_par_rec > 0 else 0.0

            print(
                f"{b:>4d} | "
                f"{t_seq_dec:>8.2f} {t_par_dec:>8.2f} {spd_dec:>5.2f}x | "
                f"{t_seq_del:>8.2f} {t_par_del:>8.2f} {spd_del:>5.2f}x | "
                f"{t_seq_trf:>8.2f} {t_par_trf:>8.2f} {spd_trf:>5.2f}x | "
                f"{t_seq_rec:>8.2f} {t_par_rec:>8.2f} {spd_rec:>5.2f}x"
            )
        print(sep)


if __name__ == "__main__":
    args = parse_args()
    run_parallel_benchmark(
        batches=args.batches,
        max_workers=args.workers,
        min_batch_threshold=args.threshold,
    )
