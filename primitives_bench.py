import argparse
import csv
import hashlib
import hmac
import inspect
import os
import statistics
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from charm.core.math.pairing import hashPair
from charm.toolbox.pairinggroup import G1, G2, GT, ZR, PairingGroup, pair
from charm.toolbox.symcrypto import SymmetricCryptoAbstraction

from ots import SchnorrOTS, SchnorrOTS_PreComp

try:
    import primitives as prim
    HAS_PRIMITIVES = True
except ImportError:
    HAS_PRIMITIVES = False

try:
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    HAS_CRYPTOGRAPHY = True
except ImportError:
    HAS_CRYPTOGRAPHY = False

try:
    from Crypto.Cipher import AES as PyCryptoAES
    HAS_PYCRYPTODOME = True
except ImportError:
    HAS_PYCRYPTODOME = False


def benchmark_op(
    name: str,
    category: str,
    fn: Callable[[], Any],
    iters: int = 200,
    warmup: int = 20,
) -> Dict[str, Any]:
    """
    Measures single-invocation latency (in milliseconds) for a given
    cryptographic operation over `iters` iterations.
    """
    for _ in range(warmup):
        fn()

    samples_ms: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = statistics.mean(samples_ms)
    return {
        "operation": name,
        "category": category,
        "iters": iters,
        "mean_ms": mean_ms,
    }


def _resolve_primitive(names: Sequence[str]) -> Optional[Callable[..., Any]]:
    """Finds the first callable attribute matching `names` (case-insensitive) in `primitives.py`."""
    if not HAS_PRIMITIVES:
        return None
    attr_map = {attr.lower(): attr for attr in dir(prim)}
    for name in names:
        exact = getattr(prim, name, None)
        if callable(exact):
            return exact
        matched = attr_map.get(name.lower())
        if matched is not None:
            fn = getattr(prim, matched, None)
            if callable(fn):
                return fn
    return None


def _build_ske_callables(
    sample_key: bytes,
    sample_msg: bytes,
) -> Tuple[Callable[[], Any], Callable[[], Any], str]:
    """
    Resolves SKE encrypt/decrypt callables from `primitives.py` (whether defined as
    module-level functions or a class), falling back to `cryptography`, `pycryptodome`,
    or Charm's built-in `SymmetricCryptoAbstraction` (AES-CTR).
    """
    # 1. Check module-level functions in primitives.py
    enc_fn = _resolve_primitive(
        [
            "SKE_Encrypt",
            "ske_encrypt",
            "SKE_Enc",
            "ske_enc",
            "encrypt_ske",
            "sym_encrypt",
            "aes_ctr_encrypt",
            "aes_encrypt",
        ]
    )
    dec_fn = _resolve_primitive(
        [
            "SKE_Decrypt",
            "ske_decrypt",
            "SKE_Dec",
            "ske_dec",
            "decrypt_ske",
            "sym_decrypt",
            "aes_ctr_decrypt",
            "aes_decrypt",
        ]
    )
    if enc_fn and dec_fn:
        ct = enc_fn(sample_key, sample_msg)
        assert dec_fn(sample_key, ct) == sample_msg, "primitives SKE round-trip failed"
        return (
            lambda: enc_fn(sample_key, sample_msg),
            lambda: dec_fn(sample_key, ct),
            "primitives.py functions",
        )

    # 2. Check class-based SKE in primitives.py (e.g., SymmetricEncryption / SKE)
    if HAS_PRIMITIVES:
        for attr_name in dir(prim):
            obj = getattr(prim, attr_name)
            if inspect.isclass(obj) and any(
                k in attr_name.lower() for k in ("ske", "sym", "aes", "cipher")
            ):
                try:
                    inst = obj()
                except TypeError:
                    try:
                        inst = obj(sample_key)
                    except Exception:
                        continue
                if hasattr(inst, "encrypt") and hasattr(inst, "decrypt"):
                    try:
                        ct = inst.encrypt(sample_key, sample_msg)
                        assert inst.decrypt(sample_key, ct) == sample_msg
                        return (
                            lambda: inst.encrypt(sample_key, sample_msg),
                            lambda: inst.decrypt(sample_key, ct),
                            f"primitives.{attr_name}",
                        )
                    except TypeError:
                        ct = inst.encrypt(sample_msg)
                        assert inst.decrypt(ct) == sample_msg
                        return (
                            lambda: inst.encrypt(sample_msg),
                            lambda: inst.decrypt(ct),
                            f"primitives.{attr_name}",
                        )

    # 3. Check `cryptography` library
    if HAS_CRYPTOGRAPHY:
        def _c_enc() -> bytes:
            iv = os.urandom(16)
            cipher = Cipher(algorithms.AES(sample_key), modes.CTR(iv))
            enc = cipher.encryptor()
            return iv + enc.update(sample_msg) + enc.finalize()

        def _c_dec(ct_bytes: bytes) -> bytes:
            iv, body = ct_bytes[:16], ct_bytes[16:]
            cipher = Cipher(algorithms.AES(sample_key), modes.CTR(iv))
            dec = cipher.decryptor()
            return dec.update(body) + dec.finalize()

        ct = _c_enc()
        assert _c_dec(ct) == sample_msg
        return _c_enc, (lambda: _c_dec(ct)), "cryptography (AES-256-CTR)"

    # 4. Check `pycryptodome` library
    if HAS_PYCRYPTODOME:
        def _p_enc() -> bytes:
            iv = os.urandom(16)
            cipher = PyCryptoAES.new(sample_key, PyCryptoAES.MODE_CTR, nonce=b"", initial_value=iv)
            return iv + cipher.encrypt(sample_msg)

        def _p_dec(ct_bytes: bytes) -> bytes:
            iv, body = ct_bytes[:16], ct_bytes[16:]
            cipher = PyCryptoAES.new(sample_key, PyCryptoAES.MODE_CTR, nonce=b"", initial_value=iv)
            return cipher.decrypt(body)

        ct = _p_enc()
        assert _p_dec(ct) == sample_msg
        return _p_enc, (lambda: _p_dec(ct)), "pycryptodome (AES-256-CTR)"

    # 5. Built-in Charm SymmetricCryptoAbstraction (always available in Charm)
    sym = SymmetricCryptoAbstraction(sample_key)
    ct = sym.encrypt(sample_msg)
    assert sym.decrypt(ct) == sample_msg
    return (
        lambda: sym.encrypt(sample_msg),
        lambda: sym.decrypt(ct),
        "Charm SymmetricCryptoAbstraction",
    )


def run_micro_benchmarks(
    curve: str = "BN254",
    iters: int = 200,
    msg_len: int = 32,
) -> List[Dict[str, Any]]:
    """
    Runs micro-benchmarks for:
      1. Elementary pairing-group operations on `curve`
      2. Symmetric hash, PRF, and randomness extractor primitives
      3. Symmetric-key encryption (SKE)
      4. Standard SchnorrOTS vs. fixed-base precomputed SchnorrOTS_PreComp
    """
    group = PairingGroup(curve)
    results: List[Dict[str, Any]] = []

    lambda_bytes = getattr(prim, "LAMBDA_BYTES", 16) if HAS_PRIMITIVES else 16
    two_lambda_bytes = getattr(prim, "TWO_LAMBDA_BYTES", 32) if HAS_PRIMITIVES else 32

    # Prepare random group elements and scalars
    g1 = group.random(G1)
    g1_b = group.random(G1)
    g2 = group.random(G2)
    g2_b = group.random(G2)
    gt = pair(g1, g2)
    gt_b = pair(g1_b, g2_b)

    scalars = [group.random(ZR) for _ in range(iters + 50)]
    idx = 0

    def next_scalar() -> Any:
        nonlocal idx
        val = scalars[idx % len(scalars)]
        idx += 1
        return val

    # Fixed-base precomputed G1 generator
    g1_pp = group.deserialize(group.serialize(g1))
    g1_pp.initPP()

    sample_msg = os.urandom(msg_len)
    sample_prf_key = os.urandom(lambda_bytes)       # 16 bytes (128-bit lambda)
    sample_salt = os.urandom(lambda_bytes)          # 16 bytes (128-bit salt)
    sample_ske_key = os.urandom(two_lambda_bytes)   # 32 bytes (256-bit AES key)

    # ------------------------------------------------------------------
    # 1. Algebraic Group Operations
    # ------------------------------------------------------------------
    print(f"1/4 Measuring algebraic group operations on {curve}...", flush=True)
    results.append(
        benchmark_op("Pairing e(G1, G2)", "Group", lambda: pair(g1, g2), iters=iters)
    )
    results.append(
        benchmark_op("Exp in G1 (standard)", "Group", lambda: g1 ** next_scalar(), iters=iters)
    )
    results.append(
        benchmark_op("Exp in G1 (precomputed)", "Group", lambda: g1_pp ** next_scalar(), iters=iters)
    )
    results.append(
        benchmark_op("Exp in G2", "Group", lambda: g2 ** next_scalar(), iters=iters)
    )
    results.append(
        benchmark_op("Exp in GT", "Group", lambda: gt ** next_scalar(), iters=iters)
    )
    results.append(
        benchmark_op("Mul in G1", "Group", lambda: g1 * g1_b, iters=iters * 5)
    )
    results.append(
        benchmark_op("Mul in G2", "Group", lambda: g2 * g2_b, iters=iters * 5)
    )
    results.append(
        benchmark_op("Mul in GT", "Group", lambda: gt * gt_b, iters=iters * 5)
    )
    results.append(
        benchmark_op(
            "Hash to Zr (SHA256->Zr)",
            "Hash",
            lambda: group.init(ZR, int.from_bytes(hashlib.sha256(sample_msg).digest(), "big")),
            iters=iters * 5,
        )
    )

    # ------------------------------------------------------------------
    # 2. Symmetric Hash, PRF, and Extractor Primitives
    # ------------------------------------------------------------------
    print("2/4 Measuring symmetric hash, PRF, and extractor primitives...", flush=True)
    h_id_fn = _resolve_primitive(["H_id", "h_id"])
    results.append(
        benchmark_op(
            "H_id (256-bit)",
            "Symmetric",
            (lambda: h_id_fn(sample_msg))
            if h_id_fn
            else (lambda: hashlib.sha256(b"H_id||" + sample_msg).digest()),
            iters=iters * 10,
        )
    )

    h_tag_fn = _resolve_primitive(["H_tag", "h_tag"])
    results.append(
        benchmark_op(
            "H_tag (128-bit)",
            "Symmetric",
            (lambda: h_tag_fn(sample_msg))
            if h_tag_fn
            else (lambda: hashlib.sha256(b"H_tag||" + sample_msg).digest()[:16]),
            iters=iters * 10,
        )
    )

    prf_fn = _resolve_primitive(["PRF", "prf"])
    results.append(
        benchmark_op(
            "PRF (HMAC-SHA256)",
            "Symmetric",
            (lambda: prf_fn(sample_prf_key, sample_msg))
            if prf_fn
            else (lambda: hmac.new(sample_prf_key, sample_msg, hashlib.sha256).digest()),
            iters=iters * 10,
        )
    )

    ext_fn = _resolve_primitive(["Ext", "extract", "hkdf_extract"])
    if ext_fn:
        try:
            ext_fn(sample_salt, sample_msg)
            ext_salt = sample_salt
        except ValueError:
            ext_salt = os.urandom(two_lambda_bytes)
            ext_fn(ext_salt, sample_msg)
    else:
        ext_salt = sample_salt

    results.append(
        benchmark_op(
            "Ext (HKDF-Extract)",
            "Symmetric",
            (lambda: ext_fn(ext_salt, sample_msg))
            if ext_fn
            else (lambda: hmac.new(ext_salt, sample_msg, hashlib.sha256).digest()),
            iters=iters * 10,
        )
    )

    # ------------------------------------------------------------------
    # 3. SKE Operations
    # ------------------------------------------------------------------
    ske_enc_call, ske_dec_call, ske_backend = _build_ske_callables(sample_ske_key, sample_msg)
    print(f"3/4 Measuring SKE ({msg_len}B, backend: {ske_backend})...", flush=True)
    results.append(
        benchmark_op(f"SKE.Encrypt ({msg_len}B)", "SKE", ske_enc_call, iters=iters * 10)
    )
    results.append(
        benchmark_op(f"SKE.Decrypt ({msg_len}B)", "SKE", ske_dec_call, iters=iters * 10)
    )

    # ------------------------------------------------------------------
    # 4. Schnorr OTS (Standard vs. Precomputed)
    # ------------------------------------------------------------------
    print("4/4 Measuring SchnorrOTS and SchnorrOTS_PreComp...", flush=True)
    shared_g = group.random(G1)

    ots_std = SchnorrOTS(group, g=shared_g)
    vk_std, ssk_std = ots_std.keygen()
    sig_std = ots_std.sign(ssk_std, sample_msg, allow_reuse_for_bench=True)
    assert ots_std.verify(vk_std, sample_msg, sig_std), "SchnorrOTS self-check failed"

    results.append(
        benchmark_op("OTS.KeyGen (std)", "OTS", lambda: ots_std.keygen(), iters=iters)
    )
    results.append(
        benchmark_op(
            "OTS.Sign (std)",
            "OTS",
            lambda: ots_std.sign(ssk_std, sample_msg, allow_reuse_for_bench=True),
            iters=iters,
        )
    )
    results.append(
        benchmark_op(
            "OTS.Verify (std)",
            "OTS",
            lambda: ots_std.verify(vk_std, sample_msg, sig_std),
            iters=iters,
        )
    )

    ots_pp = SchnorrOTS_PreComp(group, g=shared_g)
    vk_pp, ssk_pp = ots_pp.keygen()
    sig_pp = ots_pp.sign(ssk_pp, sample_msg, allow_reuse_for_bench=True)
    assert ots_pp.verify(vk_pp, sample_msg, sig_pp), "SchnorrOTS_PreComp self-check failed"

    results.append(
        benchmark_op("OTS.KeyGen (precomp)", "OTS", lambda: ots_pp.keygen(), iters=iters)
    )
    results.append(
        benchmark_op(
            "OTS.Sign (precomp)",
            "OTS",
            lambda: ots_pp.sign(ssk_pp, sample_msg, allow_reuse_for_bench=True),
            iters=iters,
        )
    )
    results.append(
        benchmark_op(
            "OTS.Verify (precomp)",
            "OTS",
            lambda: ots_pp.verify(vk_pp, sample_msg, sig_pp),
            iters=iters,
        )
    )

    return results


def print_console_table(results: Sequence[Dict[str, Any]], curve: str) -> None:
    print(f"\n=== Cryptographic Primitive Micro-Benchmark (Curve: {curve}) ===")
    header = f"{'Operation':<26} | {'Category':<9} | {'Iters':>6} | {'Mean (ms)':>10}"
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for r in results:
        print(
            f"{r['operation']:<26} | "
            f"{r['category']:<9} | "
            f"{r['iters']:>6d} | "
            f"{r['mean_ms']:>10.3f}"
        )
    print(sep)


def print_latex_table(results: Sequence[Dict[str, Any]]) -> None:
    print("\n--- LaTeX Table Snippet (Elementary Operation Latency) ---")
    print(r"\begin{tabular}{l|l|r}")
    print(r"\hline")
    print(r"Category & Operation & Mean (ms) \\")
    print(r"\hline")
    for r in results:
        op_tex = r["operation"].replace("_", r"\_")
        print(f"{r['category']} & {op_tex} & {r['mean_ms']:.3f} \\\\")
    print(r"\hline")
    print(r"\end{tabular}")


def export_csv(results: Sequence[Dict[str, Any]], filepath: str) -> None:
    if not results:
        return
    fieldnames = ["operation", "category", "iters", "mean_ms"]
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "operation": r["operation"],
                    "category": r["category"],
                    "iters": r["iters"],
                    "mean_ms": f"{r['mean_ms']:.3f}",
                }
            )
    print(f"\n[INFO] Micro-benchmark results saved to '{filepath}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Elementary Cryptographic Operation Micro-Benchmark")
    parser.add_argument(
        "--curve",
        type=str,
        default="BN254",
        help="Pairing curve name supported by Charm (default: BN254)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=200,
        help="Base iteration count for group/OTS operations (default: 200)",
    )
    parser.add_argument(
        "--msg-len",
        type=int,
        default=32,
        help="Plaintext message byte length for SKE benchmark (default: 32)",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="micro_bench_results.csv",
        help="Output CSV file path (default: micro_bench_results.csv)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_micro_benchmarks(curve=args.curve, iters=args.iters, msg_len=args.msg_len)
    print_console_table(results, curve=args.curve)
    #print_latex_table(results)
    #if args.csv:
    #    export_csv(results, args.csv)


if __name__ == "__main__":
    print("[START] Initializing micro_bench.py...", flush=True)
    main()
