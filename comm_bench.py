import argparse
import csv
from typing import Any, Dict, List, Sequence

from obibe import OBIBE
from vobe import VOBE


def measure_serialized_bytes(group: Any, obj: Any) -> int:
    """
    Recursively calculates the exact serialized byte size of cryptographic
    objects, including Charm pairing elements, raw bytes, integers, strings,
    and nested containers (tuples, lists, dicts).
    """
    if obj is None:
        return 0
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, str):
        return len(obj.encode("utf-8"))
    if isinstance(obj, int):
        # 256-bit scalar elements in Zr or standard integers
        return max(32, (obj.bit_length() + 7) // 8)
    if isinstance(obj, (tuple, list, set)):
        return sum(measure_serialized_bytes(group, item) for item in obj)
    if isinstance(obj, dict):
        return sum(
            measure_serialized_bytes(group, k) + measure_serialized_bytes(group, v)
            for k, v in obj.items()
        )

    # Charm-Crypto PairingElement serialization
    try:
        serialized = group.serialize(obj)
        return len(serialized)
    except Exception as exc:
        raise TypeError(f"Unsupported object type for byte measurement: {type(obj)}") from exc


def measure_vobe_communication(
    vobe: VOBE,
    batches: Sequence[int],
    msg_len: int = 32,
) -> List[Dict[str, Any]]:
    """
    Measures the exact byte sizes of all keys, batch ciphertexts, and
    delegation/recovery artifacts in VOBE across varying batch sizes B.
    """
    results: List[Dict[str, Any]] = []
    group = vobe.group

    for b in batches:
        print(f"  [VOBE] Measuring communication sizes for B={b}...", flush=True)
        batch_label = f"comm_vobe_B{b}"
        plaintexts = [bytes([i % 256]) * msg_len for i in range(b)]

        mk, ek, pk = vobe.setup(b)
        ciphertexts = [vobe.encrypt(ek, m_i, batch_label) for m_i in plaintexts]
        rt, tk, wt_list = vobe.delegate(pk, mk, ciphertexts, batch_label)
        tt_list = vobe.transform(pk, tk, wt_list, batch_label)

        # Verify correctness to ensure valid protocol state
        rec_messages = vobe.recover(rt, tt_list)
        assert rec_messages == plaintexts, f"VOBE recovery mismatch at B={b}"

        # Per-item sizes (O(1) constant objects)
        single_ct_bytes = measure_serialized_bytes(group, ciphertexts[0])
        single_wt_bytes = measure_serialized_bytes(group, wt_list[0])
        single_tt_bytes = measure_serialized_bytes(group, tt_list[0])

        # Batch / system-level sizes
        row: Dict[str, Any] = {
            "B": b,
            "PK_bytes": measure_serialized_bytes(group, pk),
            "MK_bytes": measure_serialized_bytes(group, mk),
            "EK_bytes": measure_serialized_bytes(group, ek),
            "CT_single_bytes": single_ct_bytes,
            "CT_batch_bytes": measure_serialized_bytes(group, ciphertexts),
            "RT_bytes": measure_serialized_bytes(group, rt),
            "TK_bytes": measure_serialized_bytes(group, tk),
            "WT_single_bytes": single_wt_bytes,
            "WT_batch_bytes": measure_serialized_bytes(group, wt_list),
            "TT_single_bytes": single_tt_bytes,
            "TT_batch_bytes": measure_serialized_bytes(group, tt_list),
        }
        # Total client <-> server online communication (TK + WT_batch + TT_batch)
        row["Online_Total_bytes"] = row["TK_bytes"] + row["WT_batch_bytes"] + row["TT_batch_bytes"]
        results.append(row)

    return results


def measure_obibe_communication(
    obibe: OBIBE,
    batches: Sequence[int],
) -> List[Dict[str, Any]]:
    """
    Measures the exact byte sizes of all keys, batch headers, and
    delegation/recovery artifacts in O-BIBE across varying batch sizes B.
    """
    results: List[Dict[str, Any]] = []
    group = obibe.group

    for b in batches:
        print(f"  [O-BIBE] Measuring communication sizes for B={b}...", flush=True)
        batch_label = f"comm_obibe_B{b}"
        id_set = [f"user_identity_{i:04d}_B{b}" for i in range(b)]

        mk, ek, pk = obibe.setup(max_batch_size=b)
        ch_list = []
        ck_list = []
        for id_i in id_set:
            ch_i, ck_i = obibe.encaps(ek, id_i, batch_label)
            ch_list.append(ch_i)
            ck_list.append(ck_i)

        dig = obibe.digest(pk, id_set)
        dk = obibe.compute_key(mk, dig, batch_label)
        rk, tk, wt_list = obibe.delegate(pk, dk, ch_list, batch_label)
        tt_list = obibe.transform(pk, tk, wt_list, id_set, batch_label)

        rec_cks = obibe.recover(rk, tt_list)
        assert rec_cks == ck_list, f"O-BIBE recovery mismatch at B={b}"

        row: Dict[str, Any] = {
            "B": b,
            "PK_bytes": measure_serialized_bytes(group, pk),
            "MK_bytes": measure_serialized_bytes(group, mk),
            "EK_bytes": measure_serialized_bytes(group, ek),
            "Dig_bytes": measure_serialized_bytes(group, dig),
            "DK_bytes": measure_serialized_bytes(group, dk),
            "CH_single_bytes": measure_serialized_bytes(group, ch_list[0]),
            "CH_batch_bytes": measure_serialized_bytes(group, ch_list),
            "RK_bytes": measure_serialized_bytes(group, rk),
            "TK_bytes": measure_serialized_bytes(group, tk),
            "WT_single_bytes": measure_serialized_bytes(group, wt_list[0]),
            "WT_batch_bytes": measure_serialized_bytes(group, wt_list),
            "TT_single_bytes": measure_serialized_bytes(group, tt_list[0]),
            "TT_batch_bytes": measure_serialized_bytes(group, tt_list),
        }
        row["Online_Total_bytes"] = row["TK_bytes"] + row["WT_batch_bytes"] + row["TT_batch_bytes"]
        results.append(row)

    return results


def print_vobe_table(results: Sequence[Dict[str, Any]], curve: str) -> None:
    print(f"\n=== VOBE Communication & Storage Size (Curve: {curve}, Unit: Bytes) ===")
    header = (
        f"{'B':>4} | {'PK':>7} | {'MK':>5} | {'EK':>5} | {'CT(B)':>7} | "
        f"{'RT':>6} | {'TK':>5} | {'WT(1)':>6} | {'WT(B)':>7} | "
        f"{'TT(1)':>6} | {'TT(B)':>7} | {'Online(B)':>9}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for r in results:
        print(
            f"{r['B']:>4d} | {r['PK_bytes']:>7d} | {r['MK_bytes']:>5d} | {r['EK_bytes']:>5d} | "
            f"{r['CT_batch_bytes']:>7d} | {r['RT_bytes']:>6d} | "
            f"{r['TK_bytes']:>5d} | {r['WT_single_bytes']:>6d} | {r['WT_batch_bytes']:>7d} | "
            f"{r['TT_single_bytes']:>6d} | {r['TT_batch_bytes']:>7d} | {r['Online_Total_bytes']:>9d}"
        )
    print(sep)


def print_obibe_table(results: Sequence[Dict[str, Any]], curve: str) -> None:
    print(f"\n=== O-BIBE Communication & Storage Size (Curve: {curve}, Unit: Bytes) ===")
    header = (
        f"{'B':>4} | {'PK':>7} | {'DK':>5} | {'CH(B)':>7} | "
        f"{'RK':>5} | {'TK':>5} | {'WT(1)':>6} | {'WT(B)':>7} | "
        f"{'TT(1)':>6} | {'TT(B)':>7} | {'Online(B)':>9}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for r in results:
        print(
            f"{r['B']:>4d} | {r['PK_bytes']:>7d} | {r['DK_bytes']:>5d} | "
            f"{r['CH_batch_bytes']:>7d} | "
            f"{r['RK_bytes']:>5d} | {r['TK_bytes']:>5d} | "
            f"{r['WT_single_bytes']:>6d} | {r['WT_batch_bytes']:>7d} | "
            f"{r['TT_single_bytes']:>6d} | {r['TT_batch_bytes']:>7d} | {r['Online_Total_bytes']:>9d}"
        )
    print(sep)


def print_latex_vobe_table(results: Sequence[Dict[str, Any]]) -> None:
    print("\n--- LaTeX Table Snippet (VOBE Communication Overhead in Bytes) ---")
    print(r"\begin{tabular}{r|rrrrrrrrr}")
    print(r"\hline")
    print(
        r"$B$ & $|\text{PK}|$ & $|\text{CT}(B)|$ & $|\text{RT}|$ & $|\text{TK}|$ & "
        r"$|\text{WT}_i|$ & $|\text{WT}(B)|$ & $|\text{TT}_i|$ & $|\text{TT}(B)|$ & Online Total \\"
    )
    print(r"\hline")
    for r in results:
        print(
            f"{r['B']} & {r['PK_bytes']} & {r['CT_batch_bytes']} & "
            f"{r['RT_bytes']} & {r['TK_bytes']} & {r['WT_single_bytes']} & {r['WT_batch_bytes']} & "
            f"{r['TT_single_bytes']} & {r['TT_batch_bytes']} & {r['Online_Total_bytes']} \\\\"
        )
    print(r"\hline")
    print(r"\end{tabular}")


def export_csv(results: Sequence[Dict[str, Any]], filepath: str) -> None:
    if not results:
        return
    fieldnames = list(results[0].keys())
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"[INFO] Saved communication sizes to '{filepath}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure exact serialized byte sizes for O-BIBE and VOBE")
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=[1, 8, 16, 32, 64, 128],
        help="Batch sizes B to measure (default: 1 8 16 32 64 128)",
    )
    parser.add_argument(
        "--curve",
        type=str,
        default="BN254",
        help="Pairing curve name (default: BN254)",
    )
    parser.add_argument(
        "--msg-len",
        type=int,
        default=32,
        help="Plaintext message byte length for VOBE.Encrypt (default: 32)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    obibe = OBIBE(curve_name=args.curve)
    vobe = VOBE(curve=args.curve)

    print("Measuring O-BIBE communication sizes...", flush=True)
    obibe_res = measure_obibe_communication(obibe, args.batches)
    print("Measuring VOBE communication sizes...", flush=True)
    vobe_res = measure_vobe_communication(vobe, args.batches, msg_len=args.msg_len)

    print_obibe_table(obibe_res, curve=args.curve)
    print_vobe_table(vobe_res, curve=args.curve)
    #print_latex_vobe_table(vobe_res)

    #export_csv(obibe_res, "obibe_comm_sizes.csv")
    #export_csv(vobe_res, "vobe_comm_sizes.csv")


if __name__ == "__main__":
    main()
