import argparse
import csv
import statistics
import time
from typing import Any, Dict, List, Sequence

from obibe import OBIBE


def benchmark_single_batch(
    obibe: OBIBE,
    batch_size: int,
    trials: int = 5,
    warmup: bool = True,
) -> Dict[str, Any]:
    """
    Runs correctness checks and multi-trial timing benchmarks for O-BIBE (Section 3.2)
    at a given batch size B.
    Note: 'encaps' measures the single-invocation average latency of O-BIBE.Encaps,
    whereas batch-level operations measure the full batch of size B.
    """
    metrics: Dict[str, List[float]] = {
        "setup": [],
        "encaps": [],
        "digest": [],
        "compute_key": [],
        "decaps": [],
        "delegate": [],
        "transform": [],
        "recover": [],
        "client_outsourced": [],
        "speedup": [],
    }

    total_runs = trials + (1 if warmup else 0)

    for run_idx in range(total_runs):
        is_warmup = warmup and (run_idx == 0)
        batch_label = f"obibe_bench_B{batch_size}_run{run_idx}"
        id_set = [f"user_identity_{i:04d}_B{batch_size}" for i in range(batch_size)]

        # 1. O-BIBE.Setup
        t0 = time.perf_counter()
        mk, ek, pk = obibe.setup(max_batch_size=batch_size)
        t_setup = (time.perf_counter() - t0) * 1000.0

        # 2. O-BIBE.Encaps (single invocation average across B identities)
        ch_list = []
        ck_orig_list = []
        t0 = time.perf_counter()
        for id_i in id_set:
            ch_i, ck_i = obibe.encaps(ek, id_i, batch_label)
            ch_list.append(ch_i)
            ck_orig_list.append(ck_i)
        t_encaps = ((time.perf_counter() - t0) * 1000.0) / batch_size

        # 3. O-BIBE.Digest
        t0 = time.perf_counter()
        dig = obibe.digest(pk, id_set)
        t_digest = (time.perf_counter() - t0) * 1000.0

        # 4. O-BIBE.ComputeKey
        t0 = time.perf_counter()
        dk = obibe.compute_key(mk, dig, batch_label)
        t_compute_key = (time.perf_counter() - t0) * 1000.0

        # 5. O-BIBE.Decaps (Direct local decapsulation for all B items)
        t0 = time.perf_counter()
        ck_local_list = [
            obibe.decaps(pk, dk, id_set, ch_list[i], id_set[i], batch_label)
            for i in range(batch_size)
        ]
        t_decaps = (time.perf_counter() - t0) * 1000.0
        assert ck_local_list == ck_orig_list, f"O-BIBE.Decaps mismatch at B={batch_size}"

        # 6. O-BIBE.Delegate (Client-side delegation for batch B)
        t0 = time.perf_counter()
        rk, tk, wt_list = obibe.delegate(pk, dk, ch_list, batch_label)
        t_delegate = (time.perf_counter() - t0) * 1000.0

        # 7. O-BIBE.Transform (Cloud server transformation for batch B)
        t0 = time.perf_counter()
        tt_list = obibe.transform(pk, tk, wt_list, id_set, batch_label)
        t_transform = (time.perf_counter() - t0) * 1000.0

        # 8. O-BIBE.Recover (Client-side capsule key recovery for batch B)
        t0 = time.perf_counter()
        ck_rec_list = obibe.recover(rk, tt_list)
        t_recover = (time.perf_counter() - t0) * 1000.0
        assert ck_rec_list == ck_orig_list, f"O-BIBE.Recover mismatch at B={batch_size}"

        if is_warmup:
            continue

        # In O-BIBE, Digest and ComputeKey are shared by both local and outsourced flows.
        # ClientOut compares outsourced client work (Delegate + Recover) against local Decaps.
        t_client_out = t_delegate + t_recover
        speedup = t_decaps / t_client_out if t_client_out > 0.0 else 0.0

        metrics["setup"].append(t_setup)
        metrics["encaps"].append(t_encaps)
        metrics["digest"].append(t_digest)
        metrics["compute_key"].append(t_compute_key)
        metrics["decaps"].append(t_decaps)
        metrics["delegate"].append(t_delegate)
        metrics["transform"].append(t_transform)
        metrics["recover"].append(t_recover)
        metrics["client_outsourced"].append(t_client_out)
        metrics["speedup"].append(speedup)

    summary: Dict[str, Any] = {"B": batch_size, "trials": trials}
    for key, values in metrics.items():
        summary[f"{key}_mean"] = statistics.mean(values)
        summary[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0

    return summary


def print_console_table(results: Sequence[Dict[str, Any]], curve: str, trials: int) -> None:
    """Prints a formatted O-BIBE benchmark summary table to stdout."""
    print(f"\n=== O-BIBE Multi-Batch Benchmark Results (Curve: {curve}, Trials: {trials}) ===")
    print("Note: Encaps shows single-invocation latency (ms); batch ops show total batch latency (ms).")
    header = (
        f"{'B':>4} | {'Setup':>7} | {'Encaps':>8} | {'Digest':>7} | {'CompKey':>7} | "
        f"{'Decaps':>8} | {'Delegate':>8} | {'Transform':>9} | {'Recover':>8} | "
        f"{'CliOut':>8} | {'Speedup':>7}"
    )
    unit_row = (
        f"{'':>4} | {'(ms)':>7} | {'(1-call)':>8} | {'(ms)':>7} | {'(ms)':>7} | "
        f"{'(ms)':>8} | {'(ms)':>8} | {'(ms)':>9} | {'(ms)':>8} | "
        f"{'(Del+Rec)':>8} | {'(x)':>7}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(unit_row)
    print(sep)

    for row in results:
        print(
            f"{row['B']:>4d} | "
            f"{row['setup_mean']:>7.2f} | "
            f"{row['encaps_mean']:>8.2f} | "
            f"{row['digest_mean']:>7.2f} | "
            f"{row['compute_key_mean']:>7.2f} | "
            f"{row['decaps_mean']:>8.2f} | "
            f"{row['delegate_mean']:>8.2f} | "
            f"{row['transform_mean']:>9.2f} | "
            f"{row['recover_mean']:>8.2f} | "
            f"{row['client_outsourced_mean']:>8.2f} | "
            f"{row['speedup_mean']:>6.2f}x"
        )
    print(sep)


def print_latex_table(results: Sequence[Dict[str, Any]]) -> None:
    """Prints a LaTeX tabular snippet ready for inclusion in a research manuscript."""
    print("\n--- LaTeX Table Snippet (O-BIBE Mean Execution Time in ms) ---")
    print(r"\begin{tabular}{r|rrrrrrrrr|r}")
    print(r"\hline")
    print(
        r"$B$ & Setup & Encaps & Digest & CompKey & Decaps & Delegate & Transform & Recover & "
        r"Client Out. & Speedup \\"
    )
    print(r"\hline")
    for row in results:
        print(
            f"{row['B']} & "
            f"{row['setup_mean']:.2f} & "
            f"{row['encaps_mean']:.2f} & "
            f"{row['digest_mean']:.2f} & "
            f"{row['compute_key_mean']:.2f} & "
            f"{row['decaps_mean']:.2f} & "
            f"{row['delegate_mean']:.2f} & "
            f"{row['transform_mean']:.2f} & "
            f"{row['recover_mean']:.2f} & "
            f"{row['client_outsourced_mean']:.2f} & "
            f"{row['speedup_mean']:.2f}$\\times$ \\\\"
        )
    print(r"\hline")
    print(r"\end{tabular}")


def export_csv(results: Sequence[Dict[str, Any]], filepath: str) -> None:
    """Saves benchmark statistics to a CSV file."""
    if not results:
        return
    fieldnames = list(results[0].keys())
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[INFO] Benchmark results saved to '{filepath}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Independent O-BIBE Multi-Batch Benchmark")
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=[1 8, 16, 32, 64],
        help="List of batch sizes B to evaluate (default: 1 8 16 32 64)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Number of measured trials per batch size (default: 5)",
    )
    parser.add_argument(
        "--curve",
        type=str,
        default="BN254",
        help="Pairing curve name supported by Charm (default: BN254)",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="obibe_benchmark_results.csv",
        help="Output CSV file path (default: obibe_benchmark_results.csv)",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Disable initial warmup run before timing trials",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    obibe = OBIBE(curve_name=args.curve)
    results: List[Dict[str, Any]] = []

    print(
        f"Starting O-BIBE benchmark on curve {args.curve} "
        f"for batch sizes {args.batches} ({args.trials} trials each)..."
    )

    for b in args.batches:
        print(f"  -> Running batch size B={b}...", flush=True)
        res = benchmark_single_batch(
            obibe=obibe,
            batch_size=b,
            trials=args.trials,
            warmup=not args.no_warmup,
        )
        results.append(res)

    print_console_table(results, curve=args.curve, trials=args.trials)
    #print_latex_table(results)
    #if args.csv:
    #    export_csv(results, args.csv)


if __name__ == "__main__":
    main()
