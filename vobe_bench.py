import argparse
import csv
import statistics
import time
from typing import Any, Dict, List, Sequence

from vobe import VOBE


def benchmark_single_batch(
    vobe: VOBE,
    batch_size: int,
    trials: int = 5,
    warmup: bool = True,
    ) -> Dict[str, Any]:
    """
    Runs correctness checks and multi-trial timing benchmarks for a given batch size B.
    Returns mean and standard deviation (in milliseconds) for each VOBE phase.
    """
    metrics: Dict[str, List[float]] = {
        "setup": [],
        "encrypt": [],
        "decrypt": [],
        "delegate": [],
        "transform": [],
        "recover": [],
        "client_outsourced": [],
        "speedup": [],
    }

    total_runs = trials + (1 if warmup else 0)

    for run_idx in range(total_runs):
        is_warmup = warmup and (run_idx == 0)
        batch_label = f"bench_epoch_B{batch_size}_run{run_idx}"
        plaintexts = [
            f"Benchmark payload msg #{i:04d} for batch B={batch_size}".encode("utf-8")
            for i in range(batch_size)
        ]

        # 1. VOBE.Setup
        t0 = time.perf_counter()
        mk, ek, pk = vobe.setup(batch_size)
        t_setup = (time.perf_counter() - t0) * 1000.0

        # 2. VOBE.Encrypt (single invocation average over B calls)
        t0 = time.perf_counter()
        ciphertexts = [vobe.encrypt(ek, m_i, batch_label) for m_i in plaintexts]
        t_encrypt = ((time.perf_counter() - t0) * 1000.0) / batch_size

        # 3. VOBE.Decrypt (Direct local decryption)
        t0 = time.perf_counter()
        dec_messages = vobe.decrypt(pk, mk, ciphertexts, batch_label)
        t_decrypt = (time.perf_counter() - t0) * 1000.0
        assert dec_messages == plaintexts, f"VOBE.Decrypt mismatch at B={batch_size}"

        # 4. VOBE.Delegate (Client-side delegation)
        t0 = time.perf_counter()
        rt, tk, wt_list = vobe.delegate(pk, mk, ciphertexts, batch_label)
        t_delegate = (time.perf_counter() - t0) * 1000.0

        # 5. VOBE.Transform (Cloud server transformation)
        t0 = time.perf_counter()
        tt_list = vobe.transform(pk, tk, wt_list, batch_label)
        t_transform = (time.perf_counter() - t0) * 1000.0

        # 6. VOBE.Recover (Client-side recovery and verification)
        t0 = time.perf_counter()
        rec_messages = vobe.recover(rt, tt_list)
        t_recover = (time.perf_counter() - t0) * 1000.0
        assert rec_messages == plaintexts, f"VOBE.Recover mismatch at B={batch_size}"

        if is_warmup:
            continue

        t_client_out = t_delegate + t_recover
        speedup = t_decrypt / t_client_out if t_client_out > 0.0 else 0.0

        metrics["setup"].append(t_setup)
        metrics["encrypt"].append(t_encrypt)
        metrics["decrypt"].append(t_decrypt)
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
    """Prints a formatted benchmark summary table to stdout."""
    print(f"\n=== VOBE Multi-Batch Benchmark Results (Curve: {curve}, Trials: {trials}) ===")
    header = (
        f"{'B':>5} | {'Setup':>9} | {'Encrypt':>9} | {'Decrypt':>9} | "
        f"{'Delegate':>9} | {'Transform':>10} | {'Recover':>9} | "
        f"{'ClientOut':>10} | {'Speedup':>7}"
    )
    unit_row = (
        f"{'':>5} | {'(ms)':>9} | {'(ms)':>9} | {'(ms)':>9} | "
        f"{'(ms)':>9} | {'(ms)':>10} | {'(ms)':>9} | "
        f"{'(Del+Rec)':>10} | {'(x)':>7}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(unit_row)
    print(sep)

    for row in results:
        print(
            f"{row['B']:>5d} | "
            f"{row['setup_mean']:>9.2f} | "
            f"{row['encrypt_mean']:>9.2f} | "
            f"{row['decrypt_mean']:>9.2f} | "
            f"{row['delegate_mean']:>9.2f} | "
            f"{row['transform_mean']:>10.2f} | "
            f"{row['recover_mean']:>9.2f} | "
            f"{row['client_outsourced_mean']:>10.2f} | "
            f"{row['speedup_mean']:>6.2f}x"
        )
    print(sep)


def print_latex_table(results: Sequence[Dict[str, Any]]) -> None:
    """Prints a LaTeX tabular snippet ready for inclusion in a research manuscript."""
    print("\n--- LaTeX Table Snippet (Mean Execution Time in ms) ---")
    print(r"\begin{tabular}{r|rrrrrrr|r}")
    print(r"\hline")
    print(
        r"$B$ & Setup & Encrypt & Decrypt & Delegate & Transform & Recover & "
        r"Client Out. & Speedup \\"
    )
    print(r"\hline")
    for row in results:
        print(
            f"{row['B']} & "
            f"{row['setup_mean']:.2f} & "
            f"{row['encrypt_mean']:.2f} & "
            f"{row['decrypt_mean']:.2f} & "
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
    parser = argparse.ArgumentParser(description="Independent VOBE Multi-Batch Benchmark")
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=[1, 8, 16, 32, 64],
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
        default="benchmark_results.csv",
        help="Output CSV file path (default: benchmark_results.csv)",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Disable initial warmup run before timing trials",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    vobe = VOBE(curve=args.curve)
    results: List[Dict[str, Any]] = []

    print(
        f"Starting VOBE benchmark on curve {args.curve} "
        f"for batch sizes {args.batches} ({args.trials} trials each)..."
    )

    for b in args.batches:
        print(f"  -> Running batch size B={b}...", flush=True)
        res = benchmark_single_batch(
            vobe=vobe,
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
