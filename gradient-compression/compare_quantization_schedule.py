"""Compare held-out results for FP32 all-reduce and the notebook's fastest QSGD settings."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import fmean, median

from distributed_training import ExperimentConfig, QuantizationStage, run_experiments


METHODS = ("FP32 all-reduce", "Best fixed QSGD", "Per-epoch QSGD")


def print_comparison(results: list[dict]) -> None:
    repetitions = {}
    for result in results:
        config = result["configuration"]
        if config["synchronization"] == "fp32_allreduce":
            method = METHODS[0]
        else:
            method = METHODS[2] if config.get("quantization_schedule") else METHODS[1]
        repetitions.setdefault(result["repetition"], {})[method] = result

    for repetition, trials in sorted(repetitions.items()):
        print(f"\nRepetition {repetition + 1}")
        print(
            f"{'Method':<17} {'Train (s)':>10} {'Val. acc. (%)':>13} "
            f"{'Test loss':>10} {'Test acc. (%)':>13} {'Test samples':>12} {'Test (s)':>9}"
        )
        for method in METHODS:
            summary = trials[method]["summary"]
            print(
                f"{method:<17} {summary['training_runtime']:>10.2f} "
                f"{100 * summary['final_validation_accuracy']:>13.4f} "
                f"{summary['final_test_loss']:>10.6f} {100 * summary['final_test_accuracy']:>13.4f} "
                f"{summary['test_samples']:>12,d} {summary['test_runtime']:>9.3f}"
            )

        print("\nEpoch    FP32 (s)   Fixed (s)   Per-epoch (s)   Per-epoch scale / group")
        histories = (trials[method]["epoch_metrics"] for method in METHODS)
        for fp32, fixed, scheduled in zip(*histories, strict=True):
            stage = scheduled["quantization"]
            print(
                f"{scheduled['epoch']:>5} {fp32['training_runtime']:>11.2f} "
                f"{fixed['training_runtime']:>11.2f} {scheduled['training_runtime']:>15.2f}   "
                f"{stage['normalization']} / {stage['bucket_size']}"
            )

    runs_by_method = {method: [trials[method] for trials in repetitions.values()] for method in METHODS}
    epochs = runs_by_method[METHODS[0]][0]["epoch_metrics"]
    columns = ["Train total", *(f"Epoch {row['epoch']}" for row in epochs), "Test"]
    for statistic, aggregate in (("Mean", fmean), ("Median", median)):
        print(f"\n{statistic} timings per method (seconds, n={len(repetitions)})")
        print(f"{'Method':<17}" + "".join(f" {column:>11}" for column in columns))
        for method, runs in runs_by_method.items():
            paired_epochs = zip(*(run["epoch_metrics"] for run in runs), strict=True)
            timings = [
                aggregate(run["summary"]["training_runtime"] for run in runs),
                *(aggregate(epoch["training_runtime"] for epoch in rows) for rows in paired_epochs),
                aggregate(run["summary"]["test_runtime"] for run in runs),
            ]
            print(f"{method:<17}" + "".join(f" {seconds:>11.2f}" for seconds in timings))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Trains each method for four epochs and evaluates on the official EMNIST ByClass test split. "
            "Training times exclude warmup, validation, and test evaluation."
        ),
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("~/data/cosc-6368-project-datasets"),
        help="EMNIST dataset directory (default: %(default)s)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("~/data/cosc-6368-project-results/epoch-quantization-comparison.json"),
        help="result JSON path (default: %(default)s)",
    )
    parser.add_argument(
        "--num-gpus", type=int, default=4,
        help="number of visible CUDA GPUs to use, with 128 samples per GPU (default: %(default)s)",
    )
    parser.add_argument(
        "--repetitions", type=int, default=3,
        help="number of trials per method (default: %(default)s)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="reuse completed trials from the output file for the same GPU setup",
    )
    args = parser.parse_args(argv)
    if args.num_gpus < 1 or args.repetitions < 1:
        parser.error("--num-gpus and --repetitions must be positive")

    output = args.output.expanduser().resolve()
    baseline = ExperimentConfig(
        device="cuda",
        num_gpus=args.num_gpus,
        hidden_dims=(8192, 8192, 1024, 512),
        data_dir=args.data_dir.expanduser().resolve(),
        evaluate_test=True,
        epochs=4,
        local_batch_size=128,
        learning_rate=0.05,
        seed=0,
        communication_bucket_bytes=32 * 1024**2,
        warmup_steps=20,
        repetitions=args.repetitions,
        output_file=output,
        mode="benchmark",
        synchronization="fp32_allreduce",
    )
    # In 4-gpu-sweep-2.json, 76e05a05 led the four-epoch total and epochs 3–4.
    # b6f25ae2 led epochs 1–2 with the same quantizer and a larger group size.
    fixed = replace(
        baseline,
        synchronization="compressed_allgather",
        quantization_bits=2,
        normalization="max",
        quantization_bucket_size=512,
        encoding="packed",
    )
    scheduled = replace(
        fixed,
        quantization_bucket_size=1024,
        quantization_schedule=(QuantizationStage(3, "max", 512),),
    )
    print(f"Comparing three four-epoch configurations on {args.num_gpus} GPUs with {args.repetitions} trials per method.", flush=True)
    results = run_experiments((baseline, fixed, scheduled), order_seed=0, resume=args.resume)
    print_comparison(results)
    print(f"\nBenchmark records in {output}")


if __name__ == "__main__":
    main()
