"""Plot the report's learning curves from the saved experiment archives."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


TARGET_ARCHIVE = "2-bit_256_L2_packed.json"
BUDGET_ARCHIVE = "2-bit_256_L2_packed_95-val.json"

RUN_IDS = {
    TARGET_ARCHIVE: {
        "fp32_allreduce": "c0b950e5f69d493cbdf479c4f8b67b5e",
        "fp32_allgather": "74f8017548be4edcaa4fc06a5e44a505",
        "compressed_allgather": "2f6ef7778ee4425d8f57b6751963914b",
    },
    BUDGET_ARCHIVE: {
        "fp32_allreduce": "a3818778ba4b44cca03ed18836fe7fc3",
        "compressed_allgather": "e04c4ea47b0a4c409e881d3ef6b9dc27",
    },
}

STYLES = {
    "fp32_allreduce": ("FP32 all-reduce", "#005988", "o", "-"),
    "fp32_allgather": ("FP32 all-gather", "#00724F", "s", ":"),
    "compressed_allgather": ("2-bit QSGD", "#A44200", "^", "--"),
}


def benchmark_epochs(archive_path):
    with archive_path.open(encoding="utf-8") as archive:
        records = {run["experiment_id"]: run for run in json.load(archive)["experiments"]}

    histories = {}
    for method, run_id in RUN_IDS[archive_path.name].items():
        run = records[run_id]
        config = run["configuration"]
        if (run["status"], config["mode"], config["synchronization"]) != (
            "completed", "benchmark", method
        ):
            raise ValueError(f"Unexpected benchmark configuration for {run_id}")
        histories[method] = run["epoch_metrics"]
    return histories


def plot_curves(results_dir, output):
    budget_runs = benchmark_epochs(results_dir / BUDGET_ARCHIVE)
    target_runs = benchmark_epochs(results_dir / TARGET_ARCHIVE)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
    })
    fig, (loss_ax, accuracy_ax) = plt.subplots(1, 2, figsize=(5.5, 2.18))

    for index, (method, epochs) in enumerate(budget_runs.items()):
        _, color, marker, linestyle = STYLES[method]
        loss_ax.plot(
            [row["epoch"] for row in epochs], [row["train_loss"] for row in epochs],
            color=color, marker=marker, linestyle=linestyle, markevery=(2 * index, 4),
            linewidth=1.15, markersize=3.8, markerfacecolor="white", markeredgewidth=0.8,
        )
    loss_ax.set(title="(a) 20-epoch benchmark", xlabel="Epoch", ylabel="Training cross-entropy")
    loss_ax.set_xticks([1, 5, 10, 15, 20])
    loss_ax.set_yticks([0.3, 0.6, 0.9, 1.2, 1.5])

    for method, epochs in target_runs.items():
        label, color, marker, linestyle = STYLES[method]
        accuracy_ax.plot(
            [row["cumulative_runtime"] for row in epochs],
            [100 * row["validation_accuracy"] for row in epochs],
            label=label, color=color, marker=marker, linestyle=linestyle,
            linewidth=1.15, markersize=3.8, markerfacecolor="white", markeredgewidth=0.8,
        )
    accuracy_ax.axhline(82, color="#555555", linestyle=(0, (5, 3)), linewidth=0.8, zorder=1)
    accuracy_ax.text(7, 82.16, "82% target", fontsize=8, color="#444444", va="bottom")
    accuracy_ax.set(
        title="(b) 82% validation target", xlabel="Cumulative train + validation time (s)",
        ylabel="Validation accuracy (%)", xlim=(0, 370), ylim=(72, 83.65),
    )
    accuracy_ax.set_xticks([0, 100, 200, 300])
    accuracy_ax.set_yticks([72, 74, 76, 78, 80, 82])

    for panel in (loss_ax, accuracy_ax):
        panel.grid(axis="y", color="#DADADA", linewidth=0.55)
        panel.set_axisbelow(True)
        panel.tick_params(length=2.6, width=0.65, pad=2.5)

    handles, labels = accuracy_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=3, frameon=False)
    fig.subplots_adjust(left=0.095, right=0.99, bottom=0.19, top=0.75, wspace=0.35)
    fig.savefig(output, metadata={"Title": "Training and validation curves", "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path.home() / "data/cosc-6368-project-results")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("learning-curves.pdf"))
    args = parser.parse_args()
    plot_curves(args.results_dir.expanduser(), args.output.expanduser())
