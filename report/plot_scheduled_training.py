"""Plot the four-epoch held-out comparison from the saved trial histories."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RUNS = [
    ("fc29076267f04ae9a29357828bf78953", "FP32 all-reduce", "#005988", "o", "-", 5.8),
    ("7f2521d3e5be4818b0d270723345d5a3", "Fixed QSGD", "#A44200", "s", "--", 4.6),
    ("60cf2b5829b74f7c9f2fe124c38c61b3", "Scheduled QSGD", "#00724F", "^", "-.", 3.8),
]


def plot_curves(archive, output):
    records = {run["experiment_id"]: run for run in json.loads(archive.read_text())["experiments"]}
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
    })
    fig, (time_ax, loss_ax) = plt.subplots(1, 2, figsize=(5.5, 2.22))

    for run_id, label, color, marker, linestyle, markersize in RUNS:
        record = records[run_id]
        history = record["epoch_metrics"]
        epochs = [row["epoch"] for row in history]
        if record["status"] != "completed" or epochs != [1, 2, 3, 4]:
            raise ValueError(f"Expected a completed four-epoch run for {label}")
        for ax, metric in ((time_ax, "training_runtime"), (loss_ax, "train_loss")):
            ax.plot(
                epochs, [row[metric] for row in history], label=label, color=color,
                marker=marker, linestyle=linestyle, linewidth=1.2, markersize=markersize,
                markerfacecolor="none", markeredgewidth=0.85,
            )

    time_ax.set(title="(a) Training time", ylabel="Seconds per epoch", ylim=(27.8, 44.3))
    time_ax.set_yticks([30, 34, 38, 42])
    time_ax.axvline(2.5, color="#696969", linestyle=":", linewidth=0.9, zorder=1)
    time_ax.text(2.58, 38.8, "Group size switch", color="#444444", fontsize=8)
    loss_ax.set(title="(b) Training loss", ylabel="Cross-entropy", ylim=(0.45, 1.54))
    loss_ax.set_yticks([0.5, 0.75, 1.0, 1.25, 1.5])

    for ax in (time_ax, loss_ax):
        ax.set(xlabel="Epoch", xlim=(0.8, 4.2), xticks=[1, 2, 3, 4])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DADADA", linewidth=0.55)
        ax.tick_params(length=2.6, width=0.65, pad=2.5)

    handles, labels = time_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=3, frameon=False)
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.2, top=0.75, wspace=0.39)
    fig.savefig(output, metadata={"Title": "Scheduled gradient quantization", "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path,
        default=Path.home() / "data/cosc-6368-project-results/epoch-quantization-comparison.json",
    )
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("scheduled-training.pdf"))
    args = parser.parse_args()
    plot_curves(args.archive.expanduser(), args.output.expanduser())
