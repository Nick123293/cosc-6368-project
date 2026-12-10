"""Plot the initial comparison and matched repetitions from the timing archive."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS = (
    ("fc29076267f04ae9a29357828bf78953", "FP32 all-reduce", "#005988", "o", "-"),
    ("7f2521d3e5be4818b0d270723345d5a3", "Fixed QSGD", "#A44200", "s", "--"),
    ("60cf2b5829b74f7c9f2fe124c38c61b3", "Scheduled QSGD", "#00724F", "^", "-."),
)


def plot_timings(archive, output):
    records = json.loads(archive.read_text(encoding="utf-8"))["experiments"]
    completed = {
        run["experiment_id"]: run for run in records
        if run["status"] == "completed"
        and run["hardware"]["cuda_visible_devices"] == "2,3,6,7"
        and run["hardware"]["world_size"] == 4
        and [row["epoch"] for row in run["epoch_metrics"]] == [1, 2, 3, 4]
    }
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
    })
    fig, (totals_ax, means_ax) = plt.subplots(1, 2, figsize=(5.5, 2.22))
    epochs = [1, 2, 3, 4]

    for run_id, label, color, marker, linestyle in METHODS:
        initial = completed[run_id]
        repeat_config = initial["configuration"] | {"repetitions": 3}
        repeats = sorted(
            (run for run in completed.values() if run["configuration"] == repeat_config
             and run["hardware"] == initial["hardware"]),
            key=lambda run: run["repetition"],
        )
        if [run["repetition"] for run in repeats] != [0, 1, 2]:
            raise ValueError(f"Expected three matched repetitions for {label}")

        style = {"color": color, "marker": marker, "markersize": 4.7, "markerfacecolor": "none"}
        totals_ax.plot(
            range(4), [run["summary"]["training_runtime"] for run in [initial, *repeats]],
            linestyle="none", **style,
        )
        means_ax.plot(
            epochs,
            [fmean(run["epoch_metrics"][index]["training_runtime"] for run in repeats)
             for index in range(4)],
            label=label, linestyle=linestyle, linewidth=1.2, **style,
        )

    totals_ax.set(title="(a) Total training time", ylabel="Seconds per run", xlim=(-0.3, 3.3),
                  ylim=(115, 173), xticks=range(4), yticks=[120, 135, 150, 165])
    totals_ax.set_xticklabels(["Initial", "Rep. 1", "Rep. 2", "Rep. 3"])
    totals_ax.axvline(0.5, color="#696969", linestyle=":", linewidth=0.9, zorder=1)

    means_ax.set(title="(b) Mean time across repeats", xlabel="Epoch", ylabel="Seconds per epoch",
                 xlim=(0.8, 4.2), ylim=(29, 44), xticks=epochs, yticks=[30, 34, 38, 42])
    means_ax.axvline(2.5, color="#696969", linestyle=":", linewidth=0.9, zorder=1)
    means_ax.text(2.57, 37.7, "Group size switch", color="#444444", fontsize=7.5, va="center")

    for ax in (totals_ax, means_ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DADADA", linewidth=0.55)
        ax.tick_params(length=2.6, width=0.65, pad=2.5)

    handles, labels = means_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=3, frameon=False)
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.20, top=0.75, wspace=0.43)
    fig.savefig(output, metadata={"Title": "Repeated gradient quantization timings", "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path,
        default=Path.home() / "data/cosc-6368-project-results/epoch-quantization-comparison.json",
    )
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("repeated-timings.pdf"))
    args = parser.parse_args()
    plot_timings(args.archive.expanduser(), args.output.expanduser())
