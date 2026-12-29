"""Redraw the quantitative figures using the portable prediction files."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import predictions, require_replay_inputs
from reproduce import occupancy, RULES

BLUE = "#23668c"
INK = "#263744"
COLORS = ("#92a1af", "#ce6548", BLUE, "#328679")
ROOMS = {"A": "Hall", "B": "Conference room"}


def scatter():
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5), layout="constrained")
    for r, (env, room) in enumerate(ROOMS.items()):
        limit = 33 if env == "A" else 16
        ticks = [1, 8, 16, 24, 33] if env == "A" else [1, 4, 8, 12, 16]
        for col, (name, title) in enumerate(
            [
                ("cnn", "Image CNN"),
                ("separate_transformer_teacher", "Transformer"),
                ("separate_bigru_teacher", "BiGRU"),
            ]
        ):
            ax = axes[r, col]
            t, p, *_ = predictions(env + "_" + name)
            pairs, windows = np.unique(np.column_stack([t, p]), axis=0, return_counts=True)
            ax.plot([0, limit + 1], [0, limit + 1], "--", color=INK, lw=0.55, zorder=1)
            ax.scatter(*pairs.T, s=1.4 * windows, color=BLUE, alpha=0.7, linewidths=0, zorder=2)
            ax.set(
                xlim=(0, limit + 1),
                ylim=(0, limit + 1),
                xticks=ticks,
                yticks=ticks,
                xlabel="True count",
                aspect="equal",
            )
            if not r:
                ax.set_title(title)
            if not col:
                ax.set_ylabel(room + "\nPredicted count")
    sizes = (5, 15, 30)
    markers = [
        axes[0, 0].scatter([], [], s=1.4 * n, color=BLUE, alpha=0.7, linewidths=0) for n in sizes
    ]
    axes[0, 0].legend(
        markers,
        sizes,
        title="Windows",
        loc="lower right",
        frameon=False,
        handlelength=1,
        handletextpad=0.2,
        labelspacing=0.15,
        fontsize=7,
        title_fontsize=7,
    )
    return fig


def histories():
    rates, points = occupancy()
    fig = plt.figure(figsize=(8, 3.6), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1, 1.3], wspace=0.04)
    axes = left.subplots(2, 1)
    labels = ["Latest 8 s", "64 s mean", "64 s maximum", "Top-two mean"]
    for ax, n in zip(axes, [1, 0]):
        for j, rule in enumerate(RULES[:3]):
            line = sorted(
                (float(r["end"]), r["score"])
                for r in points
                if r["model"] == "cnn"
                and r["environment"] == "B"
                and r["room"] == "2"
                and int(r["count"]) == n
                and r["rule"] == rule
                and r["history"] == 64
            )
            ax.plot(*zip(*line), color=COLORS[j], lw=1.2, ls=["--", "-.", "-"][j], label=labels[j])
        ax.axhline(0.5, color=INK, ls=":", lw=0.8, label="Threshold 0.5")
        ax.set(
            ylim=(0, 1),
            yticks=[0, 0.5, 1],
            ylabel="Occupancy score",
            title="Room 2, one occupant" if n else "Room 2, empty",
        )
    left.legend(
        *axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False
    )
    axes[-1].set_xlabel("Decision time from recording start (s)")
    ax = right.subplots()
    centers = np.array([0, 1, 2, 3.5, 4.5, 5.5])
    for j, rule in enumerate(RULES):
        group = [r for r in rates if r["rule"] == rule and r["history"] == 64]
        ax.bar(
            centers + (j - 1.5) * 0.2,
            [100 * r["detected"] / 37 for r in group],
            0.2,
            label=labels[j],
            color=COLORS[j],
            edgecolor="white",
            lw=0.5,
        )
        for x, entry in zip(centers + (j - 1.5) * 0.2, group):
            if entry["detected"] == 0:
                ax.text(x, 1.5, "0", ha="center")
            if entry["false_alarms"]:
                ax.annotate(
                    f"{entry['false_alarms']} of 19 empty decisions\nwere false alarms",
                    xy=(x, 100 * entry["detected"] / 37),
                    xytext=(x - 0.45, 113),
                    ha="right",
                    va="center",
                    arrowprops={"arrowstyle": "-", "linewidth": 0.5},
                )
    ax.set(
        xticks=centers,
        xticklabels=["CNN", "BiGRU", "Transf."] * 2,
        ylim=(0, 125),
        yticks=[0, 25, 50, 75, 100],
        ylabel="Room 2 one-person recall (%)",
    )
    for x, label in [(1, "Hall"), (4.5, "Conference room")]:
        ax.text(x, -0.11, label, ha="center", transform=ax.get_xaxis_transform())
    right.legend(
        *ax.get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    require_replay_inputs(parser)
    args.output.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update(
        {"font.size": 8, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False}
    )
    for name, fn in [("figure3", scatter), ("figure4", histories)]:
        figure = fn()
        for ext in ("pdf", "png"):
            figure.savefig(args.output / f"{name}.{ext}", dpi=180)
        plt.close(figure)
