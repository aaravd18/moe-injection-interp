"""Render the original optimizer traces as a vector, using only local CSV files."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parent
SERIES = (
    ("lora", "LoRA", "#19669a", "o", "-"),
    ("always_on", "Always-on", "#ba4b14", "s", "--"),
    ("routed", "Routed", "#16765e", "^", "-."),
)


def load(name):
    with (ROOT / "data" / name).open() as stream:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def main():
    train = load("training-loss.csv")
    val = load("validation-loss.csv")
    assert [r["step"] for r in train] == list(range(1, 81))
    assert [r["step"] for r in val] == list(range(0, 81, 10))
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.labelcolor": "#242b34", "text.color": "#242b34"})
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.58), sharey=False)
    fig.subplots_adjust(left=.115, right=.985, top=.83, bottom=.31, wspace=.27)
    for column, label, color, marker, linestyle in SERIES:
        bins = [train[i:i + 10] for i in range(0, len(train), 10)]
        ys = [mean(r[column] for r in group) for group in bins]
        xs = [mean(r["step"] for r in group) for group in bins]
        for ax, x, y in ((axes[0], xs, ys),
                         (axes[1], [r["step"] for r in val], [r[column] for r in val])):
            ax.plot(x, y, label=label, color=color, marker=marker, lw=1.45, ms=3.2, ls=linestyle)
    for ax, title in zip(axes, ("A   Training batches", "B   Validation set")):
        ax.set_title(title, loc="left", fontsize=10, weight="semibold", pad=6)
        ax.set_axisbelow(True)
        ax.set_yscale("log")
        ticks = [.001, .01, .1, 1, 10] if ax is axes[0] else [.1, .3, 1, 3]
        ax.set_ylim((.0002, 14) if ax is axes[0] else (.09, 8))
        ax.set_xlim(-2, 82); ax.set_xticks([0, 20, 40, 60, 80])
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.set_yticklabels([f"{tick:g}" for tick in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", color="#dbe0e4", linewidth=.6)
        ax.set_xlabel("Optimizer step", labelpad=3)
        ax.tick_params(axis="both", length=3, color="#7b8490")
        for edge in ("left", "bottom"):
            ax.spines[edge].set_color("#84909a")
    axes[0].set_ylabel("SecPO loss (log scale)", labelpad=3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, handlelength=2, columnspacing=1.8, bbox_to_anchor=(.5,.005))
    out = ROOT / "figures" / "training-validation-loss.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, metadata={"Title": "Training and validation SecPO losses"})
    plt.close(fig)


if __name__ == "__main__":
    main()
