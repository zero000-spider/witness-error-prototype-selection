"""Render the method schematic and the two frozen-data figures."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, NullFormatter
import pandas as pd


HERE = Path(__file__).resolve().parent
INK = "#182431"
BLUE = "#205477"
TEAL = "#2D766F"
AMBER = "#916028"
GRAY = "#6B727A"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": "#65717D", "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "pdf.fonttype": 42,
    "ps.fonttype": 42, "axes.unicode_minus": False, "figure.facecolor": "white",
})


def export(fig, name):
    fig.savefig(HERE / (name + ".eps"), format="eps", facecolor="white")
    fig.savefig(HERE / (name + ".png"), dpi=600, facecolor="white")
    plt.close(fig)


def workflow():
    fig, ax = plt.subplots(figsize=(7.35, 2.63))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    fig.subplots_adjust(left=.01, right=.99, bottom=.04, top=.98)

    def box(x, y, width, title, lines):
        height = .26
        outline = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.006,rounding_size=.012",
                                 facecolor="#F0F4F6", edgecolor=BLUE, linewidth=1.15)
        ax.add_patch(outline)
        ax.text(x + width/2, y + .178, title, ha="center", va="center", fontweight="bold", fontsize=10)
        ax.text(x + width/2, y + .084, lines, ha="center", va="center", fontsize=8.3, linespacing=1.25)

    def arrow(a, b, color=BLUE):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, linewidth=1.05, color=color))

    box(.018, .65, .195, "Candidate pool", "Class-wise clustering\nand near-center lists")
    box(.274, .65, .195, "Initial prototypes", "One real observation\nper slot")
    box(.530, .65, .195, "Rank slots", "Assign witness errors\nto initial prototypes")
    box(.786, .65, .195, "Refine subset", "Test cluster-local\nmoves under budget B")
    box(.530, .14, .195, "Witness set", "Training observations\nand labels held apart")
    box(.786, .14, .195, "Outer evaluation", "Fit selected 1-NN\nand score on T")
    for x in (.213, .469, .725):
        arrow((x + .005, .78), (x + .056, .78))
    arrow((.6275, .407), (.6275, .644))
    arrow((.8835, .644), (.8835, .407))
    ax.plot([.73, .77, .77, .88], [.41, .41, .53, .53], color=TEAL, lw=1, clip_on=False)
    arrow((.88, .53), (.88, .64), TEAL)
    export(fig, "Fig1")


def paired_effects():
    data = pd.read_csv(HERE / "Fig2_source.csv")
    panels = [("equal_dataset_mean", "Exploratory panel (7 datasets)"), ("har", "HAR"), ("htru2", "HTRU2")]
    order = ("random", "witness_count", "cluster_size", "error_rate")
    display = {"random": "Random Order", "witness_count": "Witness Count",
               "cluster_size": "Cluster Size", "error_rate": "Witness Error Rate"}
    fig, ax = plt.subplots(figsize=(7.35, 4.6))
    fig.subplots_adjust(left=.30, right=.966, bottom=.13, top=.96)
    ax.axvspan(-.5, .5, facecolor="#EBEFF1", zorder=0)
    ax.axvline(0, color="#5D6874", lw=.95, zorder=1)
    positions, labels = [], []
    for i, (key, title) in enumerate(panels):
        high = 12 - 5*i
        ax.text(-.91, high + .39, title, fontsize=9.3, ha="left", fontweight="bold")
        for j, method in enumerate(order):
            row = data[(data.dataset == key) & (data.comparison == method)].iloc[0]
            pos = high - .30 - .87*j
            value = row.macro_f1_delta_pp
            err = [[value - row.macro_f1_low_pp], [row.macro_f1_high_pp - value]]
            shade = (GRAY if method == "random" else TEAL if method == "error_rate" else BLUE)
            ax.errorbar(value, pos, xerr=err, fmt=("s" if method == "error_rate" else "o"), capsize=2.1,
                        elinewidth=1.05, color=shade, markersize=4.2, zorder=3)
            positions.append(pos)
            labels.append(display[method])
    ax.set_yticks(positions, labels, fontsize=9)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_ylim(-1.25, 12.80)
    ax.set_xlim(-.92, 1.97)
    ax.set_xticks([-.5, 0, .5, 1, 1.5])
    ax.set_xlabel("Macro F1 difference (error count minus comparator, pp)")
    ax.spines.left.set_visible(False)
    export(fig, "Fig2")


def tradeoff():
    data = pd.read_csv(HERE / "Fig3_source.csv")
    symbols = {
        "c1": ("D", BLUE, True, "Witness Error Count"),
        "random": ("o", GRAY, False, "Random Order"),
        "witness_count": ("v", BLUE, False, "Witness Count"),
        "cluster_size": ("s", AMBER, False, "Cluster Size"),
        "error_rate": ("P", TEAL, False, "Witness Error Rate"),
        "centroid": ("^", GRAY, True, "Class-wise centroid"),
        "fcnn1": ("X", GRAY, True, "FCNN1"),
        "psc_native": ("<", AMBER, False, "PSC original rule"),
        "psc_10": (">", AMBER, True, "PSC-10"),
    }
    fig, axs = plt.subplots(ncols=2, figsize=(7.35, 3.9))
    fig.subplots_adjust(left=.10, right=.975, bottom=.31, top=.91, wspace=.28)
    for ax, (key, title, xlim, ylim, xticks) in zip(axs, [
        ("har", "(a) HAR", (.32, 2.37), (.735, .837), [.4, .7, 1, 2]),
        ("htru2", "(b) HTRU2", (.018, 1.76), (.47, .93), [.02, .1, .3, 1]),
    ], strict=True):
        g = data[data.dataset == key].set_index("method")
        for method in (*[m for m in symbols if m != "c1"], "c1"):
            marker, color, fill, _ = symbols[method]
            row = g.loc[method]
            ax.scatter(row.median_select_s, row.macro_f1, marker=marker, s=(34 if method == "c1" else 47),
                       edgecolor=color, color=color if fill else "none", linewidth=1.0, zorder=3)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks(xticks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="both", labelsize=8.5)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#E4E8EB", lw=.65)
    axs[0].set_ylabel("Macro F1")
    fig.text(.53, .224, "Median selection time (s, logarithmic axis)", va="center", ha="center", fontsize=9.7)
    handles = [Line2D([0], [0], marker=m, color=c, label=l, linestyle="None",
                      markerfacecolor=c if f else "white", markersize=6, markeredgewidth=1.0)
               for m, c, f, l in symbols.values()]
    fig.legend(handles=handles, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.52, .015),
               columnspacing=1.6, handletextpad=.35, fontsize=8.5)
    export(fig, "Fig3")


if __name__ == "__main__":
    workflow()
    paired_effects()
    tradeoff()
