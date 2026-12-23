"""Render the manuscript figures from the pinned experiment summaries."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import pandas as pd


HERE = Path(__file__).resolve().parent
INK = "#000000"
GRAY = "#555555"
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "text.color": INK,
    "axes.labelcolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.unicode_minus": False, "ps.fonttype": 42, "pdf.fonttype": 42,
    "svg.fonttype": "path", "svg.hashsalt": "witness-error-prototype-selection", "figure.facecolor": "white",
})


def export(fig, output, name):
    for suffix in ("eps", "pdf", "svg", "png"):
        fig.savefig(output / f"{name}.{suffix}", dpi=1200, facecolor="white")
    plt.close(fig)


def workflow(output):
    fig, (flow, example) = plt.subplots(2, 1, figsize=(6.5, 3.50),
                                        gridspec_kw={"height_ratios": [1.36, 1]})
    fig.subplots_adjust(left=.01, right=.99, bottom=.04, top=.99, hspace=.14)
    for ax in (flow, example):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")

    def box(x, y, width, height, text, emphasis=False):
        flow.add_patch(Rectangle((x, y), width, height, ec=INK, fill=False,
                                 lw=1.0 if emphasis else .65))
        flow.text(x + width/2, y + height/2, text, ha="center", va="center", fontsize=8.7,
                  fontweight="bold" if emphasis else "normal")

    def arrow(start, end, linestyle="-"):
        flow.annotate("", xy=end, xytext=start,
                      arrowprops={"arrowstyle": "->", "lw": .85, "color": INK, "linestyle": linestyle,
                                  "shrinkA": 0, "shrinkB": 0})

    flow.text(.015, .96, "(a) Selection and outer-test evaluation", va="top", fontweight="bold")
    box(.015, .47, .205, .24, "Candidate pool\nInitial prototypes")
    box(.30, .47, .309, .24, "Rank slots by initial\nwitness errors", emphasis=True)
    box(.72, .47, .265, .24, "Evaluate within-cluster\nmoves under budget B")
    box(.015, .135, .205, .23, "Labeled witness set")
    box(.72, .135, .265, .23, "Evaluate the final subset\nwith 1-NN")
    box(.30, .016, .245, .19, "Held-out outer test")
    flow.plot([.19, .19, .853], [.71, .82, .82], color=INK, lw=.85)
    arrow((.853, .82), (.853, .71))
    flow.text(.56, .84, "Candidate lists", ha="center", va="bottom", fontsize=8.5)
    arrow((.22, .59), (.30, .59))
    arrow((.609, .59), (.72, .59))
    arrow((.22, .30), (.34, .47))
    flow.plot([.22, .665], [.25, .25], color=INK, lw=.8, linestyle="--")
    arrow((.665, .25), (.759, .47), linestyle="--")
    flow.text(.43, .27, "Witness loss for move acceptance", ha="center", fontsize=8)
    arrow((.853, .47), (.853, .365))
    arrow((.545, .11), (.72, .20))

    example.text(.015, .98, "(b) Illustrative witnesses and slot priorities", va="top", fontweight="bold")
    cells = [["A", "20", "1", "5%", "3"], ["B", "8", "3", "37.5%", "1"],
             ["C", "5", "2", "40%", "2"]]
    table = example.table(cellText=cells, colLabels=["Slot", "Assigned", "Errors", "Error rate", "Error-count rank"],
                          colWidths=[.11, .19, .15, .22, .27], cellLoc="center", bbox=(.015, .24, .97, .57))
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (row, col), cell in table.get_celld().items():
        cell.visible_edges = "TB" if row == 0 else "B" if row == len(cells) else ""
        cell.set_edgecolor(INK)
        cell.set_linewidth(.65)
        cell.set_facecolor("white")
        if row == 0 or (row, col) in ((1, 1), (2, 2), (2, 4), (3, 3)):
            cell.set_text_props(weight="bold")
    example.text(.015, .055, "First slot   Witness Count: A     Error Count: B     Error Rate: C", fontsize=8.7)
    export(fig, output, "Fig1")


def paired_effects(output):
    data = pd.read_csv(HERE / "Fig2_source.csv").set_index(["dataset", "comparison"])
    joint_csv = HERE / "archive_uncertainty.csv"
    if not joint_csv.is_file():
        joint_csv = HERE.parent / "C1_PAA_Final_Robustness" / "results" / joint_csv.name
    joint = pd.read_csv(joint_csv).set_index(["dataset", "control"])
    panels = [("equal_dataset_mean", "(a) Seven exploratory datasets"), ("har", "(b) HAR"), ("htru2", "(c) HTRU2")]
    methods = [("random", "Random Order"), ("witness_count", "Witness Count"),
               ("cluster_size", "Cluster Size"), ("error_rate", "Witness Error Rate")]
    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(5.8, 4.75))
    fig.subplots_adjust(left=.29, right=.977, bottom=.18, top=.945, hspace=.48)
    for ax, (dataset, title) in zip(axs, panels, strict=True):
        ax.set_title(title, loc="left", fontsize=10, pad=6)
        for cutoff in (-.50, .50):
            ax.axvline(cutoff, color=GRAY, linestyle=":", lw=.85, zorder=0)
        ax.axvline(0, color=INK, lw=.65, zorder=0)
        for y, (method, label) in zip(range(3, -1, -1), methods, strict=True):
            point = data.loc[(dataset, method)]
            center = point.macro_f1_delta_pp
            lo, hi = point.macro_f1_low_pp, point.macro_f1_high_pp
            independent = dataset != "equal_dataset_mean"
            ax.hlines(y + .12 * independent, lo, hi, color=INK, lw=1.05)
            ax.plot(center, y + .12 * independent, "o", ms=4, color=INK)
            if independent:
                whole = joint.loc[(dataset, method)]
                ax.hlines(y - .15, whole.joint_low_pp, whole.joint_high_pp, color=INK,
                          linestyle="--", lw=.85)
                ax.plot(whole.mean_pp, y - .15, "o", ms=4.2, mfc="white", mec=INK)
        ax.set_yticks([3, 2, 1, 0], [label for _, label in methods])
        ax.set_ylim(-.44, 3.43)
        ax.set_xlim(-1.04, 2.38)
        ax.tick_params(axis="y", length=0, pad=6, labelsize=8.5)
        ax.spines["left"].set_visible(False)
    axs[-1].set_xlabel("Macro F1 difference (Error Count minus comparator), pp")
    handles = [
        Line2D([0], [0], marker="o", color=INK, label="Primary paired bootstrap", ms=4),
        Line2D([0], [0], marker="o", mfc="white", color=INK, linestyle="--",
               label="Joint test-group and seed bootstrap", ms=4),
    ]
    fig.legend(handles=handles, ncol=2, loc="lower center", bbox_to_anchor=(.56, .01),
               frameon=False, fontsize=8.5)
    export(fig, output, "Fig2")


def tradeoff(output):
    data = pd.read_csv(HERE / "Fig3_source.csv").set_index(["dataset", "method"])
    symbols = {
        "c1": ("D", True, "Error count"),
        "error_rate": ("P", True, "Error rate"),
        "random": ("o", True, "Random"),
        "witness_count": ("v", True, "Witness count"),
        "cluster_size": ("s", False, "Cluster size"),
        "centroid": ("^", True, "Centroid"),
        "fcnn1": ("X", True, "FCNN1"),
        "psc_10": (">", True, "PSC-10"),
        "psc_native": ("<", False, "Original PSC (natural size)"),
    }
    zoom_labels = {
        "har": {"c1": (.62, .88), "error_rate": (.10, .81), "random": (.52, .13),
                "witness_count": (.58, .47), "cluster_size": (.04, .29)},
        "htru2": {"c1": (.08, .87), "error_rate": (.62, .88), "random": (.72, .12),
                  "witness_count": (.36, .40), "cluster_size": (.045, .45)},
    }
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 5.1))
    fig.subplots_adjust(left=.115, right=.978, bottom=.21, top=.93, hspace=.55, wspace=.37)
    for col, (dataset, scale_x, scale_y, ticks, zoom_x, zoom_y) in enumerate([
        ("har", (.32, 2.5), (.74, .84), [.4, .7, 1, 2], (1.855, 1.975), (.808, .824)),
        ("htru2", (.018, 1.8), (.47, .935), [.02, .1, .3, 1], (1.263, 1.312), (.8955, .9043)),
    ]):
        whole, zoom = axs[:, col]
        whole.set_title(f"({'ab'[col]}) {dataset.upper()}: nine selectors", loc="left", fontsize=9.7)
        zoom.set_title(f"({'cd'[col]}) {dataset.upper()}: ordering methods", loc="left", fontsize=9.7)
        whole.set_xscale("log")
        whole.set(xlim=scale_x, ylim=scale_y)
        whole.xaxis.set_major_locator(FixedLocator(ticks))
        whole.xaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:g}"))
        whole.xaxis.set_minor_formatter(NullFormatter())
        zoom.set(xlim=zoom_x, ylim=zoom_y)
        zoom.xaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:.2f}"))
        zoom.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:.3f}"))
        x0, x1 = zoom_x
        y0, y1 = zoom_y
        whole.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, ec=GRAY, fc="#E6E6E6", linestyle="--", lw=1.25, zorder=1))
        for method, (marker, fill, label) in symbols.items():
            row = data.loc[dataset, method]
            xy = (row.median_select_s, row.macro_f1)
            for ax in (whole, zoom) if method in zoom_labels[dataset] else (whole,):
                ax.scatter(*xy, marker=marker, s=31, edgecolors=INK,
                           facecolors=INK if fill else "white", linewidths=.85, zorder=3)
            if method in zoom_labels[dataset]:
                zoom.annotate(label, xy=xy, xytext=zoom_labels[dataset][method],
                              textcoords="axes fraction", color=INK, fontsize=8.2,
                              bbox={"facecolor": "white", "edgecolor": "none", "pad": .25},
                              arrowprops={"arrowstyle": "-", "color": INK, "lw": .55, "shrinkB": 4},
                              ha="left", va="center", zorder=4)
        for ax in (whole, zoom):
            ax.grid(axis="y", color="#D3D3D3", lw=.45)
            ax.tick_params(labelsize=8)
        if col == 0:
            whole.set_ylabel("Macro F1")
            zoom.set_ylabel("Macro F1")
    fig.text(.55, .147, "Median selection time (s)", ha="center", fontsize=9)
    handles = []
    for marker, fill, label in symbols.values():
        handles.append(Line2D([], [], marker=marker, color=INK, label=label,
                              linestyle="None", markerfacecolor=INK if fill else "white", ms=5.5))
    fig.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(.53, .012),
               frameon=False, fontsize=8, columnspacing=1.3)
    export(fig, output, "Fig3")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output directory for EPS, PDF, SVG and PNG")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    workflow(out)
    paired_effects(out)
    tradeoff(out)
