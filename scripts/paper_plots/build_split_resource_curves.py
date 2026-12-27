#!/usr/bin/env python3
"""Split accepted classification traces into readable task-family figures."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from build_infocom_figures import COLORS, LINESTYLES, MARKERS, METHODS, RESULTS, ROOT, SHORT


OUT = ROOT / "paper_assets/04_manuscript/figures"
FAMILIES = (
    ("fig4_vision_curves", (
        ("cifar100", "dirichlet:0.1", "CIFAR100 / Non-IID 0.1"),
        ("cifar100", "dirichlet:1.0", "CIFAR100 / Non-IID 1.0"),
        ("cifar100", "iid", "CIFAR100 / IID"),
    )),
    ("fig5_nli_curves", (
        ("mnli", "dirichlet:1.0", "MNLI / Non-IID 1.0"),
        ("mnli", "iid", "MNLI / IID"),
        ("qnli", "dirichlet:1.0", "QNLI / Non-IID 1.0"),
        ("qnli", "iid", "QNLI / IID"),
    )),
    ("fig6_other_glue_curves", (
        ("qqp", "dirichlet:1.0", "QQP / Non-IID 1.0"),
        ("qqp", "iid", "QQP / IID"),
        ("sst2", "dirichlet:1.0", "SST-2 / Non-IID 1.0"),
        ("sst2", "iid", "SST-2 / IID"),
    )),
)
AXES = (("Cumulative_Budget", "Cumulative budget"),
        ("Cumulative_Time", "Modeled elapsed time (s)"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_family(stem: str, groups: tuple, rows: dict) -> None:
    fig, axes = plt.subplots(2, len(groups), figsize=(7.1, 2.55), squeeze=False)
    for col, (dataset, distribution, title) in enumerate(groups):
        setting = rows[dataset, distribution]
        if set(setting) != set(METHODS):
            raise RuntimeError(f"Incomplete method coverage: {dataset}/{distribution}")
        traces = {method: read_csv(ROOT / setting[method]["raw_result_path"])
                  for method in METHODS}
        for row, (xcol, xlabel) in enumerate(AXES):
            ax = axes[row][col]
            all_y = []
            for method in METHODS:
                trace = traces[method]
                xs = [float(item[xcol]) for item in trace]
                ys = [float(item["Accuracy"]) for item in trace]
                if not xs or len(xs) != len(ys):
                    raise RuntimeError(f"Empty or malformed trace: {dataset}/{distribution}/{method}")
                ours = method == "Ours-FIM"
                ax.plot(xs, ys, color=COLORS[method], linestyle=LINESTYLES[method],
                        marker=MARKERS[method], markevery=0.28,
                        markersize=2.5 if ours else 1.9,
                        linewidth=1.7 if ours else 0.75,
                        alpha=1 if ours else 0.82, zorder=5 if ours else 2)
                all_y.extend(ys)
            ymin, ymax = min(all_y), max(all_y)
            pad = max(0.018, 0.08 * (ymax - ymin))
            ax.set_ylim(max(0, ymin - pad), min(1, ymax + pad))
            if row == 0:
                ax.set_title(title, fontsize=8.0, pad=2.0)
            ax.set_xlabel(xlabel, fontsize=7.1, labelpad=1.5)
            ax.set_ylabel("Accuracy", fontsize=7.1, labelpad=1.5)
            ax.tick_params(labelsize=6.5, length=2, pad=1.2)
            ax.grid(axis="both", alpha=0.2, linewidth=0.35)

    legend_order = ("Ours-FIM", *(method for method in METHODS if method != "Ours-FIM"))
    legend_handles = [Line2D([0], [0], color=COLORS[method],
                             linestyle=LINESTYLES[method], marker=MARKERS[method],
                             markersize=3.5, linewidth=1.5) for method in legend_order]
    fig.legend(legend_handles, [SHORT[method] for method in legend_order],
               loc="lower center", bbox_to_anchor=(0.5, 0.012),
               ncol=4, frameon=False, fontsize=7.5,
               columnspacing=1.2, handlelength=2.0, handletextpad=0.45)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.95, bottom=0.28,
                        wspace=0.47, hspace=0.75)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    rows = defaultdict(dict)
    for row in read_csv(RESULTS):
        key = (row["dataset"], row["distribution"])
        method = row["method"]
        if method in rows[key]:
            raise RuntimeError(f"Duplicate accepted result: {key}/{method}")
        rows[key][method] = row
    for stem, groups in FAMILIES:
        plot_family(stem, groups, rows)
        print(OUT / f"{stem}.pdf")


if __name__ == "__main__":
    main()
