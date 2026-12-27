#!/usr/bin/env python3
"""Aggregate and plot the four-task GLUE matrix-position study."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("sst2", "qnli", "qqp", "mnli")
STRATEGIES = (
    "deep_qkv",
    "shallow_qkv",
    "q_only",
    "k_only",
    "v_only",
    "all_qkv_reference",
)
SEEDS = (2024, 2025, 2026)
LABELS = {
    "deep_qkv": "Deep QKV\n(12)",
    "shallow_qkv": "Shallow QKV\n(12)",
    "q_only": "Query only\n(12)",
    "k_only": "Key only\n(12)",
    "v_only": "Value only\n(12)",
    "all_qkv_reference": "All QKV\n(36)",
}
COLORS = {
    "deep_qkv": "#2E6F9E",
    "shallow_qkv": "#D17B47",
    "q_only": "#5B8DB8",
    "k_only": "#7AA6C2",
    "v_only": "#54A36B",
    "all_qkv_reference": "#555555",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", required=True)
    parser.add_argument(
        "--new-results-root",
        type=Path,
        default=ROOT / "paper_assets/02_experiments/glue_matrix_position_motivation",
    )
    parser.add_argument(
        "--sst2-results-root",
        type=Path,
        default=ROOT / "paper_assets/02_experiments/sst2_deep_shallow_cpu_1428849",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def run_id(task: str, strategy: str, seed: int) -> str:
    if task == "sst2":
        return f"SST2_MATRIX_POSITION_{strategy}_seed{seed}"
    return f"GLUE_MATRIX_POSITION_{task.upper()}_{strategy}_seed{seed}"


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, output_dir: Path, stem: str) -> None:
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    new_root = args.new_results_root.resolve()
    sst2_root = args.sst2_results_root.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else ROOT / "paper_assets/05_figures" / f"glue_matrix_position_motivation_{args.job_id}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    missing = []
    for task in TASKS:
        source_root = sst2_root if task == "sst2" else new_root
        for strategy in STRATEGIES:
            for seed in SEEDS:
                summary_path = source_root / run_id(task, strategy, seed) / "summary.json"
                if not summary_path.exists():
                    missing.append(str(summary_path.relative_to(ROOT)))
                    continue
                with summary_path.open(encoding="utf-8") as handle:
                    row = json.load(handle)
                row["_summary_path"] = str(summary_path.relative_to(ROOT))
                summaries.append(row)

    if missing and not args.allow_incomplete:
        raise FileNotFoundError("Missing expected summaries:\n" + "\n".join(missing))
    if not summaries:
        raise RuntimeError("No completed GLUE matrix-position runs were found")

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in summaries:
        grouped[(row["dataset"], row["method"])].append(row)

    aggregate_rows = []
    for task in TASKS:
        for strategy in STRATEGIES:
            rows = grouped.get((task, strategy), [])
            values = np.asarray(
                [float(row["best_validation_accuracy"]) for row in rows], dtype=float
            )
            aggregate_rows.append(
                {
                    "dataset": task,
                    "method": strategy,
                    "matrix_budget": 36 if strategy == "all_qkv_reference" else 12,
                    "metric": "best_validation_accuracy",
                    "n_seeds": len(values),
                    "mean": float(values.mean()) if len(values) else "",
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "min": float(values.min()) if len(values) else "",
                    "max": float(values.max()) if len(values) else "",
                }
            )
    aggregate_fields = [
        "dataset", "method", "matrix_budget", "metric", "n_seeds",
        "mean", "std", "min", "max",
    ]
    write_csv(output_dir / "aggregate_summary.csv", aggregate_rows, aggregate_fields)

    registry_rows = [
        {
            "run_id": row["run_id"],
            "dataset": row["dataset"],
            "method": row["method"],
            "seed": row["seed"],
            "metric": "best_validation_accuracy",
            "metric_value": row["best_validation_accuracy"],
            "config_path": row["config_path"],
            "raw_result_path": row["raw_result_path"],
            "summary_path": row["_summary_path"],
        }
        for row in summaries
    ]
    registry_fields = [
        "run_id", "dataset", "method", "seed", "metric", "metric_value",
        "config_path", "raw_result_path", "summary_path",
    ]
    write_csv(output_dir / "run_registry.csv", registry_rows, registry_fields)

    decisions = []
    for task in TASKS:
        shallow = {
            int(row["seed"]): float(row["best_validation_accuracy"])
            for row in grouped.get((task, "shallow_qkv"), [])
        }
        deep = {
            int(row["seed"]): float(row["best_validation_accuracy"])
            for row in grouped.get((task, "deep_qkv"), [])
        }
        common = sorted(set(shallow) & set(deep))
        differences = [deep[seed] - shallow[seed] for seed in common]
        decisions.append(
            {
                "dataset": task,
                "seeds": common,
                "deep_minus_shallow": differences,
                "mean_difference": float(np.mean(differences)) if differences else None,
            }
        )
    with (output_dir / "deep_vs_shallow_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {"job_id": str(args.job_id), "tasks": decisions, "missing": missing},
            handle,
            indent=2,
            ensure_ascii=True,
        )

    fig, axes = plt.subplots(2, 2, figsize=(7.15, 4.8))
    for ax, task in zip(axes.flat, TASKS):
        rows = [
            row for row in aggregate_rows
            if row["dataset"] == task and row["mean"] != ""
        ]
        methods = [row["method"] for row in rows]
        means = np.asarray([float(row["mean"]) for row in rows]) * 100
        errors = np.asarray([float(row["std"]) for row in rows]) * 100
        x = np.arange(len(rows))
        for index, (method, mean, error) in enumerate(zip(methods, means, errors)):
            ax.errorbar(
                index,
                mean,
                yerr=error,
                fmt="D" if method == "all_qkv_reference" else "o",
                markersize=4.7,
                markerfacecolor="white" if method == "all_qkv_reference" else COLORS[method],
                markeredgecolor="#333333",
                markeredgewidth=0.5,
                capsize=2.5,
                color=COLORS[method],
                elinewidth=1.0,
            )
        if len(means):
            margin = max(2.0, 2.5 * float(errors.max()))
            ax.set_ylim(max(0.0, float(means.min() - margin)), min(100.0, float(means.max() + margin)))
        ax.set_title(task.upper(), fontsize=9)
        ax.set_xticks(x, [LABELS[method] for method in methods], fontsize=5.2)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_ylabel("Best validation accuracy (%)", fontsize=7)
        ax.axvline(1.5, color="#A3A3A3", linewidth=0.55, linestyle=":")
        ax.axvline(4.5, color="#777777", linewidth=0.6, linestyle="--")
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.65)
    fig.tight_layout(pad=0.65, h_pad=1.0)
    save(fig, output_dir, "glue_matrix_position_best_accuracy")

    curves: dict[tuple[str, str], dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in summaries:
        metrics_path = ROOT / row["raw_result_path"]
        for metric_row in read_csv(metrics_path):
            value = metric_row["validation_accuracy"]
            if value == "":
                continue
            curves[(row["dataset"], row["method"])][int(metric_row["step"])].append(float(value))

    fig, axes = plt.subplots(2, 2, figsize=(7.15, 4.7), sharex=True)
    handles = []
    labels = []
    for ax, task in zip(axes.flat, TASKS):
        for strategy in STRATEGIES:
            task_curve = curves.get((task, strategy))
            if not task_curve:
                continue
            steps = sorted(task_curve)
            mean = np.asarray([np.mean(task_curve[step]) for step in steps])
            std = np.asarray([
                np.std(task_curve[step], ddof=1) if len(task_curve[step]) > 1 else 0.0
                for step in steps
            ])
            line, = ax.plot(steps, mean, color=COLORS[strategy], linewidth=1.25)
            ax.fill_between(steps, mean - std, mean + std, color=COLORS[strategy], alpha=0.10, linewidth=0)
            if task == TASKS[0]:
                handles.append(line)
                labels.append(LABELS[strategy].replace("\n", " "))
        ax.set_title(task.upper(), fontsize=9)
        ax.set_ylabel("Validation accuracy", fontsize=7)
        ax.grid(alpha=0.22, linewidth=0.5)
        ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Optimization steps", fontsize=7)
    fig.legend(handles, labels, ncol=3, loc="upper center", frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.91), pad=0.7)
    save(fig, output_dir, "glue_matrix_position_training_curves")

    print(f"Loaded {len(summaries)} runs; missing {len(missing)}")
    try:
        display_path = output_dir.relative_to(ROOT)
    except ValueError:
        display_path = output_dir
    print(f"Figures and registries written to {display_path}")


if __name__ == "__main__":
    main()
