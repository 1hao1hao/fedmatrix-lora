#!/usr/bin/env python3
"""Audit the fixed Full/greedy/random scheduler comparison."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_assets/05_figures/scheduler_ablation_20261115"
SETTINGS = (("qnli", "dirichlet:1.0", 4800, 80),
            ("sst2", "dirichlet:1.0", 7200, 80),
            ("qqp", "dirichlet:1.0", 9500, 50))
METHODS = ("Full", "Greedy-Schedule", "Random-Schedule")
SEEDS = (2024, 2025, 2026)
COLORS = ("#21496b", "#db8525", "#248878")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    runs = {}
    for dataset, _, _, _ in SETTINGS:
        for path in (ROOT / "evaluation_results" / dataset).glob(
                "SCORE_ABL_SCHED_20261115_*/metadata.json"):
            metadata = json.loads(path.read_text(encoding="utf-8"))
            if metadata.get("pilot"):
                continue
            key = (metadata["dataset"], metadata["distribution"],
                   int(metadata["budget"]), int(metadata["rounds"]),
                   metadata["method"], int(metadata["seed"]))
            if key in runs:
                raise RuntimeError(f"Duplicate formal run: {key}")
            if metadata["effective_allocation_strategy"] != "Random_FIM":
                raise RuntimeError(f"Unexpected profiling strategy: {path}")
            if metadata["scheduler_variant"] != (
                    metadata["method"] if metadata["method"].endswith("-Schedule") else "MCKP"):
                raise RuntimeError(f"Wrong scheduler: {path}")
            result_path = ROOT / metadata["raw_result_path"]
            with result_path.open(newline="", encoding="utf-8") as handle:
                trace = list(csv.DictReader(handle))
            if len(trace) != metadata["rounds"] or int(trace[-1]["Round"]) != metadata["rounds"]:
                raise RuntimeError(f"Incomplete rounds: {result_path}")
            menu_path = ROOT / metadata["trace_dir"] / "scheduler_trace_Random_FIM.csv"
            with menu_path.open(newline="", encoding="utf-8") as handle:
                first_round = [row for row in csv.DictReader(handle) if row["round"] == "1"]
            if not first_round:
                raise RuntimeError(f"Missing first-round scheduler menu: {menu_path}")
            menu_signature = tuple(sorted((row["client_id"], row["config_index"],
                                           row["value"], row["cost"], row["delay"],
                                           row["active_indices"]) for row in first_round))
            selected = [row for row in first_round if row["selected"] == "1"]
            first_cost = sum(float(row["cost"]) for row in selected)
            first_value = sum(float(row["value"]) for row in selected)
            first_delay = max((float(row["delay"]) for row in selected), default=0.0)
            first_objective = first_value - float(metadata["lambda_prime"]) * first_delay
            runs[key] = (metadata, trace, path, menu_signature, first_objective, first_cost)

    expected = {(dataset, distribution, budget, rounds, method, seed)
                for dataset, distribution, budget, rounds in SETTINGS
                for method in METHODS for seed in SEEDS}
    if set(runs) != expected:
        raise RuntimeError(f"Missing {expected - set(runs)}; unexpected {set(runs) - expected}")

    ledger = []
    for setting in SETTINGS:
        for seed in SEEDS:
            peers = [runs[(*setting, method, seed)][0] for method in METHODS]
            menus = [runs[(*setting, method, seed)][3] for method in METHODS]
            if not (menus[0] == menus[1] == menus[2]):
                raise RuntimeError(f"Different first-round menus: {setting}/seed{seed}")
            for field in ("private_indices_sha256", "proxy_indices_sha256"):
                if len({run[field] for run in peers}) != 1:
                    raise RuntimeError(f"Unpaired {field}: {setting}/seed{seed}")
            for method in METHODS:
                metadata, trace, metadata_path, _, first_objective, first_cost = runs[
                    (*setting, method, seed)]
                accuracy = [float(row["Accuracy"]) for row in trace]
                ledger.append({
                    "run_id": metadata["run_id"], "dataset": setting[0],
                    "distribution": setting[1], "method": method, "seed": seed,
                    "metric": "validation_accuracy", "config_path": str(metadata_path.relative_to(ROOT)),
                    "raw_result_path": metadata["raw_result_path"], "rounds": len(trace),
                    "final_accuracy": accuracy[-1], "best_accuracy": max(accuracy),
                    "consumed_budget": float(trace[-1]["Cumulative_Budget"]),
                    "modeled_elapsed_time": float(trace[-1]["Cumulative_Time"]),
                    "first_round_profile_objective": first_objective,
                    "first_round_selected_cost": first_cost,
                })

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "run_ledger.csv", ledger)
    by_key = {(r["dataset"], r["distribution"], r["method"], r["seed"]): r for r in ledger}
    paired = []
    summary = []
    for dataset, distribution, budget, _ in SETTINGS:
        for method in METHODS:
            group = [by_key[dataset, distribution, method, seed] for seed in SEEDS]
            summary.append({
                "dataset": dataset, "distribution": distribution, "budget_cap": budget,
                "method": method, "n_seeds": len(group),
                "mean_final_accuracy": statistics.mean(r["final_accuracy"] for r in group),
                "std_final_accuracy": statistics.stdev(r["final_accuracy"] for r in group),
                "mean_best_accuracy": statistics.mean(r["best_accuracy"] for r in group),
                "std_best_accuracy": statistics.stdev(r["best_accuracy"] for r in group),
                "mean_consumed_budget": statistics.mean(r["consumed_budget"] for r in group),
                "mean_modeled_time": statistics.mean(r["modeled_elapsed_time"] for r in group),
                "mean_first_round_profile_objective": statistics.mean(
                    r["first_round_profile_objective"] for r in group),
            })
        for seed in SEEDS:
            full = by_key[dataset, distribution, "Full", seed]
            for method in METHODS[1:]:
                other = by_key[dataset, distribution, method, seed]
                paired.append({
                    "dataset": dataset, "distribution": distribution, "budget_cap": budget,
                    "seed": seed, "comparison": f"Full-{method}",
                    "final_accuracy_difference": full["final_accuracy"] - other["final_accuracy"],
                    "best_accuracy_difference": full["best_accuracy"] - other["best_accuracy"],
                    "consumed_budget_difference": full["consumed_budget"] - other["consumed_budget"],
                    "modeled_time_difference": full["modeled_elapsed_time"] - other["modeled_elapsed_time"],
                })
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "paired_seed_differences.csv", paired)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), sharey=True)
    for ax, (dataset, distribution, _, _) in zip(axes, SETTINGS):
        subset = [r for r in summary if r["dataset"] == dataset and r["distribution"] == distribution]
        for index, (method, color) in enumerate(zip(METHODS, COLORS)):
            row = next(r for r in subset if r["method"] == method)
            ax.errorbar(index, row["mean_final_accuracy"], yerr=row["std_final_accuracy"],
                        fmt="o", capsize=3, color=color, markersize=5)
        ax.set_title(f"{dataset.upper()} / Dirichlet 1.0", fontsize=9)
        ax.set_xticks(range(3), ("Full", "Greedy", "Random"), fontsize=7)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Final validation accuracy", fontsize=8)
    fig.tight_layout(pad=.8)
    fig.savefig(OUT / "scheduler_final_accuracy.pdf")
    fig.savefig(OUT / "scheduler_final_accuracy.png", dpi=220)
    plt.close(fig)
    print(f"Reviewed {len(ledger)} formal runs; outputs in {OUT}")


if __name__ == "__main__":
    main()
