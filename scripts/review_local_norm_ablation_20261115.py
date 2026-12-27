#!/usr/bin/env python3
"""Audit the paired Full versus client-local score normalization runs."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_assets/05_figures/local_norm_ablation_20261115"
SETTINGS = (("qnli", "iid", 4800), ("qnli", "dirichlet:1.0", 4800),
            ("sst2", "dirichlet:1.0", 4800))
METHODS = ("Full", "Local-Norm")
SEEDS = (2024, 2025, 2026)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    runs = {}
    for dataset in ("qnli", "sst2"):
        for path in (ROOT / "evaluation_results" / dataset).glob(
                "SCORE_ABL_LOCALNORM_20261115_*/metadata.json"):
            metadata = json.loads(path.read_text(encoding="utf-8"))
            if metadata.get("pilot"):
                continue
            key = (metadata["dataset"], metadata["distribution"], int(metadata["budget"]),
                   metadata["method"], int(metadata["seed"]))
            if key in runs:
                raise RuntimeError(f"Duplicate run: {key}")
            if (metadata["effective_allocation_strategy"] != "Random_FIM" or
                    metadata["normalization_scope"] !=
                    ("client" if metadata["method"] == "Local-Norm" else "global")):
                raise RuntimeError(f"Wrong effective strategy or score scale: {path}")
            with (ROOT / metadata["raw_result_path"]).open(newline="", encoding="utf-8") as handle:
                trace = list(csv.DictReader(handle))
            if len(trace) != 80 or int(trace[-1]["Round"]) != 80:
                raise RuntimeError(f"Incomplete run: {path}")
            runs[key] = (metadata, trace, path)
    expected = {(dataset, distribution, budget, method, seed)
                for dataset, distribution, budget in SETTINGS
                for method in METHODS for seed in SEEDS}
    if set(runs) != expected:
        raise RuntimeError(f"Missing {expected - set(runs)}; unexpected {set(runs) - expected}")

    ledger = []
    for dataset, distribution, budget in SETTINGS:
        for seed in SEEDS:
            peers = [runs[dataset, distribution, budget, method, seed][0] for method in METHODS]
            for field in ("private_indices_sha256", "proxy_indices_sha256"):
                if peers[0][field] != peers[1][field]:
                    raise RuntimeError(f"Unpaired {field}: {dataset}/{distribution}/seed{seed}")
            for method in METHODS:
                metadata, trace, path = runs[dataset, distribution, budget, method, seed]
                accuracies = [float(row["Accuracy"]) for row in trace]
                ledger.append({
                    "run_id": metadata["run_id"], "dataset": dataset,
                    "distribution": distribution, "method": method, "seed": seed,
                    "metric": "validation_accuracy", "config_path": str(path.relative_to(ROOT)),
                    "raw_result_path": metadata["raw_result_path"],
                    "final_accuracy": accuracies[-1], "best_accuracy": max(accuracies),
                    "consumed_budget": float(trace[-1]["Cumulative_Budget"]),
                    "modeled_elapsed_time": float(trace[-1]["Cumulative_Time"]),
                })
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "run_ledger.csv", ledger)
    indexed = {(r["dataset"], r["distribution"], r["method"], r["seed"]): r for r in ledger}
    paired, summary = [], []
    for dataset, distribution, budget in SETTINGS:
        for seed in SEEDS:
            full = indexed[dataset, distribution, "Full", seed]
            local = indexed[dataset, distribution, "Local-Norm", seed]
            paired.append({
                "dataset": dataset, "distribution": distribution, "budget_cap": budget,
                "seed": seed,
                "local_minus_full_final": local["final_accuracy"] - full["final_accuracy"],
                "local_minus_full_best": local["best_accuracy"] - full["best_accuracy"],
                "local_minus_full_budget": local["consumed_budget"] - full["consumed_budget"],
                "local_minus_full_time": local["modeled_elapsed_time"] - full["modeled_elapsed_time"],
            })
        for method in METHODS:
            group = [indexed[dataset, distribution, method, seed] for seed in SEEDS]
            summary.append({
                "dataset": dataset, "distribution": distribution, "budget_cap": budget,
                "method": method, "n_seeds": 3,
                "mean_final_accuracy": statistics.mean(r["final_accuracy"] for r in group),
                "std_final_accuracy": statistics.stdev(r["final_accuracy"] for r in group),
                "mean_best_accuracy": statistics.mean(r["best_accuracy"] for r in group),
                "std_best_accuracy": statistics.stdev(r["best_accuracy"] for r in group),
                "mean_consumed_budget": statistics.mean(r["consumed_budget"] for r in group),
            })
    write_csv(OUT / "paired_seed_differences.csv", paired)
    write_csv(OUT / "summary.csv", summary)

    labels = ("QNLI / IID", "QNLI / Dirichlet 1.0", "SST-2 / Dirichlet 1.0")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), sharey=False)
    for ax, setting, label in zip(axes, SETTINGS, labels):
        group = [r for r in summary if (r["dataset"], r["distribution"], r["budget_cap"]) == setting]
        for index, method in enumerate(METHODS):
            row = next(r for r in group if r["method"] == method)
            ax.errorbar(index, row["mean_final_accuracy"], yerr=row["std_final_accuracy"],
                        fmt="o", color=("#21496b", "#db8525")[index], capsize=3)
        ax.set_xticks((0, 1), ("Full", "Local-Norm"), fontsize=7)
        ax.set_title(label, fontsize=8)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Final validation accuracy", fontsize=8)
    fig.tight_layout(pad=.8)
    fig.savefig(OUT / "local_norm_final_accuracy.pdf")
    fig.savefig(OUT / "local_norm_final_accuracy.png", dpi=220)
    plt.close(fig)
    print(f"Reviewed {len(ledger)} formal runs; outputs in {OUT}")


if __name__ == "__main__":
    main()
