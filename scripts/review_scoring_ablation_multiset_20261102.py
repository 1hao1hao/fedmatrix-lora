#!/usr/bin/env python3
"""Audit the fixed 2026-11-02 ablation grid without changing raw results."""

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation_results"
OUTPUT = ROOT / "paper_assets/02_experiments"
VARIANTS = ("Full", "Server-Proxy", "Layer-Level", "No-Depth")
SEEDS = (2024, 2025, 2026)
SETTINGS = (
    ("qnli", "iid", 4800),
    ("qnli", "dirichlet:1.0", 4800),
    ("qnli", "dirichlet:1.0", 7000),
    ("sst2", "dirichlet:1.0", 4800),
)


def mean_sd(values):
    return f"{statistics.mean(values):.2f} +/- {statistics.stdev(values):.2f}"


def main():
    records = {}
    for metadata_path in RESULTS.glob("*/SCORE_ABL_MULTI_20261102_*/metadata.json"):
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        key = (meta["dataset"], meta["distribution"], meta["budget"], meta["method"], meta["seed"])
        if key in records:
            raise RuntimeError(f"Duplicate experiment cell: {key}")
        raw_path = ROOT / meta["raw_result_path"]
        with raw_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if [int(row["Round"]) for row in rows] != list(range(1, meta["rounds"] + 1)):
            raise RuntimeError(f"Incomplete or duplicate rounds: {raw_path}")
        accuracy = [float(row["Accuracy"]) for row in rows]
        cumulative_budget = float(rows[-1]["Cumulative_Budget"])
        if not 0 <= meta["budget"] - cumulative_budget <= 3:
            raise RuntimeError(f"Unexpected budget consumption: {raw_path}")
        if not all(0 <= value <= 1 for value in accuracy):
            raise RuntimeError(f"Invalid accuracy: {raw_path}")
        records[key] = {
            "run_id": meta["run_id"], "dataset": meta["dataset"],
            "distribution": meta["distribution"], "budget_cap": meta["budget"],
            "method": meta["method"], "seed": meta["seed"],
            "metric": meta["metric"],
            "config_path": str(metadata_path.relative_to(ROOT)),
            "raw_result_path": meta["raw_result_path"],
            "rounds": len(rows), "final_accuracy_pct": accuracy[-1] * 100,
            "best_accuracy_pct": max(accuracy) * 100,
            "consumed_budget": cumulative_budget,
            "modeled_elapsed_time": float(rows[-1]["Cumulative_Time"]),
        }
    expected = {(dataset, dist, budget, method, seed)
                for dataset, dist, budget in SETTINGS
                for method in VARIANTS for seed in SEEDS}
    if set(records) != expected:
        raise RuntimeError(f"Missing: {sorted(expected - set(records))}; unexpected: {sorted(set(records) - expected)}")

    ledger_path = OUTPUT / "scoring_ablation_multiset_20261102_ledger.csv"
    with ledger_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(records.values()))))
        writer.writeheader()
        for key in sorted(records):
            writer.writerow(records[key])

    lines = [
        "# 2026-11-02 多场景消融结果核查", "",
        "结论：48/48 个预定单元均有 80 轮原始评估 CSV，预算消耗在上限 0--3 单位内。新结果支持矩阵粒度；共享代理评分常优于 Full。重要更正：旧 No-Depth 行只在文件名中标记了变体，FedEnv 实际仍运行 Random_FIM，因此这些行无效，不能用于深度校准推断。不能替换当前论文 Table V。", "",
        "实验协议和作业号见 `scoring_ablation_multiset_20261102_submission.md`；全部 run_id、dataset、method、seed、metric、config_path、raw_result_path 及最终/最佳指标见 `scoring_ablation_multiset_20261102_ledger.csv`。下表数值均为验证准确率百分点，报告三种子均值 +/- 样本标准差；`Full-消融` 为按同一 seed 配对后取均值。", "",
        "| 数据集/分布/预算 | 变体 | Final (%) | Best (%) | Full-消融 Final (pp) | Full-消融 Best (pp) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset, dist, budget in SETTINGS:
        setting = (dataset, dist, budget)
        full = [records[(*setting, "Full", seed)] for seed in SEEDS]
        for method in VARIANTS:
            values = [records[(*setting, method, seed)] for seed in SEEDS]
            final = mean_sd([item["final_accuracy_pct"] for item in values])
            best = mean_sd([item["best_accuracy_pct"] for item in values])
            if method == "Full":
                delta_final = delta_best = "--"
            else:
                final_gain = statistics.mean(a["final_accuracy_pct"] - b["final_accuracy_pct"] for a, b in zip(full, values))
                best_gain = statistics.mean(a["best_accuracy_pct"] - b["best_accuracy_pct"] for a, b in zip(full, values))
                delta_final = f"{final_gain:+.2f}" if abs(final_gain) >= 0.005 else "0.00"
                delta_best = f"{best_gain:+.2f}" if abs(best_gain) >= 0.005 else "0.00"
            label = "No-Depth [invalid]" if method == "No-Depth" else method
            lines.append(f"| {dataset}/{dist}/{budget} | {label} | {final} | {best} | {delta_final} | {delta_best} |")
    lines.extend([
        "", "## 逐种子配对差值", "",
        "数值为 Full 减去对应消融，单位均为准确率百分点；保留负值。", "",
        "| 数据集/分布/预算 | 消融组 | seed 2024 Final/Best | seed 2025 Final/Best | seed 2026 Final/Best |",
        "|---|---|---:|---:|---:|",
    ])
    for dataset, dist, budget in SETTINGS:
        setting = (dataset, dist, budget)
        for method in VARIANTS[1:]:
            differences = []
            for seed in SEEDS:
                full = records[(*setting, "Full", seed)]
                ablated = records[(*setting, method, seed)]
                differences.append(
                    f"{full['final_accuracy_pct'] - ablated['final_accuracy_pct']:+.2f} / "
                    f"{full['best_accuracy_pct'] - ablated['best_accuracy_pct']:+.2f}"
                )
            label = "No-Depth [invalid]" if method == "No-Depth" else method
            lines.append(f"| {dataset}/{dist}/{budget} | {label} | {' | '.join(differences)} |")
    lines.extend([
        "", "## 解读", "",
        "- QNLI/IID/4,800 与 QNLI/D1/4,800：Full 比 Layer-Level 的最终准确率分别高 9.67 和 12.60 pp；三种子的配对差值均为正。SST-2/D1/4,800 的对应均值为 6.07 pp，但种子间波动较大。",
        "- Server-Proxy 在 QNLI 的三个设置中均高于 Full；旧 No-Depth 行未执行去深度校准，见下方审计注意，不能据此评价深度校准。",
        "- QNLI/D1/7,000 的 Layer-Level 最终准确率标准差为 3.60 pp，说明不能仅凭均值断言差距稳定。",
        "- 与原 Table V 相比，这批运行更凸显矩阵粒度，但损害了整张消融表对三个组件均有贡献的论证；尤其 QNLI 绝对准确率明显低于论文主实验，应避免将其包装为主实验性能。",
        "", "## 审计注意", "",
        "- 数据来自验证集前 500 条样本（`scripts/run_sst2_scoring_ablation_20261025.py`）；每组变体使用同一种子、私有/代理拆分与训练协议。累计预算只差离散化余量。",
        "- Server-Proxy 每次刷新合并 10 个互不重叠的 16 样本代理小批次，而单客户端本地评分用一个小批次。因此评分来源之外，评分样本量/计算量也不同；本实验不支持严格的等开销归因。",
        "- [TODO-CODE-CHECK] 旧脚本构造 FedEnv 时固定 `allocation_strategy=Random_FIM`；EvaluationRunner 接收的 `Random_FIM_NoDepth` 只用于输出文件名。旧 No-Depth 的 score/selection trace 方法均为 Random_FIM；原论文 Table V 的 SST-2/7,200 No-Depth 行也受影响，必须用修正入口重新补跑。旧记录保留供审计，不用于论文结论。",
        "- [TODO-METADATA] QNLI 的 `metadata.json` 中 `proxy_source` 文本仍写成 `SST-2 training split only`；实际数据集由 `dataset=qnli` 加载，代理样本从相应训练集抽取。原始元数据不改动。",
        "- 未核实目标外的模型表现；不据此修改论文公式、主实验结果或训练代码。",
    ])
    review_path = OUTPUT / "scoring_ablation_multiset_20261102_review.md"
    review_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Audited {len(records)} runs; wrote {ledger_path} and {review_path}")


if __name__ == "__main__":
    main()
