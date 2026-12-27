# 2026-11-15：P2 训练长度复核与服务器调度消融

## 先前证据与问题

3 矩阵、20 步 P2 的结果见 `paper_assets/05_figures/experiment_p2_budgetscan_20261103/m3/paired_summary.csv`：Local 的 IID/early 配对均值为 -0.000246，Dirichlet 0.1/early 为 +0.040166；原 12 矩阵对应值分别约为 +0.002188 和 +0.137519。继续降至 1--2 矩阵无法与完整 Q/K/V 层维持相同矩阵数，因此不做这一不可比实验。50 步实验仅检查“20 步是否太短”的假设，不预设优势必须扩大。

## A：3 矩阵、50 步 P2 复核

保持原 P2 的 CIFAR100/ViT-base、IID/Dirichlet 1.0/Dirichlet 0.1、seed 2024/2025/2026、每种子五客户端、early/middle 两检查点、Local/Proxy 两种评分来源、同源 Matrix/Layer 共用评分与资源可行性规则；唯一训练协议变动为 20 -> 50 AdamW 步。固定 rank 8、三矩阵、相同分类头规则，先生成四组掩码，再对相同掩码去重训练。不复用 20 步损失数据。

| 阶段 | 作业 ID | 依赖 |
|---|---:|---|
| 9 组掩码 | 2092150 | 无 |
| 一个完整客户端/检查点训练预检 | 2092154 | 2092150 成功 |
| 其余 89 个客户端/检查点 | 2092155 | 2092154 成功 |
| 全量分析与图 | 2092156 | 2092155 成功 |

`run_id=p2_cifar100_<distribution>_seed<seed>`，`dataset=cifar100`，`method=Local-Matrix/Local-Layer/Proxy-Matrix/Proxy-Layer`，`seed=2024/2025/2026`，`metric=validation_loss_reduction`，`config_path=scripts/run_matrix_granularity_p2.py --matrix-count 3 --train-steps 50`，`raw_result_path=paper_assets/02_experiments/matrix_granularity_step50_20261115/m3/<run_id>/results/<checkpoint>_client<id>.csv`。分析输出：`paper_assets/05_figures/experiment_p2_step50_20261115/m3/`，包括运行账本、全量方法记录、逐客户端/逐种子配对差值和图。比较先在种子内跨五客户端汇总，再跨三个种子计算均值及样本标准差；展示全部划分、检查点和来源。只与同协议 20 步结果比较训练长度效应，不把新旧步数混成一张固定协议图。已完成：360 条方法记录，0 个不可行单元，33/36 个逐种子配对差值为正；但 3 矩阵的优势没有普遍超过原 12 矩阵动机实验，因此暂不替换正文图 1。完整结果与逐运行路径见 `paper_assets/05_figures/experiment_p2_step50_20261115/m3/summary_zh.md` 和同目录 `run_ledger.csv`。

## B：服务端调度规则消融

固定本地 FIM 评分、客户端配置菜单、位置相关显存模型、预算调度、训练与聚合，只替换服务器选择：`Full` 为原 MCKP/时延目标，`Greedy-Schedule` 按菜单配置的效用/成本比降序选取，`Random-Schedule` 用独立随机数流随机决定客户端顺序与可行配置。三者都遵守每轮预算、菜单时延可行性和每客户端最多一配置；实际预算使用量可能不同，必须报告，不能仅将准确率差异归因于调度算法。

固定三组任务：QNLI/Dirichlet 1.0/预算 4,800/80 轮；SST-2/Dirichlet 1.0/预算 7,200/80 轮；QQP/Dirichlet 1.0/预算 9,500/50 轮。每组 Full、贪心、随机各跑 seed 2024/2025/2026，共 27 个正式单元；每个种子的私有/代理数据哈希应在三方法间相同。预检 2092147（数组索引 0、3、6，两轮），正式作业 2092148（数组 0--26，依赖预检成功），自动分析 2092166（依赖正式作业成功）。运行入口为 `scripts/run_scheduler_ablation_20261115.slurm`，分析入口为 `scripts/review_scheduler_ablation_20261115.py`。

每个正式运行的 `metadata.json` 记录 `run_id`、`dataset`、`method`、`seed`、`metric=validation_accuracy`、`config_path=scripts/run_sst2_scoring_ablation_20261025.py`、`raw_result_path=evaluation_results/<dataset>/<run_id>/eval_Random_FIM.csv` 和有效调度变体；`run_id` 前缀为 `SCORE_ABL_SCHED_20261115`。汇总输出路径：`paper_assets/05_figures/scheduler_ablation_20261115/`。完整轮次、有效策略、数据划分和同种子第一轮菜单均通过自动核查。Full 与 Random 的累计预算接近，Full 的模型估计累计时间在 QNLI/SST-2/QQP 分别约低 63.1%/62.3%/60.6%，平均最终准确率均略高；Random 的平均最佳准确率在 QNLI、SST-2 更高。此六行完整结果已单独列入论文调度消融表，不与旧消融运行混算。Greedy 只消耗 500--800 的累计预算，远低于其他两方法的 4,799--9,500；其准确率差不构成公平的同预算调度证据，未纳入论文表。逐运行 `run_id`、配置和原始轨迹路径见同目录 `run_ledger.csv`；逐种子差值和全部三方法数值见 `paired_seed_differences.csv`、`summary.csv`。

## C：客户端归一化范围诊断

旧 QNLI IID/D1 与 SST-2 D1 的 Server-Proxy 结果常优于 Full；现有跨客户端统一最大值归一化可能压低部分本地客户端的整个评分尺度。新 `Local-Norm` 仅把评分分母从所选客户端的全局最大值改为该客户端自身最大值，仍使用本地 FIM、相同深度校准、客户端 DP、服务器 MCKP、训练和聚合；该操作属于实验专用评分尺度诊断，不改主方法。

固定 QNLI/IID/4,800/80 轮、QNLI/Dirichlet 1.0/4,800/80 轮、SST-2/Dirichlet 1.0/4,800/80 轮。每组 Full 和 Local-Norm 各跑 seed 2024/2025/2026，共 18 个正式单元。两轮预检作业 2092169（索引 0、3），正式作业 2092171（索引 0--17，依赖预检成功），分析作业 2092173（依赖正式作业成功）。运行入口为 `scripts/run_local_norm_ablation_20261115.slurm`。

正式 `run_id` 前缀为 `SCORE_ABL_LOCALNORM_20261115`；`dataset=qnli/sst2`，`method=Full/Local-Norm`，`seed=2024/2025/2026`，`metric=validation_accuracy`，`config_path=scripts/run_sst2_scoring_ablation_20261025.py`，`raw_result_path=evaluation_results/<dataset>/<run_id>/eval_Random_FIM.csv`。`metadata.json` 记录有效策略和 `normalization_scope`。分析路径：`paper_assets/05_figures/local_norm_ablation_20261115/`。已完成 18 个正式单元：Local-Norm 在 QNLI IID 的平均最终准确率比 Full 低 1.47 个百分点，在 QNLI/Dirichlet 1.0 高 0.67 个百分点，在 SST-2/Dirichlet 1.0 低 0.20 个百分点；方向不稳定，暂不纳入论文。全部逐运行 `run_id`、配置和原始轨迹路径见同目录 `run_ledger.csv`，配对差值见 `paired_seed_differences.csv`。

以上判断仅针对这批固定协议运行；原始结果保持不变。
