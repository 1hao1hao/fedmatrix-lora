# 作者核查表（不随匿名稿提交）
|证据|处理|
|---|---|
|旧表 V QNLI|SCORE_ABL_MULTI_20261102_QNLI_D1_B4800_R80，未找到对应末轮权重；保留原开发子集，单独核对选择记录。|
|新短程|独立重划分，不复用联邦末轮模型。|
|旧主表|逐行核对原始日志，未核实的评分重叠、成本或种子不支持公平性断言。|
|CIFAR|随附 audit_fedmatrix.py 复算 90 对，82 正，18/18 种子均值为正。|
|作者负责|OpenReview 资格、COI、授权、作者顺序、审稿服务、匿名和 AI 披露由作者确认。|

代码定位：main_drl.py:310、325 和 models/server.py:803 对应前 500/32 行及代理批次；不能代替各运行 ID 核查。scripts/run_sst2_scoring_ablation_20261025.py:252–282 独立预留训练代理；models/client.py:1618–1699、models/server.py:307、937–995 分别为画像、缩放与刷新。models/client.py:1020、models/lora_utils.py:114–167 和 models/server.py:744 为任务头、挂载、参数返回和按键聚合。models/metrics.py:211–272 为八批、贪心解码及 ROUGE。历史头部传输量、权重绑定、设备实测、量化实际执行均 [TODO-CODE-CHECK]。原始评估 ID 和资源抽样缺口见 main.csv。

主实验和 QNLI 逐运行标识、数据集、方法、种子、指标、配置与原始路径见 main.csv、qnli.csv。调度见 paper_assets/05_figures/scheduler_ablation_20261115/run_ledger.csv；SST-2 见 paper_assets/05_figures/experiment_20261025/P_A_B_review/B_run_summary.csv（不取旧 No-Depth），修正版见 evaluation_results/sst2/SCORE_ABL_NODEPTHFIX_20261103_SST2_D1_B7200_R80_NoDepth_seed*/metadata.json。视觉来源见 scripts/audit_fedmatrix.py:75–90。QNLI 短程诊断（2480043_0 至 2480043_2）基于独立暖启动划分，指标为本地留出交叉熵下降，逐项记录见 probe_ledger.csv。
