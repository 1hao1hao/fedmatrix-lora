# P2 固定协议结果：3 个矩阵

共保留 360 条方法记录；不可行记录 0 条。
复用原 P 非首配置的方法记录 0 条；本次新训练去重后 266 个配置。

正值表示矩阵级选择的 50 步验证损失下降大于完整层绑定；误差为先在每个种子内跨 5 客户端求均值、再跨 3 种子计算的样本标准差。

| 划分 | 检查点 | 来源 | Matrix-Layer 均值±标准差 |
|---|---|---|---:|
| iid | early | Local | +0.01408 ± 0.01856 |
| iid | early | Proxy | +0.02143 ± 0.01963 |
| iid | middle | Local | +0.01720 ± 0.01665 |
| iid | middle | Proxy | +0.00054 ± 0.02447 |
| dirichlet:1.0 | early | Local | +0.05872 ± 0.01747 |
| dirichlet:1.0 | early | Proxy | +0.05652 ± 0.00870 |
| dirichlet:1.0 | middle | Local | +0.01793 ± 0.00726 |
| dirichlet:1.0 | middle | Proxy | +0.01114 ± 0.00647 |
| dirichlet:0.1 | early | Local | +0.05727 ± 0.02723 |
| dirichlet:0.1 | early | Proxy | +0.07474 ± 0.00964 |
| dirichlet:0.1 | middle | Local | +0.02274 ± 0.01070 |
| dirichlet:0.1 | middle | Proxy | +0.03341 ± 0.01684 |

逐种子配对均值：33/36 为正；逐客户端配对：156/180 为正。负值也完整保存在 paired_seed_differences.csv 和 paired_client_differences.csv。
图中各划分采用独立纵轴刻度，以便同时看清 IID 与 Dirichlet 0.1 的差值。

本实验保持 rank=8、3 个矩阵、相同评分来源/深度校准/归一化、原 P 的训练及验证划分；没有调参或删选负结果。
跨划分比较不能单独归因于数据异构性，因为原 P 深度系数也随划分变化。
