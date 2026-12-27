基于仓库 `1hao1hao/fedmatrix-lora` 最新主稿修改：

- 英文：`paper_assets/04_manuscript/main.tex`
- 中文：`paper_assets/04_manuscript/main_zh.tex`

**严格按下述定位替换，不自行润色、扩写、删减、调整实验或修改论证结论。以英文稿为内容基准，中文稿逐段忠实同步。**

### 一、重写 I. Introduction 的正文

保留 `\section{Introduction}`、Fig.1 环境及其图注、原有贡献列表的位置和章节导航。将引言中从 `Foundation models provide reusable representations` 到 `Our contributions are threefold:` 之间的普通正文段落，按原先顺序替换为以下文本；Fig.1 原样放在下面第三段之后。

**第1段：联邦学习与 LoRA 基础**

Large pretrained models are increasingly adapted to tasks whose training data are distributed across organizations or devices. Federated learning (FL) enables these participants, referred to as clients, to improve a shared model without pooling their raw data~\cite{mcmahan2017communication,kairouz2021advances}. However, updating all model weights can exceed the memory, computation, and communication capacities of individual clients. Low-rank adaptation (LoRA) reduces this burden by freezing the pretrained backbone and training compact low-rank factors attached to selected weight projections~\cite{hu2022lora}. Federated LoRA therefore reduces the trainable footprint, but leaves an important resource-allocation question: which adapter parameters should each client update?

**第2段：Rank → Layer**

A common way to accommodate heterogeneous clients is to adjust the LoRA rank, namely the inner dimension of its trainable low-rank factors. Lower ranks reduce adapter parameters and associated optimizer states. Nevertheless, training memory also includes intermediate activations required for backpropagation, whose cost does not necessarily decrease proportionally with rank. Fed-HeLLo addresses this distinction through heterogeneous allocation of trainable LoRA layers according to client resources and layer importance~\cite{zhang2025fedhello}. This shifts the allocation decision from how much capacity to assign within an adapter to which locations in the network should receive updates.

**第3段：Layer → Matrix**

Layer-level allocation is a useful step toward selective adaptation, but its granularity can still constrain the choice of trainable parameters. A Transformer block contains distinct projections, including Query (Q), Key (K), and Value (V), each of which can receive an independent LoRA update. Previous studies have shown that adaptation value need not be uniform across projections or depths~\cite{hu2022lora,fm_adalora2023}. When these projections are bound into an indivisible layer-level choice, updating one useful projection also consumes budget on the others in that group. Matrix-level selection relaxes this coupling by allowing useful projections to be selected across different blocks. This raises a natural question: under the same importance criterion and training budget, does independent matrix selection improve adaptation over whole-layer grouping?

**第4段：Fig.1 前置实验**

To examine this question, we compare independent matrix selection with whole-layer allocation using the same client-local importance scores. Both schemes activate 12 rank-8 Q/K/V adapters on CIFAR100/ViT-base, but the former selects individual projections whereas the latter selects four complete Q/K/V groups. The comparison covers three data partitions and two starting checkpoints, with matched short-term training runs. As shown in Fig.~\ref{fig:fm-motivation}, matrix-level selection achieves larger held-out validation-loss reductions in all six partition--checkpoint means and all 18 seed-level paired means. This observation motivates target-matrix granularity as a practical dimension of resource-constrained adaptation.

**在本段之后保留原 Fig.1 环境，不修改图片和 caption。**

**第5段：引出本地矩阵重要性评分**

Independent selection introduces a further question: which matrices should a particular client train? Although clients share the current global adapter, their local data may induce different sensitivities to the same target projection. We therefore use a client-specific matrix importance score, computed from the squared gradients of the local loss, to estimate the relative value of candidate updates. This lightweight assessment uses data already available on each client and does not require an additional server-held proxy dataset. The scores guide which target projections deserve the limited training budget.

**第6段：重要性评分 → 资源调度**

Importance scores alone, however, do not determine which updates can actually be executed. Clients have different memory capacities and training speeds, while the server must coordinate their decisions under a shared round budget and synchronization deadline. The resulting problem therefore couples two decisions: estimating matrix importance from each client's data and translating these scores into feasible training configurations that can be coordinated across clients.

**第7段：方法总结**

We propose FedMATRIX-LoRA to address these coupled decisions. Each client computes matrix importance scores using a local mini-batch, applies position-aware calibration, and generates candidate configurations satisfying its resource limits. The server jointly selects client configurations under the shared budget and latency objective. Selected clients train their assigned LoRA factors, and matrix-wise aggregation combines updates from potentially different client subsets into the global adapter. The framework thus connects fine-grained, client-aware target selection with resource-feasible federated training.

在 `Our contributions are threefold:` 后，保留原来三条贡献的结构和第三条内容。仅将第二条开头的 `local matrix profiling` 改为 `client-local matrix importance scoring`。第一条不改。

### 二、统一评分相关术语

全文采用以下含义，不允许创造其他同义概念：

- `matrix importance score`：单个矩阵的重要性评分。
- `raw score`：公式 `eq:fim` 的梯度平方评分。
- `depth-calibrated score`：公式 `eq:depth` 的位置校准后评分。
- `configuration utility`：所选矩阵评分经归一化后相加形成的配置效用。
- `profiling`：只在描述计算评分这一过程时使用，不把它写成另一种评分机制。

在英文摘要中，将：

`Clients estimate update priorities from local gradient profiles`

替换为：

`Clients compute matrix importance scores from local gradients`

在 IV-A Framework Overview 中，将 `Clients profile the current adapter on local data` 替换为 `Clients compute matrix importance scores using local data`。

IV-B 小节标题改为：

`\subsection{Client-Conditioned Matrix Importance Scoring}\label{sec:fm-profiling}`

保留原 label，不改 Fig.2 文件及其内部标注，不全局机械替换 `profile` 等单词。

### 三、IV-B：精简位置校准解释

保留公式 `eq:fim`、`eq:depth`、`eq:normalization` 以及所有数学符号。

将 `\noindent\textbf{Client-conditioned assessment.}` 及其后第一个普通段落替换为：

`\noindent\textbf{Local matrix importance.}`

Matrix-level allocation requires an importance score for each candidate projection. At the current global adapter, gradients of a client's local loss describe the sensitivity of that client's objective to the associated LoRA parameters. We use these gradients to score candidate matrices before selecting a trainable subset. The raw score and its depth-calibrated counterpart represent two forms of the same importance estimate; configuration utility subsequently combines the scores of selected matrices.

保留 `A single-pass gradient score` 的公式和主要解释，不修改梯度计算定义。

将 `Shared positional calibration.` 标题和从 `The raw scores are supplemented` 开始、直至 `Configuration utility and refresh.` 标题之前的正文与公式区块替换为：

`\noindent\textbf{Depth-calibrated importance scores.}`

Raw gradient scores capture local sensitivity but do not explicitly account for the position of a target projection within the network. Motivated by prior evidence on depth-dependent adaptation and resource trade-offs~\cite{liu2025legend}, we introduce a multiplicative positional factor:

**此处原样保留已有 `eq:depth` 公式环境。**

where $d_j=(j-1)/(L-1)$ denotes the normalized target position and $\rho$ controls the strength of the positional preference. The multiplier adjusts each client's gradient-based importance scores without imposing a common selection mask. Its contribution is examined separately in Section~\ref{sec:fm-ablations}.

将原来从 IV-B 删除的具体参数设置移到 V-A Evaluation Setup，在系统和训练参数介绍段落末尾增加且只增加这一句：

For positional calibration, we use $\rho=1+1.5\mathbb I_{\mathrm{pair}}+\eta$, where $\mathbb I_{\mathrm{pair}}$ indicates sentence-pair tasks and $\eta=0,1,2$ for IID, moderate non-IID, and severe non-IID settings, respectively.

其他公式及方法不改。

### 四、V-D：重新解释 Table IV

定位：

`\subsection{Scoring Reliability}\label{sec:fm-score-study}`

保留小节标题、label 和 `\input{generated/fm_a_verified_table.tex}`。将该小节中表格之前的两段正文替换为以下两段：

An importance score is useful for configuration selection only if it can distinguish configurations that deliver different adaptation gains. We evaluate 12 feasible, equal-budget matrix configurations for each client at each checkpoint. Before training, every configuration receives two predicted utilities: the sum of its selected matrices' raw gradient scores and the corresponding sum after depth calibration. We then train each configuration for 20 steps from a matched model state and measure its reduction in held-out validation loss. This directly compares predicted configuration utility with observed short-term adaptation gain.

We quantify the agreement using Spearman's rank correlation coefficient, denoted by $r_s$. A larger positive coefficient means that configurations assigned higher importance scores also tend to achieve larger actual loss reductions. Correlation is computed separately for each client's 12 configurations; we then average across clients within a seed and report the mean and sample standard deviation across three seeds.

在表格 `\input{generated/fm_a_verified_table.tex}` 之后，将原分析段落替换为：

Table~\ref{tab:fm-score-reliability} shows positive ranking correlations for both scoring variants across all six settings. The depth-calibrated scores achieve mean correlations between 0.657 and 0.876, with positive coefficients in all 90 evaluated client--checkpoint cases. Depth calibration improves the setting-level mean in five of the six comparisons, while the raw score performs better for the Dirichlet-$0.1$ initialization setting. Overall, the results establish that gradient-based matrix importance provides useful information for ordering candidate configurations, with positional calibration offering a complementary adjustment.

同时在：

`paper_assets/04_manuscript/generated/fm_a_verified_table.tex`

仅将 caption 替换为：

`Agreement between predicted configuration utility and observed 20-step validation-loss reduction, measured by Spearman's $r_s$. Raw uses gradient-squared matrix scores; Calibrated additionally applies the positional factor. Entries are three-seed mean $\pm$ sample standard deviation of client-averaged coefficients.`

表格六行数值、顺序、标准差及宏定义全部保持原样。不要另画图，不添加新的实验指标。

中文表格 `generated/fm_a_verified_table_zh.tex` 同步采用含义一致的中文 caption。

### 五、同步和验收

1. `main_zh.tex` 严格按新英文逐段翻译，保留公式、引用、图片和原有排版结构；统一使用“矩阵重要性评分、原始评分、深度校准评分、配置效用”。
2. 保留 Fig.1、Fig.2、全部实验图表、收敛性定理、引理、DP 算法及附录，不添加实验或证明。
3. 不修改 Related Work、System Model 和其他实验段落，除上面明确指定的位置。
4. 不增加 limitations、implementation details、实验报告式讨论，不重复铺垫，不自行强化结论。
5. 检查正文对 Raw/Calibrated 和 $r_s$ 的解释清楚；避免将 Spearman 系数与校准参数 $\rho$ 混淆。
6. 检查 `generated` 表格是否有自动生成源；若有，同步修改源模板，避免重新生成后覆盖 caption。
7. 运行 `bash scripts/compile_infocom_paper.sh all`，核对中英文 PDF 编译成功、Fig.1 和 Table IV 完整、引用无误。
8. 最后仅报告修改文件、编译结果以及未解决问题；提供简短 diff，不提出额外重构方案。