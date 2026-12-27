严格执行以下论文局部修改，不自由发挥。

**编辑文件：**
- `paper_assets/04_manuscript/main.tex`
- `paper_assets/04_manuscript/main_zh.tex`
- `paper_assets/04_manuscript/generated/` 下对应表格文件
- 仅在必要时修改这些表格的生成脚本

**范围限制：** 只修改 V-D Scoring Reliability、Appendix B、Appendix C 及其表格。**不修改 I–IV、V-A/B/C/E、Conclusion、Table V、其他实验、公式或图片。** 不重新训练，不重算数值。

## 1. Table IV：让评分可靠性的含义更直观

文件：`generated/fm_a_verified_table.tex`

将表格列标题：

`Partition & State & Raw & Calibrated`

替换为：

`Partition & State & Raw ($r_s$) & Calibrated ($r_s$)`

将 caption 替换为：

`Spearman rank correlation ($r_s$) between score-predicted configuration rankings and observed 20-step validation-loss-reduction rankings. Raw uses gradient-squared scores; Calibrated adds positional weighting. Entries are three-seed mean $\pm$ sample standard deviation after client averaging.`

**六行实验数据、标准差和宏定义完全不变。**

V-D 小节标题和 label 保留，删除该小节原有三段正文，用以下固定文本替换（保留原表格 `\input`，放在第二、第三段之间）：

**第一段：**

We evaluate whether matrix importance scores can predict which training configurations will yield larger adaptation gains. For each client and checkpoint, we construct 12 configurations with the same parameter budget. Before training, each configuration is ranked using either the sum of its raw gradient-squared matrix scores or the sum of its depth-calibrated scores. We then train each configuration for 20 steps from a matched model state and rank the configurations by their actual reduction in held-out validation loss.

**第二段：**

We measure the agreement between predicted and observed rankings using Spearman's rank correlation coefficient $r_s$. A value of $1$ indicates identical rankings, whereas a value near $0$ indicates little rank association. We compute $r_s$ separately for each client's 12 configurations, average the coefficients across clients within each seed, and report the mean and sample standard deviation across three seeds.

**第三段（表格之后）：**

Table~\ref{tab:fm-score-reliability} shows that both scoring variants are positively correlated with actual adaptation gains across all six settings. Depth-calibrated scores achieve mean correlations of $0.657$--$0.876$ and improve upon raw scores in five of the six settings. Raw scores perform better in the Dirichlet-$0.1$ initialization setting. These results support using gradient-based matrix importance to guide configuration selection, while positional calibration provides an additional, setting-dependent adjustment.

中文稿 V-D 和 `generated/fm_a_verified_table_zh.tex` 按以上英文忠实翻译；中文表头改为“原始评分 ($r_s$)”和“校准评分 ($r_s$)”。数值不变。

## 2. Table VI：只保留 Local

文件：
- `generated/fm_p2_complete_table.tex`
- `generated/fm_p2_complete_table_zh.tex`

把原来的四列表（Partition / Checkpoint / Local / Proxy）改为**三列单栏表**（Partition / Checkpoint / Local gain）。

使用 `\begin{table}[t]`，不要 `table*`。保留原标签 `tab:fm-p2-complete`。

英文 caption 固定为：

`Matrix-level minus layer-level validation-loss reduction using client-local scores. Positive values favor matrix-level selection. Entries are mean $\pm$ sample standard deviation across three seed-level client averages.`

表格只保留以下六行，不改变精度：

| Partition | Checkpoint | Local gain |
|---|---|---|
| IID | Initial | +0.00219 ± 0.00140 |
| IID | Warm-up | +0.00669 ± 0.00319 |
| Dir. 1.0 | Initial | +0.01328 ± 0.00211 |
| Dir. 1.0 | Warm-up | +0.01411 ± 0.00179 |
| Dir. 0.1 | Initial | +0.13752 ± 0.01708 |
| Dir. 0.1 | Warm-up | +0.03412 ± 0.00757 |

数值使用现有 LaTeX 数学格式，不重新计算。

在 `main.tex` 的 Appendix B：

保留 `\label{app:fm-p2-details}` 和表格 input。

将该节标题改为：

`\section{Complete Local-Score Granularity Results}`

正文仅替换为：

Table~\ref{tab:fm-p2-complete} provides the complete numerical results underlying Fig.~\ref{fig:fm-motivation}. Each entry reports the additional held-out validation-loss reduction from matrix-level selection over whole-layer allocation using identical client-local scores. The differences are averaged across five clients within each seed and summarized as mean $\pm$ sample standard deviation over three seeds. All six setting-level mean differences are positive.

中文 Appendix B 与中文表格严格同步。

**删除 Table VI 的 Proxy 列不等于删除原始实验数据。** 保留仓库中的 P2 CSV 和实验报告。

## 3. 删除 Appendix C / Table VII

分别在 `main.tex` 和 `main_zh.tex` 中：

删除从以下节标题开始：

`\section{Scoring-Source Control}`

中文为：

`\section{评分来源对照}`

一直到该节 `\input{generated/fm_p_corrected_table.tex}` / `_zh.tex` 结束的全部内容。

保留紧随其后的 `\FloatBarrier`、参考文献及其他附录。

不删除以下生成文件或任何原始实验数据：
- `generated/fm_p_corrected_table.tex`
- `generated/fm_p_corrected_table_zh.tex`
- 相关 CSV、README、实验脚本

它们只是不再被论文引用。

全文搜索并删除或修复因此失效的 `app:fm-source-control`、`tab:fm-source-control` 引用；其他文字不改。

## 4. 防止重新生成时覆盖修改

核对仓库中的：

`plan/FedMATRIX_P2_Rewrite_Package/FedMATRIX_P2_Rewrite_Package/tools/prepare_paper_evidence.py`

仅同步两处输出模板：

- Table IV 表头和 caption 与本提示词一致。
- P2 完整结果表仅输出 Local 列，使用单栏 `table` 和三列布局；继续验证原始实验数据，不删除 Proxy 原始记录或相关校验。

如果中文表格有独立生成模板，也仅同步上述表格格式和文字。不要借此重新生成或重写其他论文内容。

## 5. 验收

1. 保证 Table IV 明确标注 $r_s$，且相关解释与数值一致。
2. Table VI 仅有六行 Local 数据，单栏无溢出。
3. 编译后的论文不再包含 Appendix C / Table VII。
4. **Table V 消融实验及其解释逐字不变。**
5. Fig.1–5、Introduction、Related Work、方法、定理和证明全部保持原样。
6. 编译 `bash scripts/compile_infocom_paper.sh all`，检查中英文 PDF。

最终只报告：修改文件、编译状态、Table IV/VI 和附录删除的检查结果。不要提出新的修改建议。