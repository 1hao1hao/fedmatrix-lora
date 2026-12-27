# FedMATRIX-LoRA: locked P2-led manuscript rewrite

## 0. Apply this patch; do not write a new paper

Use this document and its companion files as an editorial patch. The English prose, figure captions, section locations, and statistical operations are fixed below. Do not paraphrase, enrich, compress, reorder the argument, choose favorable outcomes, or add new claims. Report completion in Chinese.

**Inspected source:** `paper_assets/04_manuscript/main.tex`, Git blob `e86de20b821c9316c7c5448445c95d65cf51fb92` in the repository `1hao1hao/fedmatrix-lora`. Its README explicitly identifies this file as the active English source. `paper_assets/04_manuscript/infocom_2027/` is historical material, NOT the edit target. The current main.tex has an expanded Introduction/Related Work/profiling section, but its motivating Figure 1 and P/A/B passages still contain old placeholders.

This package supersedes earlier P/source-advantage rewrite instructions. Preserve the current title and keywords. Do not rerun previous whole-paper prompts. Do not modify the Chinese reading version, training implementation, optimizer, calibration, normalization, resource model, aggregation, raw experiments, or baseline numbers. Do not commit, push, reset user changes, launch training, or introduce additional studies.

Allowed mechanical changes: applying these exact text blocks; generating the prescribed offline statistics and figure; copying figure files; resolving existing reference labels; and necessary compilation/layout corrections that do not change scientific meaning. No new references are needed: all citation keys used here exist in the inspected main.tex.

**Central argument, now fixed:** resource-limited adaptation requires selecting targets; whole-layer binding restricts that decision; P2 provides matched-budget evidence for independent matrix selection under both scoring sources; local profiles provide an available, client-conditioned assessment without requiring server proxy data; allocation turns that assessment into feasible execution; theory and experiments assess the resulting selective updates.

Do not state that local scores must outperform proxy scores, that increasing heterogeneity causes larger gains, that P2 proves final global Accuracy or memory savings, or that classical DP is a new algorithmic contribution. Do not claim statistical significance from the positive counts. Do not restore the old fixed-depth/Q-only/V-only motivating experiment.

## 1. Exact execution order

The package contains fixed LaTeX fragments in `payload/`, a ready-to-use vector overview figure and editable source in `figures/`, and two offline scripts in `tools/`. These companion files are part of the prompt, not optional examples.

At repository root, set `PATCH_DIR` to the extracted package directory and run:

```bash
python "$PATCH_DIR/tools/prepare_paper_evidence.py" --repo "$PWD"
python "$PATCH_DIR/tools/apply_locked_text.py" --repo "$PWD"
bash scripts/compile_infocom_paper.sh en
```

The first script reads P2/B CSVs and the local original P/A pools; it never trains. The second applies the supplied paragraphs and preserves the modeling/algorithm/theory blocks. It guards against replacing a different source version. A file hash mismatch is not permission to overwrite newer work: report the conflicting blocks, apply only independently verified anchors from Section 3, and retain all unrelated author changes. An already applied stamp means no prose should be reapplied.

If original P/A pools are unavailable, the first script produces explicit draft markers rather than publishing stale A values; finish independent edits and compile the marked draft. Report the exact missing files. Do not launch training or invent data. If evidence verification fails for a reason other than missing local pools, report the failure and do not silently bypass the check.

The prebuilt overview PDF can be copied directly. To rebuild it, use pdfLaTeX on the companion `figures/fig2_method_overview_p2.tex`. Its labels and geometry are fixed. Do not place new text on top of the old PDF.

## 2. Evidence and what it is allowed to support

| Evidence | Exact source | Use |
|---|---|---|
| P2 | `paper_assets/05_figures/experiment_p2_20261027/all_results.csv`, `paired_summary.csv`, `paired_seed_differences.csv` | 12/12 setting means positive; 35/36 within-seed client-averaged differences positive; 161/180 client comparisons positive. Short-term loss reduction, not Accuracy. |
| P2 figure | Same directory: `experiment_P2.pdf` | Copy in full; keep both sources, both checkpoints, and all three partitions. No favorable-panel cropping. |
| A | Original `paper_assets/02_experiments/matrix_score_20261025/full/cifar100_<partition>_seed<seed>/short_train/<checkpoint>_client<id>.csv` | Original 12-configuration pools with paired-RNG outcome repair, then Spearman recomputation. |
| B | `paper_assets/05_figures/experiment_20261025/P_A_B_review/B_round_curves.csv`, `B_three_seed_summary.csv` | All four variants, 80 rounds, three seeds, actual budget 7,200. Report final AND best Accuracy. |
| Historical main experiments | Existing tables and `figures/fig3_main_results.pdf`, `fig4_budget_curves.pdf`, `fig5_time_curves.pdf` | Preserve their data and one-seed protocol. Do not relabel as three-seed results or as measured hardware time. |

A's published old summary is not automatically the corrected summary. The offline script matches the original 12 configurations to P2 using partition, seed, checkpoint, client, and exact target-mask identity; it replaces matching outcomes with the paired-RNG records. Original first-configuration records require matches. Non-first reused records must agree. It retains original predicted scores and the 12-configuration pool; it does not add layer configurations or select high-correlation cells. Statistics average clients within a seed before taking the sample standard deviation over three seeds. No training is authorized.

The original P source comparison leaves the Introduction. Its full corrected Local-minus-Proxy and Local-minus-Local-Mean results are summarized in a supplemental table, generated from the same corrected pools. This preserves the relevant source control without using it as evidence of local-score superiority.

## 3. Exact edit map

Line ranges below are navigation aids for the inspected source; use the unique headings/anchors. The companion apply script implements these changes.

| Block | Beginning / end of edit | Operation |
|---|---|---|
| Abstract (near line 34) | Between `\begin{abstract}` and `\end{abstract}` | Replace body with block A below. |
| Introduction (near lines 42-108) | After `\section{Introduction}` and before `\section{Related Work}\label{Sec.relatedworks}` | Replace entire body with block B. This also removes the old P figure and the overlaid Fig. 2 environment located in the old Introduction. |
| Related Work (near lines 109-126) | After its section heading through the next `\section{System Model and Problem Formulation}\label{sec.model}` | Replace body with block C. Keep the existing bibliography records. |
| System Model (Section III) | All definitions, constraints, and equations | Preserve byte-for-byte. Fixed rank, matrix costs, memory and latency models remain unchanged. |
| IV-A Overview (near line 255) | After `\subsection{Framework Overview}` and before `\subsection{Client-Conditioned Matrix Profiling}\label{sec:fm-profiling}` | Replace with block D; insert the new Figure 2 here. |
| IV-B Profiling | After the above heading and before `\subsection{Resource-Feasible Matrix Allocation}\label{sec:fm-allocation}` | Replace body with block E. Keep mathematics and labels `eq:fim`, `eq:depth`, `eq:normalization` exactly as supplied. |
| IV-C/D and Algorithm 1 | Allocation, local training, matrix-wise aggregation, pseudocode | Preserve byte-for-byte. Do not restore DP optimality proofs or complexity-promotion paragraphs. |
| IV-E Convergence (near line 424) | Whole subsection through `\section{Experiments}\label{Sec.evaluation}` | Preserve byte-for-byte, including assumptions, theorem, selection-bias lemma, and reference to Appendix A. Do not introduce the deferred local-descent/score-error theorems. |
| V opening | Sentence starting `In this section, we evaluate the effectiveness` | Use the exact replacement in block F. |
| V-A/B main studies | Setup, original results, three plots, savings table | Keep existing numerical content and figures. |
| New V-C/D/E controls (near line 595) | From `\subsection{Scoring Reliability}\label{sec:fm-score-study}` through the end of the existing ablation, stopping before `\FloatBarrier` preceding Conclusion | Replace with block G: granularity protocol, verified scoring study, complete ablation. |
| Conclusion | After its heading through `\appendices` | Replace body with block H. |
| Existing Appendix A | Both proofs and final bias decomposition | Preserve byte-for-byte. The patch does not create a new optimizer theorem. |
| New Appendices B/C | Immediately before `\clearpage` preceding `\begin{thebibliography}{99}` | Append block I. Do not overwrite Appendix A or put the new tables into its proof. |

Labels remain semantic; automatic figure/table/equation numbering may change. Do not hard-code new numbers. The English-only update is marked in the manuscript README so that the untouched Chinese file is not represented as synchronized.

## 4. Image and table plan -- no design choices left open

| Item | Placement / exact action |
|---|---|
| Fig. 1: P2 | `figure* [!t]` in Introduction, width `.98\textwidth`; source copied unchanged to `figures/fig1_p2_granularity.pdf`. Use the caption in block B. It states independent vertical scales and the correct seed-level SD. |
| Fig. 2: workflow | Move to IV-A; replace the entire old `resizebox/picture/put` overlay with the supplied vector PDF `figures/fig2_method_overview_p2.pdf`, width `.98\textwidth`. Use the supplied schematic Q/K/V masks only; they are not experimental selections. |
| Existing Figs. 3-5 | Retain their current source PDFs, captions, and dimensions. No redrawing, changing curves, changing denominators, or promoting modeled time to wall-clock time. |
| A scoring study | Use the six-row verified Raw/Calibrated table in `generated/fm_a_verified_table.tex`. Do NOT embed the old `experiment_A.pdf`, because its outcomes may predate the paired-RNG repair. The table is sufficient; do not add a redundant scatter plot. |
| B ablation | Use the exact final/best table in block G, plus `figures/fig6_ablation_budget.pdf` generated from all 80 rounds of all 12 runs. Lines show means only; SD is in the endpoint table. No selective budget window, smoothing, or interpolated endpoints. |
| P2 full values | Appendix B, generated `fm_p2_complete_table.tex`; all 12 conditions retained. |
| Old P source control | Appendix C, generated `fm_p_corrected_table.tex`; all six partition/checkpoint settings and both comparators retained. No old P main figure. |

Use existing IEEE styling. Do not shrink body fonts or margins to recreate a 9+1-page target. Do not change to a journal-specific class before a venue is chosen. Resolve layout by legal float placement and ordinary line breaks, not by dropping conditions or altering data. The new overview is monochrome. No other figures need aesthetic redesign.

## 5. Fixed publication text

The following blocks exactly mirror the files in `payload/`. They are complete replacement prose, not writing suggestions. Citation keys are from the current main.tex; do not invent or remap a key to a different paper.

### A. Abstract

```latex
Federated fine-tuning must allocate limited training resources across clients with heterogeneous data and device capabilities. For low-rank adaptation (LoRA), this requires deciding not only adapter capacity but also which target projections receive updates. Grouping projections into indivisible Transformer blocks restricts this placement decision. A controlled study at a matched parameter budget finds larger short-term validation-loss reductions with independent matrix selection than with whole-layer allocation in all 12 setting-level comparisons, using either local or server-proxy importance scores. Motivated by this observation, we present FedMATRIX-LoRA, a client-aware matrix-level adaptation framework. Clients estimate update priorities from local gradient profiles and construct resource-feasible matrix configurations; the server coordinates participation and configuration choice under a shared budget and latency objective. Matrix-wise aggregation combines the resulting heterogeneous updates. A conditional stationarity analysis characterizes the roles of update bias and matrix coverage. Experiments spanning image classification, language understanding, and dialogue summarization evaluate the complete framework, while controlled studies examine selection granularity, scoring reliability, and the contributions of individual components. The results support importance-guided matrix selection as a useful adaptation dimension under constrained training budgets.
```

### B. Introduction

```latex
Foundation models provide reusable representations, but adapting them to downstream applications often requires data held by different institutions or devices. Federated learning enables these data holders to optimize a shared model without pooling their raw examples~\cite{mcmahan2017communication,kairouz2021advances}. Full-parameter updates remain costly for clients with limited memory, computation, and communication capacity. Low-rank adaptation (LoRA) reduces this burden by representing updates through compact trainable factors while keeping the pretrained backbone fixed~\cite{hu2022lora}. Federated LoRA therefore makes collaborative adaptation more accessible, but still requires deciding which adapter parameters each client should update with its available resources.

Adapter size alone does not determine training feasibility. Memory is also required for the frozen backbone, optimizer states, and intermediate activations retained for backpropagation. Reducing rank shrinks adapter-related state without necessarily shortening the backward path to a trainable location. Fed-HeLLo identifies this distinction and reports limited total-memory savings from rank reduction when activations dominate~\cite{zhang2025fedhello}. Selecting trainable locations thus complements rank adaptation: it changes where updates occur and, under partial-adapter execution, which activation dependencies must be retained. We study this placement decision at a fixed rank, separating target selection from capacity allocation within each selected adapter.

A Transformer block contains distinct target projections, including Query, Key, Value, and feed-forward transformations. Each projection can receive its own LoRA update. Existing placement studies and importance-aware rank allocation show that adaptation value need not be uniform across matrices or layers~\cite{hu2022lora,fm_adalora2023}. Layer-level allocation nevertheless binds candidate projections within a block into one decision. Under a limited budget, selecting a useful projection can therefore require allocating capacity to other projections in the same block, while excluding useful targets elsewhere. This motivates a more specific question than whether different locations matter: with the importance criterion and parameter budget held fixed, does relaxing whole-layer binding improve the configurations selected for adaptation?

To examine this question, we compare independent matrix selection with whole-layer allocation on CIFAR100 using ViT-base. Matrix-level allocation selects 12 Q/K/V target matrices across the 12 Transformer blocks; layer-level allocation selects all three projections in four blocks. Both use rank eight and the same trainable parameter count. Within each scoring source, they maximize the same profiled utility subject to the same analytical resource limits. We evaluate local and server-proxy scores separately, using IID data and Dirichlet partitions with concentration parameters $1.0$ and $0.1$. Paired configurations start from the same adapter at initialization or after a shared warm-up and undergo 20 local training steps. Holding unselected adapters fixed in the forward model isolates the effect of the trainable subset. Section~\ref{sec:fm-granularity-study} details the protocol.

Figure~\ref{fig:fm-motivation} reports the matrix-level minus layer-level difference in held-out validation-loss reduction. The mean difference is positive in all 12 partition--checkpoint--source settings; 35 of the 36 within-seed paired means, each averaged over five clients, are positive. These improvements occur with both local and server-proxy importance scores. The observation supports independent target selection as a useful adaptation dimension beyond whole-layer allocation, rather than attributing its benefit to a particular scoring source. The measured outcome is short-term loss reduction at a fixed parameter budget.

\begin{figure*}[!t]
  \centering
  \includegraphics[width=.98\textwidth]{figures/fig1_p2_granularity.pdf}
  \caption{Paired short-term improvement from matrix-level selection over whole-layer allocation on CIFAR100/ViT-base. The vertical axis is the matrix-level minus layer-level difference in held-out validation-loss reduction after 20 steps; positive values favor matrix-level selection. Both configurations contain 12 rank-8 targets and use the same scoring source within each comparison. Initialization and independently warmed-up checkpoints are evaluated under Local and Proxy scoring. Means first average five clients within each seed; error bars show the sample standard deviation across three seeds. Panels use different vertical scales.}
  \label{fig:fm-motivation}
\end{figure*}

Exploiting this flexibility requires an assessment of candidate updates before the training budget is committed. Gradient- and Fisher-based criteria offer established ways to prioritize trainable parameters and LoRA layers~\cite{fm_fish2021,zhang2025fedhello}. Such priorities depend on both the current model and the data used to evaluate its loss. In a federated system, each client already holds data defining its local objective. Evaluating that objective provides a client-conditioned assessment without requiring an additional server-held profiling dataset. Fed-pilot also incorporates local and aggregated importance information into LoRA allocation~\cite{fm_fedpilot2025}; our focus is to expose individual projection choices within blocks and coordinate these choices under coupled resource constraints. Local profiling is the assessment mechanism, while the motivating comparison isolates the value of selection granularity.

A high-scoring subset, however, is useful only if it can be trained. Memory feasibility depends on the locations of selected targets as well as their number, and client computation and bandwidth determine whether the configuration meets a round deadline. Independently feasible choices can also exceed the shared round budget when executed together. The design therefore has two connected requirements: estimate update priorities at the target-matrix level, and translate those priorities into feasible client configurations that can be coordinated in a training round. A ranking alone does not resolve this second requirement.

We address these requirements with FedMATRIX-LoRA, a client-aware matrix-level adaptation framework. During profiling refreshes, each client evaluates the LoRA factors of candidate projections on a local mini-batch at the current global adapter. The resulting scores guide configurations at different matrix-equivalent costs, subject to local memory and latency constraints. The server selects client configurations under the shared budget and synchronization-latency objective. Clients train the assigned factors, and matrix-wise aggregation updates the shared global adapter. Local evidence informs the preferred targets; resource-aware allocation determines which proposed updates can be executed together.

Our contributions are threefold:
\begin{itemize}
\item We formulate importance-guided target-matrix selection for resource-constrained federated fine-tuning, allowing projections within a Transformer block to be selected independently. A matched-budget controlled study motivates this granularity using actual short-term adaptation gains under both local and server-proxy scoring.
\item We develop FedMATRIX-LoRA to connect local matrix profiling with resource-feasible configuration generation, shared-budget coordination, and matrix-wise aggregation. Clients can update distinct target subsets while contributing to a common global adapter.
\item We provide a conditional stationarity analysis of selective aggregation and evaluate the framework across image classification, language understanding, and dialogue summarization. Controlled scoring and ablation studies examine the mechanisms separately from the complete system's performance.
\end{itemize}

Section~\ref{Sec.relatedworks} positions the work relative to prior studies. Section~\ref{sec.model} defines the system model and allocation problem. Section~\ref{Sec.alg} presents the framework and its analysis, and Section~\ref{Sec.evaluation} reports the evaluation. Section~\ref{Sec.conclusion} concludes the paper.
```

### C. Related Work

```latex
\noindent\textbf{Parameter-efficient and importance-guided adaptation.}
Parameter-efficient fine-tuning reduces the parameters updated when adapting a pretrained model. LoRA expresses updates through low-rank factors attached to selected weight matrices, while QLoRA combines a quantized frozen backbone with trainable adapters~\cite{hu2022lora,dettmers2023qlora}. These mechanisms address different components of the adaptation footprint. Selecting the target subset introduces a further decision about where the trainable capacity is placed, rather than only its size or storage precision.

Importance-aware adaptation has already established that a limited parameter budget need not be distributed uniformly. AdaLoRA assigns nonuniform rank budgets across weight matrices through importance-guided pruning of an SVD-style update parameterization~\cite{fm_adalora2023}. FISH selects a sparse trainable-parameter mask using Fisher-based scores~\cite{fm_fish2021}. FedMATRIX-LoRA builds on importance-guided selection at a different allocation level: it chooses fixed-rank target subsets for individual federated clients. Whereas importance-aware rank allocation controls capacity within weight updates, the proposed formulation coordinates independently selectable target projections under heterogeneous client and round-level constraints.

\noindent\textbf{Heterogeneous federated LoRA allocation.}
HetLoRA supports different client ranks through local rank self-pruning and sparsity-weighted aggregation, while FAH-QLoRA jointly considers quantization and LoRA rank~\cite{cho2024hetlora,gao2025fah}. These approaches adapt capacity or numerical precision to client resources. Fed-HeLLo identifies an additional memory concern: reducing rank primarily affects optimizer-related state in the activation-dominated settings it studies, motivating partial-layer training~\cite{zhang2025fedhello}. LEGEND jointly configures tuning depth and rank distribution, explicitly linking trainable locations to resource use~\cite{liu2025legend}. Target selection and rank allocation are consequently complementary dimensions, rather than mutually exclusive alternatives.

Fed-HeLLo accounts for unequal layer importance through server-proxy scores and geometric allocation strategies~\cite{zhang2025fedhello}. Its score-guided strategy converts a shared assessment into allocation probabilities, so clients can receive different layer masks. FedMATRIX-LoRA instead permits separate choices among projections within a block and evaluates the scoring criterion on client data. The controlled comparison in Fig.~\ref{fig:fm-motivation} distinguishes the granularity question from the scoring-source question by applying both matrix-level and layer-level selection to each source. It compares allocation constraints within a common pipeline, not a full reproduction of Fed-HeLLo.

Fed-pilot is a closely related importance-guided allocation method. Its block-indexed formulation combines local and aggregated gradient-based information-gain scores with memory-constrained allocation and compensated aggregation~\cite{fm_fedpilot2025}. FedMATRIX-LoRA exposes individual target-projection indicators within blocks and coordinates their configurations across clients under memory limits, latency constraints, and a shared round budget. The relevant distinction is the allocation decision and its coupled constraints, not local scoring or knapsack optimization alone.

\noindent\textbf{Aggregation and resource coordination.}
FedEx-LoRA addresses the mismatch associated with aggregating low-rank factors, and LoRA-FAIR refines aggregation and initialization~\cite{singhal2025fedex,bian2025lorafair}. These studies concern how local updates are combined. Oort, FedBalancer, and PyramidFL address participant selection or training-work coordination under heterogeneous conditions~\cite{lai2021oort,shin2022fedbalancer,li2022pyramidfl}. FedMATRIX-LoRA includes the trainable target subset in the configuration assigned to a participating client. Configuration generation connects local update priorities to resource feasibility, while server coordination determines which configurations can execute together. The matrix-wise convergence analysis characterizes the selective update pattern produced by this process.
```

### D. Framework Overview and Figure 2

```latex
FedMATRIX-LoRA implements importance-guided matrix selection through client-conditioned assessment and resource-feasible allocation. Figure~\ref{fig:overview} separates these roles. Clients profile the current adapter on local data and form configurations of independently selectable targets. The server coordinates the configurations under the round budget and latency objective. Clients then update the assigned factors, and their contributions are aggregated matrix-wise into the next shared adapter. The following subsections specify the scoring rule, allocation procedure, training protocol, and conditional analysis.

\begin{figure*}[!t]
  \centering
  \includegraphics[width=.98\textwidth]{figures/fig2_method_overview_p2.pdf}
  \caption{FedMATRIX-LoRA workflow. Local gradient profiles inform independent target-projection choices. Client-side configuration generation applies memory and latency constraints, and server coordination selects configurations under the shared round budget. Clients update the assigned LoRA factors; matrix-wise aggregation produces the next global adapter. The Q/K/V subsets are schematic, not experimental selections.}
  \label{fig:overview}
\end{figure*}
```

### E. Client-Conditioned Matrix Profiling

```latex
\noindent\textbf{Client-conditioned assessment.}
The motivating study isolates the value of allowing individual projections to be selected. To use that flexibility during federated training, the allocation procedure needs a priority score for each candidate target. At a common global adapter, a client's loss gradient reflects parameter sensitivity under its own examples. Local assessment therefore supplies priorities associated with that client's objective without requiring a server-held profiling dataset. The configuration generator combines these priorities with resource constraints rather than treating an isolated ranking as the final training decision.

\noindent\textbf{A single-pass gradient score.}
Gradient- and Fisher-based criteria have been used to select trainable parameters and LoRA layers~\cite{fm_fish2021,zhang2025fedhello}. We use a gradient-squared criterion that evaluates all candidate targets in one backward pass, rather than trial-training individual configurations. During a refresh at round $k$, client $i$ attaches LoRA modules to the candidate projections, loads the current global adapter $\theta^k$, and evaluates the average loss on a local mini-batch $\mathcal B_i^k$. Let $\theta_j^k$ denote the LoRA factors associated with target matrix $j$. Its raw score is
\begin{equation}
 g_{i,j}^k=\sum_{p\in\theta_j^k}
 \left(\nabla_p\mathcal L_i(\theta^k;\mathcal B_i^k)\right)^2.
 \label{eq:fim}
\end{equation}
The score aggregates the magnitude of the batch-loss gradient over the adapter's trainable coordinates. Squaring makes coordinate contributions nonnegative; summation yields a block-level sensitivity measure rather than a mean per parameter. For a fixed parameterization, the gradient norm measures the largest first-order sensitivity to a unit-norm perturbation of that block. This motivates using its square as an update-priority signal. The calculation uses the gradient of a batch-averaged loss, so the score is a Fisher-inspired proxy rather than exact Fisher information. Its empirical relation to short-term training gains is evaluated in Section~\ref{sec:fm-score-study}.

Both the local examples and the current adapter enter the score. Clients can therefore assign different priorities to a common target, and refreshes allow those priorities to evolve with the global model. Each profiling pass evaluates the candidate set, including targets not updated by that client in the preceding round. The next allocation is consequently informed by more than the client's previously active subset. The single-pass design supplies this information without a separate optimization run for every candidate configuration.

\noindent\textbf{Shared positional calibration.}
The raw scores are supplemented by a structural preference over candidate positions. Prior partial-LoRA work reports favorable performance--resource trade-offs for deeper adaptation in its studied settings~\cite{liu2025legend}. We implement a multiplicative factor:
\begin{equation}
 \widetilde g_{i,j}^k=g_{i,j}^k(1+d_j)^{\rho},
 \label{eq:depth}
\end{equation}
where $d_j=(j-1)/(L-1)$ is the normalized position in the ordered candidate set. The evaluated schedule is $\rho=1+1.5\mathbb I_{\mathrm{pair}}+\eta$, where $\mathbb I_{\mathrm{pair}}$ indicates a sentence-pair task and $\eta=0,1,2$ corresponds to IID, ordinary non-IID, and severe non-IID settings. The schedule is fixed by the configuration, while the client-dependent component remains $g_{i,j}^k$.

The common multiplier can change a client's ranking but does not replace its data-dependent evidence or enforce a common mask. It is an auxiliary preference, distinct from the decision to permit individual target selection. The controlled granularity study holds it fixed within every matrix--layer pair. Section~\ref{sec:fm-ablations} separately evaluates the end-to-end effect of removing it.

\noindent\textbf{Configuration utility and refresh.}
Server coordination compares configurations proposed by different clients. The calibrated scores therefore use a common normalization scale:
\begin{equation}
 G_{\max}^k=\max_{\substack{h\in S_k\\1\le j\le L}}\widetilde g_{h,j}^k,
 \qquad v_{i,j}^k=
 \frac{\widetilde g_{i,j}^k}{\max\{G_{\max}^k,\delta\}}\in[0,1],
 \label{eq:normalization}
\end{equation}
where $\delta>0$ prevents division by zero. A common divisor retains relative calibrated magnitudes across clients and matrices and sets the utility scale in the server's utility--latency objective. The assignment utility is
$V_i^k(\mathbf m_i^k)=\sum_{j=1}^{L}m_{i,j}^kv_{i,j}^k$.
This additive score supplies a tractable selection objective; it does not require the full training loss to decompose into independent matrix losses. Local evidence, the positional preference, and the common scale have separate roles in constructing that objective.

Profiles are cached between designated refresh rounds and recomputed when missing or due for refresh. Reuse avoids an additional backward pass at every allocation decision; refreshing reconnects the scores to the current adapter. Raw examples and profiling gradients remain local, while coordination uses matrix scores and configuration summaries. Section~\ref{sec:fm-score-study} evaluates the ranking information supplied by the score, and Section~\ref{sec:fm-ablations} distinguishes scoring-source, granularity, and calibration effects within the complete training pipeline.
```

### F. Evaluation opening

Replace only the old opening sentence of Section V with:

```latex
We evaluate the complete framework on the main benchmark settings and use controlled studies to distinguish selection granularity, scoring reliability, and component effects. Resource-efficiency comparisons use the stated analytical client profiles.
```

Keep V-A and V-B otherwise unchanged, including the original data, labels, units, and explicit analytical-cost accounting. Their main-results paragraphs compare complete methods and must not be reframed as causal evidence for local scoring alone.

### G. New controlled-experiment subsections

```latex
\subsection{Controlled Study of Selection Granularity}
\label{sec:fm-granularity-study}
The study in Fig.~\ref{fig:fm-motivation} isolates the trainable-subset decision from the choice of scoring data. We use CIFAR100/ViT-base with 36 Q/K/V candidates, five clients, IID and Dirichlet-$1.0/0.1$ partitions, and seeds 2024--2026. An independent server-proxy pool and a warm-up split are reserved from the training partition before client data are formed. Each client holds out 100 examples for validation. Local profiling uses 16 client-training examples; Proxy averages five disjoint 16-example proxy batches. The two checkpoints are adapter initialization and the result of 100 warm-up steps on the disjoint reserve, not two federated communication rounds.

For each client, checkpoint, and source, the matrix selector maximizes the profiled score over feasible 12-target subsets. The layer selector evaluates all four-block combinations, with Q/K/V tied within each selected block. Both use the same source scores, depth factor, resource limits, and rank eight; the LoRA and jointly trained classifier parameter counts match. All 360 method records are feasible under the adopted resource model. Unselected adapters remain in the forward model but are frozen, and each configuration starts from the same validation loss. The 20-step AdamW runs use learning rate $10^{-3}$, identical data order within each pair, and controlled random states. This protocol measures adaptation from matched starting functions rather than the memory benefit of removing adapters.

The matrix--layer differences are averaged over five clients within each seed, then summarized over three seeds. All 12 setting-level means are positive; 35 of 36 within-seed paired means and 161 of 180 client-level pairs favor matrix-level selection. The full numerical summary appears in Appendix~\ref{app:fm-p2-details}. Because improvements are observed under both scoring sources, the study supports relaxing whole-layer binding without requiring local scores to dominate proxy scores. Depth calibration follows the same partition-specific schedule as the method and is held fixed within each pair.

\subsection{Scoring Reliability}\label{sec:fm-score-study}
We next examine whether the additive utility supplies useful ranking information for configurations beyond the selected matrix--layer pair. At each client and checkpoint of the CIFAR100 study, we evaluate the original pool of 12 distinct feasible configurations, including score-guided and random subsets. Every configuration uses 12 rank-8 targets, the same training length, and a matched starting adapter. The outcome is its pre-training minus post-training loss on the held-out local examples. The layer configurations added for the granularity comparison are not appended to this pool.

Spearman correlation is computed separately within each client--checkpoint pool for raw and depth-calibrated scores. We average the five client coefficients within each seed before reporting the three-seed mean and sample standard deviation. The statistics use the paired-random-state outcomes; configuration identities and score values remain unchanged.

\input{generated/fm_a_verified_table.tex}

The six setting-level mean correlations for the calibrated score range from \FMAdepthMin{} to \FMAdepthMax{}; \FMApositive{} of \FMAtotal{} client--checkpoint coefficients are positive. \FMAassociationSentence{} Table~\ref{tab:fm-score-reliability} reports raw and calibrated scores against the same outcomes, separating the informativeness of the gradient signal from the effect of the positional factor. This experiment concerns short-horizon configuration ranking; the following ablation evaluates the designs within full federated training.

\subsection{Ablation of Matrix-Level Adaptation}\label{sec:fm-ablations}
We isolate three components using SST-2/RoBERTa-base with a Dirichlet-$1.0$ partition. Full is compared with Server-Proxy, which replaces local scores by a shared score computed on a reserved training-only proxy set; Layer-Level, which retains local scoring but ties Q/K/V choices within each block; and No-Depth, which removes only the positional multiplier. All variants use the same private-data and proxy splits within each seed, rank eight, local optimizer settings, candidate-client protocol, resource limits, and 80-round horizon. Their actual selected clients and target subsets remain outcomes of allocation. The three seeds are 2024--2026, and each run consumes a cumulative matrix-equivalent budget of 7,200. This controlled study has its own proxy reservation and is reported separately from the historical main comparison.

\begin{table}[t]
\centering
\caption{SST-2 component ablation at a cumulative matrix-equivalent budget of 7,200. Validation Accuracy is reported in percent as mean $\pm$ sample standard deviation over three seeds. Best denotes the peak within each run. Bold marks the largest mean in each metric column.}
\label{tab:fm-ablations}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcc@{}}
\toprule
Variant & Final Accuracy & Best Accuracy \\
\midrule
Full & $\mathbf{90.60}\pm0.72$ & $90.87\pm0.50$ \\
Server-Proxy & $90.47\pm0.81$ & $90.80\pm0.87$ \\
Layer-Level & $90.07\pm1.33$ & $90.73\pm0.42$ \\
No-Depth & $90.47\pm0.61$ & $\mathbf{90.93}\pm0.42$ \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/fig6_ablation_budget.pdf}
\caption{Three-seed mean validation Accuracy for all four ablation variants over their complete cumulative-budget trajectories. The endpoint variation and per-run peak metrics are reported in Table~\ref{tab:fm-ablations}. The horizontal axis is matrix-equivalent training cost, not measured runtime.}
\label{fig:fm-ablation-budget}
\end{figure}

Table~\ref{tab:fm-ablations} reports both final and best Accuracy, and Fig.~\ref{fig:fm-ablation-budget} gives the full budget trajectories. Full attains the highest final mean, exceeding Server-Proxy, Layer-Level, and No-Depth by $0.13$, $0.53$, and $0.13$ percentage points, respectively. The largest final-mean change in this setting occurs when whole-layer binding is imposed, complementing the short-horizon granularity study. The differences are modest relative to run-to-run variation. Local and proxy-based assessment produce close observed means, while No-Depth achieves the slightly higher best mean of $90.93\%$. The ablation thus distinguishes the target-granularity contribution from the smaller endpoint effects of scoring source and calibration, rather than attributing the complete framework's main-benchmark gains to any single component.
```

### H. Conclusion

```latex
FedMATRIX-LoRA treats individual LoRA target projections as selectable adaptation units under heterogeneous client resources. Its motivating controlled study shows larger short-term gains from matrix-level selection than from whole-layer binding across the tested setting means, using either local or server-proxy scores. The framework evaluates priorities on local data, constructs feasible configurations, and coordinates their execution under a shared budget before matrix-wise aggregation. A conditional analysis relates the resulting selective updates to effective-update bias and matrix coverage. The main benchmarks and controlled ablations assess complementary aspects of this design: the complete framework's performance and resource trade-offs, and the effects of the scoring and allocation mechanisms. Together, these results motivate importance-guided target selection as a practical dimension of resource-constrained federated adaptation.
```

### I. Appendices after the existing convergence proofs

```latex
\section{Complete Controlled-Study Results}
\label{app:fm-p2-details}
Table~\ref{tab:fm-p2-complete} lists every partition--checkpoint--source condition from the matched-budget granularity study. Each entry first averages the paired differences across five clients within a seed and then reports their three-seed mean and sample standard deviation. Initialization and the 100-step warm-up checkpoint are distinguished explicitly. These are loss differences, not Accuracy percentage points.
\input{generated/fm_p2_complete_table.tex}

\section{Scoring-Source Control}
\label{app:fm-source-control}
The original scoring-source comparison is summarized separately from the granularity motivation. Local evaluates each client's data; Local-Mean averages the five raw client-score vectors; Proxy averages five disjoint server-proxy batches. Local uses 16 examples per client, and Proxy uses 80 in total. The same calibration, fixed matrix count, training length, and held-out evaluation protocol are used. Table~\ref{tab:fm-source-control} reports paired Local-minus-comparator loss-reduction differences after the same random-state correction used for the scoring study. Positive and negative differences are retained. The main motivation is based on matrix--layer comparisons within each source; this table characterizes the complementary comparison between sources.
\input{generated/fm_p_corrected_table.tex}
```

## 6. Final checks and delivery

1. Confirm the active source is `paper_assets/04_manuscript/main.tex`. Retain its pre-patch diff and the generated backup; do not touch historical manuscripts or submit anything.
2. Confirm no old P pending figure or Local-superiority motivating paragraph remains. Neither the old concentrated placement study nor the old P figure is restored. P2 appears once as the front-end motivation.
3. Confirm Fig. 2 has no overlaid remnants of `FIM`/`MCKP`; it is the supplied clean vector artwork, not a white rectangle hiding the old labels.
4. Confirm Section III, IV-C/D, Algorithm 1, IV-E, and the existing Appendix A are unchanged; the supplied script verifies these blocks. Mathematical content of the profiling equations is retained.
5. Verify the generated A provenance, corrected configuration count, aggregation hierarchy, and missing-file status. Do not copy the former `0.653--0.878` or `90/90` numbers without recomputation. Do not overwrite old CSVs.
6. Verify the ablation table against the complete raw run curves and published summary. Full has the largest final mean; No-Depth has the largest best mean. Both remain visible. Accuracy values are multiplied by 100 only when labeled percent.
7. Compile using `bash scripts/compile_infocom_paper.sh en`. Fix missing references, duplicated labels, introduced overfull boxes, and collisions. Inspect rendered pages containing P2, the overview, A/B tables, and the Appendix A/B transition. Do not announce a full visual pass unless actually performed.
8. Save the updated PDF, exact LaTeX diff, and a short evidence map listing the source blob, figure paths, original/derived CSV paths, and any unresolved markers. A draft containing `AUTHOR INPUT` is not submission-ready.
9. Return only the changed sections, corrected-data status, compilation status, and file paths in Chinese. Do not propose more experiments or reopen the agreed narrative.

No research claim is strengthened beyond the actual evidence. The manuscript can state what the framework does and what the controlled studies observed without turning a local scoring implementation choice into an unsupported universal advantage.
