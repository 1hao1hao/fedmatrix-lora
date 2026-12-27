# FedMATRIX-LoRA: locked expansion of Introduction, Related Work, and Matrix Profiling

## 0. Execute this patch, not another round of open-ended writing

**Basis:** the author's latest `main(2).pdf` (11 pages), titled *FedMATRIX-LoRA: Client-Aware Matrix-Level Adaptation for Resource-Constrained Federated Fine-Tuning*. Its scoring, calibration, and normalization are equations (15), (16), and (17). Its conditional stationarity analysis and Appendix A already exist. Experiment P/A/B results have NOT been supplied for this edit.

**Task:** apply the three supplied English replacements to the canonical LaTeX manuscript. The prose below is author-directed replacement text, not an outline or an example. Do not paraphrase, shorten, embellish, or add transitions. This file supersedes the earlier `FedMATRIX_Codex_Controlled_Rewrite.md` ONLY for I, II, and IV-B. Do not reapply the earlier whole-paper patch.

### Allowed and protected scope

- Edit only the prose of I. Introduction, II. Related Work, and IV-B. Client-Conditioned Matrix Profiling; the existing experiment-P placeholder caption may receive the exact replacement below.
- Preserve the current title, abstract, keywords, all of Section III, IV-A/C/D/E, Section V, conclusion, Algorithm 1, all existing data/plots, and all appendices. In particular, retain the current convergence theorem, selection-bias lemma, and their Appendix A proofs. Do not add the deferred local-descent or score-error propositions, new AdamW theory, or old DP optimality proofs.
- Locate one canonical root `.tex` through the existing build configuration; work only in its source tree. The previous path `paper_assets/04_manuscript/infocom_2027/infocom_main.tex` is a candidate, not an instruction to overwrite every similarly named draft. Save the current diff before editing; do not reset, commit, push, or modify training code.
- If an anchor has changed substantively since `main(2).pdf`, report that block and continue independent edits. If this patch has already been applied, skip the matching block rather than duplicate it.
- Preserve figure/table/algorithm environments and existing section labels even when they occur inside a prose-replacement range. Move the existing experiment-P Figure 1 environment to the marked insertion point; retain it once only. Do not delete or recreate the framework Figure 2, whose source may currently lie inside the Introduction. Leave its content unchanged.
- No experiment execution, new experiments, result discovery, inferred numerical results, or fabricated success claims in this task. Keep the visible experiment placeholders. Do not turn a proposed protocol into an asserted experimental finding.
- Do not target a page count or change fonts, margins, line spacing, figure scale, or citation spacing to increase length. The added content has a specific explanatory role; no padding is permitted.

### Mechanical substitutions only

Permitted substitutions are: existing citation keys; existing equation/section/figure labels; existing math macros; escaping and line breaks needed for valid LaTeX. All changes in scientific meaning are prohibited.

Resolve the aliases in Section 1 before compiling. Reuse existing labels. Where no label exists, add the specified label at the relevant existing heading/equation; this is the only allowed modification of protected section headings. Do not hard-code reference numbers into new text.

Retain or add this draft-only macro once:
```latex
\providecommand{\FMtodo}[1]{\textbf{[AUTHOR INPUT: #1]}}
```

The PDF is a working draft while any `AUTHOR INPUT` marker remains. Keep editorial instructions and the source ledger out of the paper.

## 1. Citation and label mapping

The bracketed numbers below identify records in `main(2).pdf`; they are NOT numbering to hard-code. Map by title, reusing existing bibliography records. All requested works already occur in that PDF. Do not add duplicate records, fabricate metadata, or silently switch the version of Fed-pilot.

| Alias | Existing work |
|---|---|
| `FM_FEDAVG` | [3] Communication-Efficient Learning of Deep Networks from Decentralized Data |
| `FM_FLREVIEW` | [4] Advances and Open Problems in Federated Learning |
| `FM_LORA` | [5] LoRA: Low-Rank Adaptation of Large Language Models |
| `FM_HETLORA` | [6] Heterogeneous LoRA for Federated Fine-tuning of On-Device Foundation Models |
| `FM_FAH` | [7] Federated Adaptive Fine-Tuning of Large Language Models with Heterogeneous Quantization and LoRA |
| `FM_HELLO` | [8] Fed-HeLLo: Efficient Federated Foundation Model Fine-Tuning With Heterogeneous LoRA Allocation |
| `FM_QLORA` | [10] QLoRA: Efficient Finetuning of Quantized LLMs |
| `FM_FEDEX` | [16] FedEx-LoRA: Exact Aggregation for Federated and Efficient Fine-Tuning of Large Language Models |
| `FM_FAIR` | [17] LoRA-FAIR: Federated LoRA Fine-Tuning with Aggregation and Initialization Refinement |
| `FM_OORT` | [26] Oort: Efficient Federated Learning via Guided Participant Selection |
| `FM_BALANCER` | [27] FedBalancer: Data and Pace Control for Efficient Federated Learning on Heterogeneous Clients |
| `FM_PYRAMID` | [28] PyramidFL: A Fine-Grained Client Selection Framework for Efficient Federated Learning |
| `FM_LEGEND` | [32] Adaptive Parameter-Efficient Federated Fine-Tuning on Heterogeneous Devices |
| `FM_ADALORA` | [38] AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning |
| `FM_FISH` | [39] Training Neural Networks with Fixed Sparse Masks |
| `FM_PILOT` | [40] Fed-pilot: Optimizing LoRA Allocation for Efficient Federated Fine-Tuning with Heterogeneous Clients; arXiv:2410.10200v2 |

Map these labels to existing labels, or add them once if absent:
- `fig:fm-motivation`: current experiment-P Figure 1 placeholder.
- `sec:fm-related`: II. Related Work.
- `sec:fm-system`: III. System Model and Problem Formulation.
- `sec:fm-design`: IV. FedMATRIX-LoRA Design.
- `sec:fm-experiments`: V. Experiments.
- `sec:fm-conclusion`: VI. Conclusion.
- `sec:fm-allocation`: IV-C. Resource-Feasible Matrix Allocation.
- `sec:fm-score-study`: V-C. Scoring Reliability.
- `sec:fm-ablations`: V-D. Ablation of Client-Aware Matrix Selection.
- `eq:fm-local-score`, `eq:fm-depth-calibration`, `eq:fm-normalization`: current equations (15)--(17), respectively. Preserve their current labels if different.

## 2. Patch I: Introduction

### Exact edit range

Inside `\section{Introduction}`, replace the prose beginning
`Federated learning enables multiple clients to adapt a shared model`
and ending
`the framework before concluding.`
with the complete block below. Retain the section heading/label. The old three contribution bullets and the old result-template sentences beginning `The mean Local--Server-Proxy selection distances are` are within the replacement range and must not remain as duplicates.

Retain the new P figure placeholder. The deleted old SST-2 six-configuration placement experiment must remain deleted.

### Fixed argument sequence

Setting -> resource footprint and rank/placement distinction -> projection-level choices -> data-conditioned importance -> closest related approaches -> controlled P question -> two design requirements -> method -> three contributions.

### Exact replacement prose

```latex
% I1: Why the federated adaptation problem arises.
Foundation models provide reusable representations, but their adaptation often depends on data held by different institutions or devices. Federated learning enables these data holders to optimize a shared model without pooling their raw examples~\cite{FM_FEDAVG,FM_FLREVIEW}. The scale of pretrained models, however, makes full-parameter updates expensive for clients with limited memory, computation, and communication capacity. Low-rank adaptation (LoRA) reduces the trainable parameter set by representing weight updates through compact factors while keeping the pretrained backbone fixed~\cite{FM_LORA}. Federated LoRA thus makes collaborative adaptation more accessible, but it leaves an allocation question: which parts of the adapter should each client train with its available resources?

% I2: Explain the memory motivation without dismissing rank adaptation.
This question is not determined by adapter size alone. Training memory includes the frozen backbone, trainable parameters and their optimizer states, and intermediate activations required by backpropagation. Reducing rank shrinks the adapter-related state, but does not necessarily remove the backward computation needed to reach a trainable location. Fed-HeLLo identifies this distinction and reports limited total-memory savings from rank reduction when activations dominate~\cite{FM_HELLO}. Choosing trainable locations therefore complements rank adaptation: it changes both the parameters receiving updates and, under partial-adapter execution, the activation dependencies that must be retained. We study target selection at a fixed rank, separating this decision from the amount of capacity assigned within each selected adapter.

% I3: Introduce matrices before asking the reader to reason about selection.
A Transformer block contains several target projections, such as Query, Key, Value, and feed-forward transformations. Each can receive a distinct LoRA update, so a block-level allocation couples choices that can instead be made separately. The LoRA placement study and AdaLoRA's adaptive rank allocation already establish that adaptation value varies across matrices and layers~\cite{FM_LORA,FM_ADALORA}. These findings motivate treating the adapter subset as a decision variable rather than selecting a common location pattern and changing only its size. At a fixed rank, matrix-level selection allows a client to retain some projections within a block without assigning training capacity to every candidate projection in that block.

% I4: Explain importance and the role of the data distribution.
Selecting among these candidates requires an estimate of their value before committing a training budget. Importance scores provide such an estimate by measuring a parameter block's sensitivity to an adaptation objective. Gradient- and Fisher-based selection methods use information from the task loss to prioritize updates~\cite{FM_FISH,FM_HELLO}. The data used for this assessment are consequential in federated learning: two clients can start from the same global adapter yet optimize different local objectives because their sample distributions differ. Accordingly, matrix importance should be understood as conditional on the model state and the data distribution, rather than as a fixed attribute of the pretrained architecture. This raises the question of whether a single importance vector adequately represents the adaptation priorities of heterogeneous clients.

% I5: Acknowledge existing client-aware work and state the specific focus.
Fed-HeLLo estimates layer importance on server-held proxy data and uses the resulting scores to guide client allocations~\cite{FM_HELLO}. A proxy distribution provides a shared reference, but may assign priorities different from those induced by an individual client's objective. Fed-pilot further incorporates local and globally aggregated importance information into memory-constrained LoRA allocation~\cite{FM_PILOT}. Building on importance-guided adaptation, we investigate individual target-projection choices within each client and coordinate those choices under local memory and latency limits and a shared round budget. The resulting problem couples the source of importance information, the granularity of selection, and the feasibility of executing the selected updates.

% I6: Protocol only. No empirical outcome is available for this block yet.
A controlled motivating comparison is designed to distinguish differences in matrix priorities from their consequences for local adaptation. On CIFAR100 with ViT-base, it contrasts Local, which assigns each client its own scores; Local-Mean, which averages client scores into one shared vector; and Server-Proxy, which evaluates a separate server-held proxy set. The comparison spans IID data and Dirichlet partitions with concentration parameters $1.0$ and $0.1$. It holds the score formula, starting adapter, selected-matrix count, rank, local training length, and feasibility checks fixed within each comparison. Selection disagreement is measured separately from the reduction in held-out local validation loss. Local-Mean isolates the effect of sharing the same locally computed evidence, whereas Server-Proxy examines a distinct scoring-data source. The two planned panels in Fig.~\ref{fig:fm-motivation} connect these questions without equating different selections with better selections.
\FMtodo{Experiment P results are pending. Insert the verified selection-disagreement and paired validation-loss findings, with uncertainty, before drawing an empirical conclusion.}

% FM_P_FIGURE: insert the existing experiment-P figure environment here once.

% I7: The two design requirements, not a list of solver achievements.
The methodological challenge has two parts. First, importance assessment must distinguish client-specific adaptation priorities at the current global model without requiring trial training of every candidate configuration. A low-cost gradient-based profile addresses this assessment problem. Second, those priorities must be translated into feasible allocations. A high-scoring subset can exceed a client's memory limit, and configurations that are feasible individually can jointly exceed the round budget or incur excessive synchronization latency. Thus, neither a shared importance ranking nor independent local selection alone specifies the desired training round. Client-conditioned assessment and resource-feasible coordination must be connected.

% I8: Explain the method through the two requirements.
We propose FedMATRIX-LoRA, a client-aware matrix-level adaptation framework for resource-constrained federated fine-tuning. During profiling refreshes, each client evaluates candidate LoRA factors on a local mini-batch at the current global adapter. The resulting scores define configuration priorities, while the resource model determines which configurations are feasible. Clients generate candidate configurations at different matrix-equivalent costs; the server coordinates participation and configuration choice under the shared budget and latency objective. Selected adapters are trained locally and aggregated matrix-wise to update a shared global adapter. In this design, local evidence determines preferred adaptation locations, and resource coordination determines which proposed updates can be executed together.

Our contributions are threefold:
\begin{itemize}
\item We formulate client-aware target-matrix selection for resource-constrained federated fine-tuning, making the trainable projection subset responsive to local data and device feasibility rather than specifying it solely through adapter capacity.
\item We develop FedMATRIX-LoRA, which connects local gradient-based profiling with feasible configuration generation and server coordination. The framework supports distinct projection choices within a Transformer block and across clients while maintaining a shared global adapter through matrix-wise aggregation.
\item We provide a conditional stationarity analysis that relates selective aggregation to effective-update bias and matrix coverage, and evaluate the complete framework on image classification, language understanding, and dialogue summarization under heterogeneous data and analytical resource profiles.
\end{itemize}

Section~\ref{sec:fm-related} positions the work relative to prior studies. Section~\ref{sec:fm-system} presents the system model and problem formulation, and Section~\ref{sec:fm-design} describes FedMATRIX-LoRA and its analysis. Section~\ref{sec:fm-experiments} reports the evaluation, followed by the conclusion in Section~\ref{sec:fm-conclusion}.
```

### Exact P-placeholder caption replacement

Replace only the current Figure 1 caption, preserving its label, framed placeholder, width, and float settings:

```latex
\caption{Planned motivating comparison of scoring sources under data heterogeneity. (a) Jaccard distance between Local and Server-Proxy matrix selections. (b) Held-out local validation-loss reduction for Local, Local-Mean, and Server-Proxy at matched matrix counts, ranks, and training lengths. \FMtodo{Insert the verified P panels, seed set, aggregation unit, and uncertainty definition.}}
```

Do not insert numerical examples, the old placement data, or sentences such as `the gap increases with heterogeneity`, `local scoring is necessary`, or `local scoring improves global convergence`. Once results exist, this draft-only protocol/result block will be revised separately; that is not this task.

## 3. Patch II: Related Work

### Exact edit range

Retain `\section{Related Work}` and its label. Replace the body beginning
`Parameter-efficient and selective adaptation.`
and ending
`is a coordination variable.`
immediately before Section III. Keep the same three conceptual groups, using the exact paragraphs below. Do not turn them into a catalogue, comparison table, or a new section of claimed disadvantages.

### Exact replacement prose

```latex
\noindent\textbf{Parameter-efficient and selective adaptation.}
Parameter-efficient fine-tuning changes either the representation of an update or the subset of parameters that is trained. LoRA represents updates through low-rank factors attached to pretrained matrices, while QLoRA combines a quantized frozen backbone with trainable low-rank adapters~\cite{FM_LORA,FM_QLORA}. These mechanisms reduce different components of the adaptation footprint. Target selection introduces a further choice: an available adapter need not be trained on every client in every round. The distinction is useful in heterogeneous systems, where a common candidate architecture can admit different feasible trainable subsets.

Importance-aware methods provide a basis for making such choices. AdaLoRA assigns nonuniform rank budgets across weight matrices through importance-guided pruning of an SVD-style update parameterization~\cite{FM_ADALORA}. FISH constructs a sparse trainable-parameter mask from Fisher-based importance scores~\cite{FM_FISH}. These methods demonstrate that uniform allocation is not the only way to organize a limited adaptation budget. FedMATRIX-LoRA applies importance-guided selection to a different decision: the fixed-rank target subset assigned to each federated client. Whereas within-matrix rank allocation controls adapter capacity, client-conditioned target selection determines the projections receiving that client's updates. Resource coordination then determines which client configurations can be executed together.

\noindent\textbf{Heterogeneous federated LoRA.}
HetLoRA supports heterogeneous client ranks and combines local rank self-pruning with server-side sparsity-weighted aggregation~\cite{FM_HETLORA}. FAH-QLoRA jointly considers quantization and LoRA rank in federated resource adaptation~\cite{FM_FAH}. These approaches establish the value of adapting capacity or numerical precision to client resources. As discussed by Fed-HeLLo, however, reducing rank primarily decreases optimizer-state memory in activation-dominated settings, motivating partial-layer training as a complementary allocation dimension~\cite{FM_HELLO}. LEGEND jointly configures tuning depth and rank distribution, explicitly connecting the location of trainable layers with resource use~\cite{FM_LEGEND}. Its combination of depth and rank illustrates that placement and capacity can jointly affect the resource--performance trade-off.

Fed-HeLLo further accounts for unequal layer importance through scores computed on server-held proxy data and geometric allocation strategies~\cite{FM_HELLO}. Its score-guided strategy converts a shared assessment into allocation probabilities; different clients can receive different masks even though the underlying importance evidence is shared. FedMATRIX-LoRA instead estimates importance on each client's data and exposes separate projection choices inside a block. This separates two aspects of heterogeneity: differences in client training capacity and differences in the data-dependent priorities used to allocate that capacity.

Fed-pilot is the closest importance-guided allocation counterpart. In its block-indexed formulation, local and cross-client, temporally aggregated information-gain scores guide memory-constrained LoRA allocation, and compensated aggregation addresses uneven updates~\cite{FM_PILOT}. FedMATRIX-LoRA develops a different allocation formulation: independent target-projection indicators within blocks are coordinated across clients under memory limits, latency constraints, and a shared round budget. Local profiling is performed over the candidate target set at refresh rounds, and the resulting configurations are compared at the server. The formulation thereby connects within-block projection choices and client-specific importance with the feasibility of a jointly scheduled training round.

\noindent\textbf{Aggregation and resource coordination.}
Aggregation and allocation address related but distinct parts of federated adaptation. FedEx-LoRA treats the mismatch introduced by aggregating low-rank factors, while LoRA-FAIR studies aggregation and initialization refinement~\cite{FM_FEDEX,FM_FAIR}. These directions concern how local updates are combined. Resource-aware methods such as Oort, FedBalancer, and PyramidFL address participant selection or training-work coordination under heterogeneous conditions~\cite{FM_OORT,FM_BALANCER,FM_PYRAMID}. In FedMATRIX-LoRA, the server decision also includes the trainable target subset assigned to a participating client. Feasible configurations therefore connect local adaptation preferences to the round-level allocation problem, rather than treating client participation and the internal trainable subset as unrelated decisions. The matrix-wise analysis characterizes the update pattern induced by this selective execution.
```

## 4. Patch IV-B: Client-Conditioned Matrix Profiling

### Exact edit range and preservation

Retain subsection IV-B and its label. Replace its body beginning
`The purpose of profiling is to compare candidate updates`
and ending
`short-term training improvement is examined in Section V-C.`
immediately before `Resource-Feasible Matrix Allocation`.

Before replacement, record the existing labels and mathematics of equations (15)--(17), the calibration schedule, and the additive utility expression. The complete replacement below reproduces that mathematics. Reuse existing equation labels and notation/macros. Do not create a second copy of the formulas or renumber manually.

Protected mathematical content:
- A target score is the sum of squared gradients of its LoRA factors on the average local batch loss.
- The depth factor is `(1+d_j)^rho`; candidate position is `(j-1)/(L-1)`.
- The evaluated schedule remains `rho = 1 + 1.5 I_pair + eta`, with the same task and partition definitions.
- Normalization uses one common maximum over candidate clients and target matrices, with the existing positive floor `delta`.
- Configuration utility is the sum of selected normalized matrix scores.

Do not change candidate indexing to physical-layer depth, replace sum by mean, sample a different batch, add EMA/adaptive calibration, claim an unbiased Fisher estimate, or modify any training implementation. The four bold lead-ins below organize the explanation; they are not new algorithmic stages.

### Exact replacement prose and formulas

```latex
\noindent\textbf{Client-conditioned assessment.}
Profiling supplies an importance estimate before a client's training configuration is selected. At a common global adapter, the local loss depends on the client's examples; its gradient therefore describes sensitivity to the parameters under that client's adaptation objective. A shared score vector summarizes a common reference objective, whereas separate local evaluations preserve differences among client objectives. We use this distinction to assign update priorities at the target-matrix level. The goal is to inform which LoRA factors a client should train, while the resource constraints in Section~\ref{sec:fm-allocation} determine which combinations can be executed.

\noindent\textbf{A single-pass gradient score.}
Gradient- and Fisher-based criteria have been used to select trainable parameters and LoRA layers~\cite{FM_FISH,FM_HELLO}. We adopt a gradient-squared criterion because it can be evaluated for all candidate targets in one backward pass, without separately training each proposed configuration. During a refresh at round $k$, client $i$ attaches LoRA modules to the candidate projections, loads the current global adapter $\theta^k$, and evaluates the average loss on a local mini-batch $\mathcal B_i^k$. Let $\theta_j^k$ denote the LoRA factors associated with target matrix $j$. Its raw score is
\begin{equation}
 g_{i,j}^{k}=\sum_{p\in\theta_j^k}
 \left(\nabla_p\mathcal L_i(\theta^k;\mathcal B_i^k)\right)^2.
 \label{eq:fm-local-score}
\end{equation}

The score measures the aggregate magnitude of the local batch-loss gradient over the adapter's trainable coordinates. Squaring makes contributions from different parameter coordinates nonnegative, and summation gives a block-level measure rather than an average sensitivity per parameter. For a fixed parameterization, a larger gradient norm indicates greater immediate loss sensitivity to a perturbation of that block, motivating its use as an update-priority signal. Because the calculation uses the gradient of a batch-averaged loss, we describe it as a Fisher-inspired proxy rather than an exact Fisher estimate. Its role is to rank candidate updates before local training, not to substitute for the observed task metric after training.

Both the local examples and $\theta^k$ enter the score. Consequently, clients may assign different priorities to the same target even when their models begin a round from the same global state. Re-evaluation at a later refresh also allows the priorities to change as the global adapter evolves. The single-pass design obtains a score for every candidate at a refresh, including candidates not selected for that client's preceding local update. This avoids restricting the next allocation decision to the client's previously active targets, without requiring trial optimization of the candidate configurations.

\noindent\textbf{Shared positional calibration.}
The data-dependent score is supplemented by a structural preference over candidate positions. Prior work on partial LoRA fine-tuning reports that deeper adaptation can provide favorable performance--resource trade-offs in the studied settings~\cite{FM_LEGEND}. We incorporate this observation through a multiplicative depth factor:
\begin{equation}
 \widetilde g_{i,j}^{k}=g_{i,j}^{k}(1+d_j)^\rho.
 \label{eq:fm-depth-calibration}
\end{equation}
Here $d_j=(j-1)/(L-1)$ is the normalized position in the ordered candidate set. For the evaluated configurations, $\rho=1+1.5I_{\mathrm{pair}}+\eta$, where $I_{\mathrm{pair}}$ indicates a sentence-pair task and $\eta=0,1,2$ denotes IID, ordinary non-IID, and severe non-IID settings, respectively. This is the specified calibration schedule; the local dependence remains in $g_{i,j}^{k}$.

The multiplier applies a common positional preference without replacing the client-specific evidence. It can change an individual client's ranking, but does not force clients with different raw scores to share a ranking or select the same matrices. This separates the source of importance information from the structural prior applied to it. The No-Depth comparison in Section~\ref{sec:fm-ablations} is designed to isolate the contribution of this calibration while retaining the local scoring and allocation procedures.

\noindent\textbf{Configuration utility and refresh.}
The server coordinates configurations proposed by different clients. We therefore use a common normalization scale rather than assigning a separate unit scale to each client's largest score:
\begin{equation}
\begin{gathered}
 G_{\max}^{k}=\max_{\substack{h\in S^k\\1\le j\le L}}
                    \widetilde g_{h,j}^{k},\\
 v_{i,j}^{k}=\frac{\widetilde g_{i,j}^{k}}
                  {\max\{G_{\max}^{k},\delta\}}\in[0,1].
\end{gathered}
\label{eq:fm-normalization}
\end{equation}
The positive constant $\delta$ prevents division by zero. Using the same divisor preserves the relative magnitudes of the calibrated scores across both clients and matrices, and sets the utility scale used in the server's utility--latency trade-off. For assignment $m_i^k$, the configuration utility is $V_i^k(m_i^k)=\sum_{j=1}^{L}m_{i,j}^{k}v_{i,j}^{k}$. Thus, local data determine the raw priorities, the depth factor supplies a structural preference, and the common scale makes those scores directly usable in the shared allocation objective. The sum is a configuration-selection proxy; it does not assume that the full training loss separates into independent matrix losses.

Scores are cached between designated refresh rounds and recomputed when the cache is unavailable or a refresh is due. Reuse avoids repeating the profiling pass at every allocation decision, while a refresh reconnects the score vector to the current adapter. Raw examples and profiling gradients remain local; coordination uses matrix scores and configuration summaries. The profiling sample count and refresh schedule are therefore part of the scoring protocol, rather than additional optimization variables. Section~\ref{sec:fm-score-study} specifies the controlled test of whether configuration scores rank short-term held-out loss reductions, and Section~\ref{sec:fm-ablations} specifies the end-to-end comparisons of scoring source, selection granularity, and calibration.
```

### Notation-only integration checks

- In the normalization display, `S^k` denotes the same candidate-client set as in the existing manuscript. If the source writes `\mathcal S^k`, preserve that macro consistently; do not change the set being maximized over.
- Retain the same candidate-order definition of `d_j` and the same `eta` calibration parameter; do not confuse it with the effective-round scale or optimizer learning rate in the convergence section.
- Replace `\mathcal L_i` and `\mathcal B_i^k` with existing loss/batch macros if equivalent. `theta_j^k` here denotes the parameter block associated with a target, as in the current definition; do not reinterpret it as the frozen full matrix.
- The `gathered` layout is a line-break choice only. Preserve the mathematics of current equation (17); no per-client normalization or changed latency weight is permitted.
- Do not expand the sentence about gradient sensitivity into a local-descent theorem, accuracy guarantee, or unbiasedness claim.

## 5. Source ledger and scientific boundaries (not manuscript content)

The English text above is newly drafted exposition. Its statements about FedMATRIX-LoRA are grounded in `main(2).pdf`, especially pp. 3--6. Interpretive connections explain that existing design; they do not introduce implementation changes. Experiment-P details come from the author's agreed protocol and are deliberately marked as pending.

Checked primary sources for the literature statements:

| Source | Location and supported use |
|---|---|
| LoRA, https://arxiv.org/pdf/2106.09685 | Sec. 4 and Sec. 7.1/Table 5: low-rank updates; attention-target placement comparison. Not evidence for client-specific allocation. |
| AdaLoRA, https://arxiv.org/html/2303.10512v2 | Fig. 1 and Sec. 3: matrix/layer importance and nonuniform rank allocation using an SVD-style parameterization. |
| FISH, https://proceedings.neurips.cc/paper/2021/hash/cb2653f548f8709598e8b5156738cc51-Abstract.html | Fisher-based fixed trainable-parameter masks. It does not establish the exact estimator or gains of FedMATRIX-LoRA. |
| Fed-HeLLo, author-uploaded TNNLS paper | PDF p. 2: rank/memory discussion; p. 5: proxy-data scores, allocation probabilities, geometric priors. |
| LEGEND, author-uploaded TMC paper | Sec. II-B--D: depth/location and rank-distribution studies; resource-adaptive depth and rank. |
| HetLoRA, https://aclanthology.org/2024.emnlp-main.717/ | Heterogeneous rank, local self-pruning, sparsity-weighted aggregation. |
| QLoRA, https://arxiv.org/abs/2305.14314 | Quantized frozen backbone with trainable low-rank adapters. |
| Fed-pilot, https://arxiv.org/html/2410.10200v2 | Sec. 3.1: block-indexed module definition; Sec. 4.1.2: local plus cross-client/temporal information-gain scoring; Sec. 4.2: compensated aggregation. |
| FedEx-LoRA, https://aclanthology.org/2025.acl-long.67/ | Low-rank aggregation mismatch and its correction. |
| FAH-QLoRA, LoRA-FAIR, Oort, FedBalancer, PyramidFL | Retain the bounded descriptions and existing citations in `main(2).pdf`; do not append unverified algorithm details or comparisons. |

Do not turn these scoped statements into `all prior work ignores importance`, `rank adaptation is ineffective`, `our granularity is universally finer`, `local scoring is the first of its kind`, or a universal deep-layer preference. Do not claim that matrix-score normalization guarantees fairness or unbiased global updates. These are editing constraints, not a list to print as limitations in the paper.

## 6. Acceptance checks and delivery

1. Confirm the only scientific-text changes are I, II, IV-B and the exact pending-P caption. Section III, the shortened DP part, current convergence analysis, its appendix, and old main-result values must remain unchanged. Mechanical label/format corrections must be logged separately.
2. Check that every `FM_*` citation alias resolves, every label resolves, and no duplicate labels/equation copies remain. Equations (15)--(17) must retain their mathematical definitions even if LaTeX numbering changes automatically.
3. Ensure the original six-configuration placement experiment stays absent. Retain P/A/B draft markers; do not claim that their experiments support a trend before results are supplied. No whole-paper substitution may silently remove those markers in protected sections.
4. The only statements of achieved evaluation in the new Introduction refer to the already existing image/language/summarization main experiments. Its convergence contribution refers to the conditional theorem already present, not a new unconditional AdamW guarantee.
5. Build the canonical source with its existing LaTeX/bibliography engine. Fix syntax and obvious line overflow introduced by these replacements without changing the locked argument. Do not change layout parameters to hit a page target. Existing framework-figure defects are outside this patch; report them rather than redesigning the figure without authorization.
6. Inspect the generated pages containing the three edited sections. Save the unified diff and a short `three_section_patch_report.md` containing the root path, citation/label mappings, unresolved evidence markers, blocked edits, and build result. This report is separate from the manuscript.
7. Return the revised LaTeX files, PDF if compiled, and diff. Final response in Chinese: what was replaced, what remains pending, and compilation status. Do not produce another plan or ask to run additional experiments.
