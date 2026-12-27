# FedMATRIX-LoRA: controlled manuscript rewrite

## 0. Execution contract

You are applying an editorial patch, NOT composing a new paper. Execute the replacements below. Do not paraphrase the supplied English, invent transitions, add claims, or broaden the experiment plan. Report completion in Chinese.

**Basis:** the author-uploaded `main.pdf`, 10 pages, containing the corrected SST-2/RoBERTa Figure 1 (Deep QKV 91.1, Shallow QKV 85.1, Value-only 92.1, All QKV 92.2). The instruction to DELETE this old placement experiment overrides earlier instructions to relocate it. Preserve its raw files and logs; remove it from the manuscript, not from the research archive.

**Canonical source:** inspect the project's existing build command and root `.tex`. The previously identified path `paper_assets/04_manuscript/infocom_2027/infocom_main.tex` is a candidate, not permission to edit every similarly named manuscript. Identify one root and its included files, snapshot the current diff, and patch only that source tree. Do not reset user changes, duplicate the whole project, modify training code, launch training, commit, or push. If an anchor is already absent because this patch was applied, skip it; if a substantive intervening edit conflicts, report that specific block and continue with independent blocks. Do not restore older prose over newer author edits.

**Permitted substitutions:** citation-key mapping; equation/section/figure label mapping; existing macros; necessary LaTeX syntax; verified experiment numbers and metadata in explicitly marked slots. All other supplied prose is locked. Use existing labels where possible and never hard-code new equation numbers.

`[[EQ22]]`, for example, means the original equation (22) in the reference PDF; replace it with the corresponding `\eqref{existing-label}`. `[[FIG3]]` means the original figure 3. Resolve these tokens BEFORE compiling. `FM_*` citation keys below are aliases: map them to existing bibliography keys by title; add only the specified missing entries. Map `sec:fm-*` references to existing section labels or add those labels.

Add this draft-only macro if needed:
```latex
\providecommand{\FMtodo}[1]{\textbf{[AUTHOR INPUT: #1]}}
```
A missing result must remain visibly marked with `\FMtodo{...}` and be listed in the handoff. Do not replace it with an invented result or a sentence implying an experiment is complete. A compiling draft with such markers is NOT submission-ready.

**Writing decisions already fixed:**
- Main thread: client-aware, target-matrix selection under resource constraints.
- Two design questions: how to assess client-conditioned importance; how to turn that assessment into feasible, jointly coordinated configurations.
- Do not claim the first use of gradients, local importance, matrix importance, or knapsack allocation.
- Do not claim local scores necessarily improve the global objective. Experiment P motivates; A probes the score; B tests end-to-end consequences.
- Keep fixed rank, current calibration, analytical resource models, and matrix-wise aggregation unchanged. No new normalization, optimizer, fairness rule, adaptive prior, or rank search.
- Do not add the local-descent proposition or score-error theorem. The only learning-theory addition is the agreed conditional stationarity analysis below.
- The DP remains the solver; remove its prominence, not the information needed to reproduce it.
- Do not add promotional adjectives, repeated disclaimers, implementation diaries, package lists, or an unrequested limitations section.

## 1. Citation map and verified scope

Existing aliases: `FM_FEDAVG` = original [3]; `FM_FLREVIEW` = [4]; `FM_LORA` = [5]; `FM_HETLORA` = [6]; `FM_FAH` = [7]; `FM_HELLO` = [8]; `FM_QLORA` = [10]; `FM_LEGEND` = [32]. Preserve the actual bibliography entries; these numbers are identification aids, not fixed numbering.

Add the following only if absent. These entries intentionally identify the versions used here; do not merge the author lists of different versions of AdaLoRA.
```bibtex
@misc{fm_adalora2023,
  title={AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning},
  author={Zhang, Qingru and Chen, Minshuo and Bukharin, Alexander and Karampatziakis, Nikos and He, Pengcheng and Cheng, Yu and Chen, Weizhu and Zhao, Tuo},
  year={2023},
  eprint={2303.10512},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2303.10512v2}
}
@inproceedings{fm_fish2021,
  title={Training Neural Networks with Fixed Sparse Masks},
  author={Sung, Yi-Lin and Nair, Varun and Raffel, Colin},
  booktitle={Advances in Neural Information Processing Systems},
  volume={34},
  year={2021},
  url={https://proceedings.neurips.cc/paper/2021/hash/cb2653f548f8709598e8b5156738cc51-Abstract.html}
}
@misc{fm_fedpilot2025,
  title={Fed-pilot: Optimizing LoRA Allocation for Efficient Federated Fine-Tuning with Heterogeneous Clients},
  author={Zhang, Zikai and Hu, Rui and Liu, Ping and Xu, Jiahao},
  year={2025},
  eprint={2410.10200},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  note={Version 2},
  url={https://arxiv.org/abs/2410.10200v2}
}
```
Aliases: `FM_ADALORA`, `FM_FISH`, `FM_PILOT` map to these entries or verified existing equivalents. An existing verified ICLR 2023 conference entry for AdaLoRA is preferable to adding a duplicate arXiv entry.

Evidence boundaries, for editing rather than publication text:
- LoRA, Sec. 7.1/Table 5: target attention-matrix choices have different results at matched trainable-parameter counts. Source: `https://arxiv.org/pdf/2106.09685`.
- AdaLoRA, Fig. 1 and Sec. 3: unequal matrix/layer importance and importance-aware rank allocation, not client-specific federated scheduling. Source: `https://arxiv.org/html/2303.10512v2`.
- FISH: Fisher-based selection of parameters to update; it does not establish that our batch-gradient squared norm is exact Fisher information.
- Fed-HeLLo, uploaded journal PDF pp. 2 and 5: rank reduction mainly reduces optimizer-state memory in the analyzed setting; shared proxy-data layer scores are converted to allocation probabilities, not a mandatory identical mask for all clients.
- LEGEND, uploaded journal PDF Sec. II-B--D: depth AND rank distribution are adapted. Do not classify it as rank-only.
- Fed-pilot, Sec. 3.1 and 4.1.2: block-indexed LoRA allocation with local/global gradient-based information-gain scores and memory-constrained knapsack optimization. Source: `https://arxiv.org/html/2410.10200v2`. Its existence rules out claiming that local importance plus knapsack is new. Do not invent a performance comparison with it.

## 2. Title, abstract, keywords

Replace the title with:
```latex
\title{FedMATRIX-LoRA: Client-Aware Matrix-Level Adaptation for Resource-Constrained Federated Fine-Tuning}
```

Replace the abstract body with the following. This uses only the existing main results, not unreported P/A/B outcomes:
```latex
Federated fine-tuning must reconcile heterogeneous client data with limited training resources. For low-rank adaptation (LoRA), the allocation problem concerns not only adapter capacity but also which target matrices each client should update. This paper presents FedMATRIX-LoRA, a client-aware matrix-level adaptation framework for resource-constrained federated fine-tuning. Each client evaluates candidate matrices using a local mini-batch at the current global adapter and constructs feasible configurations from the resulting importance scores. The server coordinates client participation and matrix configurations under a shared training budget and a round-latency objective. Selected adapters are trained locally and aggregated matrix-wise. This design couples data-dependent adaptation preferences with resource feasibility without changing the LoRA parameterization. Experiments on image classification, language understanding, and dialogue summarization show improvements over the evaluated baselines in task metrics and in resource efficiency under the adopted analytical client profiles.
```
Do not add P/A/B improvements or an unconditional convergence claim to this abstract. The convergence result belongs in the designated subsection until its integration checks pass.

Use these keywords, following the existing IEEE environment:
```latex
Federated fine-tuning, low-rank adaptation, client-aware matrix selection, resource heterogeneity
```

## 3. Introduction: replace the entire body, not the section heading

Anchor start: `Large pretrained Transformers, including language models`.
Anchor end: the roadmap paragraph ending `we conclude the paper in Section VI.`.
Remove the old Figure 1 environment wherever its float occurs. Remove its two analysis paragraphs beginning `To verify whether matrix position affects adaptation quality` and `Under the equal 12-matrix budget`. Do not move them to Experiments or the appendix. Preserve the new P figure only if it has already been added correctly.

Replace the Introduction body in this exact order. Comments identify paragraph function and do not appear in the PDF.

```latex
% I1: Setting and adaptation mechanism.
Federated learning enables multiple clients to adapt a shared model using data that remain locally held~\cite{FM_FEDAVG,FM_FLREVIEW}. Low-rank adaptation (LoRA) reduces the trainable parameter set by attaching low-rank updates to selected pretrained weight matrices while keeping the backbone frozen~\cite{FM_LORA}. This makes LoRA attractive for federated fine-tuning, where clients differ in both their local data distributions and their available training resources.

% I2: Why placement remains necessary even with rank adaptation.
A small adapter does not, however, imply a small training-memory footprint. Clients must also retain intermediate activations for backpropagation. Fed-HeLLo observes that reducing LoRA rank mainly decreases optimizer-state memory and can provide limited total-memory savings when activations dominate~\cite{FM_HELLO}. Selecting which adapters to train therefore complements rank adaptation: it changes the trainable locations rather than only the capacity assigned to them. We study this placement decision at a fixed rank to isolate the role of matrix selection.

% I3: What a target matrix is and why importance is considered.
A Transformer block contains distinct projection matrices, including Query, Key, and Value, each of which can receive a separate LoRA update. LoRA's matrix-placement study and AdaLoRA's importance-aware allocation show that adaptation value need not be uniform across target matrices~\cite{FM_LORA,FM_ADALORA}. Under a constrained budget, an importance estimate provides a practical way to prioritize candidate updates without training every possible configuration. The remaining question is whose data should determine that priority in a federated system.

% I4: Precise, non-universal contrast with server-side assessment.
Fed-HeLLo evaluates layer importance on a server-held proxy dataset and uses the resulting scores to guide client allocations~\cite{FM_HELLO}. Such a shared assessment reflects the proxy distribution, whereas a client's adaptation objective is determined by its own data. Even at the same global adapter, heterogeneous client objectives may produce different matrix priorities. This motivates examining whether a shared ranking adequately serves individual clients, rather than assuming that local assessment is always superior.

% I5: Insert the controlled experiment P block specified in Section 4 here.

% I6: Introduce the two designs, not four algorithmic obstacles.
These considerations lead to two coupled design questions. First, how can matrix importance be assessed for each client's data at the current global model state? Second, how can these preferences be converted into feasible training configurations while respecting both client-specific limits and a shared round budget? A high-scoring subset is useful only if the client can train it; independently feasible client choices must also be coordinated at the server.

% I7: Method overview, led by the adaptation decision.
We propose FedMATRIX-LoRA to address these questions through client-aware matrix-level adaptation. Each client estimates target-matrix importance from a local mini-batch and uses these scores to construct configurations subject to its memory and latency constraints. The server selects among the configurations under the round budget and latency objective, after which clients train the assigned adapters and the server aggregates their updates matrix-wise. Local assessment determines which updates are preferred; resource-aware coordination determines which of those updates are executed.

Our contributions are threefold:
\begin{itemize}
\item We formulate resource-constrained federated fine-tuning as client-aware target-matrix selection, allowing each client's trainable adapter subset to reflect its local data as well as its resource limits.
\item We develop FedMATRIX-LoRA, which connects local matrix profiling with feasible configuration generation, budget-constrained coordination, and matrix-wise aggregation.
\item We evaluate the resulting framework across image classification, language understanding, and dialogue summarization, examining task performance and the associated resource trade-offs.
\end{itemize}

The remainder of the paper reviews related work, defines the system model, presents FedMATRIX-LoRA, and evaluates the framework before concluding.
```

Keep three contributions. Do not promote suffix DP, MCKP, exponential-to-polynomial reduction, or a generic convergence result to a separate headline contribution. If completed A/B and the inserted theorem are verified, append exactly this sentence to contribution 3:
```latex
Controlled studies examine the scoring and selection mechanisms, and a conditional stationarity analysis characterizes the effect of selective aggregation.
```
Otherwise omit that sentence; do not imply completed validation.

## 4. New experiment P: fixed text with evidence-gated slots

Use the agreed P outputs only. Do not run P, reselect favorable seeds, or infer outcomes from the old placement experiment. Verify the metadata before using this block: CIFAR100/ViT-base; IID and Dirichlet 1.0/0.1; Local, Local-Mean, Server-Proxy; matched starting checkpoint, selected-matrix count/rank, training steps, and resource feasibility. Record actual profiling sample counts rather than claiming equal scoring cost without evidence.

Insert this paragraph at I5:
```latex
To examine this question, we compare three scoring sources on CIFAR100 with ViT-base under IID and Dirichlet-partitioned client data. Local assigns each client its own matrix scores; Local-Mean averages the client scores into a shared vector; Server-Proxy evaluates a separate server-held proxy set. All three use the same score definition and selection procedure. At matched model initialization, matrix budget, and local training length, Fig.~\ref{fig:fm-motivation} compares selection disagreement and the reduction in held-out local validation loss. The comparison separates disagreement in matrix priorities from its consequences for short-term adaptation.
\FMtodo{Insert the verified P findings using the result template below.}
```
If the actual P protocol differs, do not silently change the supplied paragraph: mark the mismatching details and leave that block pending while applying all independent edits. No implication of experiment completion is allowed while this block is pending.

Use this caption after mapping the actual plotted statistics:
```latex
\caption{Client-conditioned matrix selection under data heterogeneity. (a) Jaccard distance between Local and Server-Proxy matrix selections. (b) Held-out local validation-loss reduction for Local, Local-Mean, and Server-Proxy at matched matrix budgets and training steps. Larger loss reduction indicates greater short-term improvement. \FMtodo{State the actual seeds, aggregation unit, and error-bar definition.}}
\label{fig:fm-motivation}
```
Use an existing verified plot file. If unavailable, insert a plain framed placeholder with the text `\FMtodo{Verified experiment P figure}`; never draw a plausible-looking curve.

The findings template is deliberately factual. Fill values from raw results and retain all three partition settings:
```latex
The mean Local--Server-Proxy selection distances are \FMtodo{IID, alpha=1.0, alpha=0.1 values}, respectively. The paired differences in validation-loss reduction between Local and Server-Proxy are \FMtodo{same-order values with the stated uncertainty}, while the corresponding Local--Local-Mean differences are \FMtodo{same-order values}. These measurements characterize how scoring provenance affects selection and local adaptation in the evaluated settings.
```
Do not add `increases with heterogeneity`, `proves the necessity`, `significantly better`, or `improves global convergence` unless a separate author-approved sentence is supplied. Results not favoring Local must remain visible. A high Jaccard distance alone does not establish useful personalization or eliminate minibatch-estimation noise.

## 5. Related Work: three compact paragraphs, with a precise closest-work comparison

Replace the entire Related Work body, retaining its section label. Citation aliases for the existing aggregation works `[16]--[19]` and scheduler works `[26]--[30]` must map to their original keys, not to new invented references. Keep dormant `.bib` records even when no longer cited.

```latex
\noindent\textbf{Parameter-efficient and selective adaptation.}
LoRA learns low-rank updates to selected pretrained matrices, while quantization reduces the storage precision of the frozen backbone~\cite{FM_LORA,FM_QLORA}. Beyond a uniform adapter budget, AdaLoRA allocates rank across matrices according to importance, and FISH selects trainable parameters using Fisher-based scores~\cite{FM_ADALORA,FM_FISH}. These studies establish importance-guided allocation as an existing principle. Our focus is the choice of target matrices for individual federated clients under coupled data and resource heterogeneity, rather than a new importance principle or rank parameterization.

\noindent\textbf{Heterogeneous federated LoRA.}
HetLoRA adapts ranks to heterogeneous clients, and FAH-QLoRA considers quantization and rank jointly~\cite{FM_HETLORA,FM_FAH}. Fed-HeLLo allocates layers using importance estimated from server-side proxy data, whereas LEGEND jointly considers tuning depth and rank distribution~\cite{FM_HELLO,FM_LEGEND}. Fed-pilot is particularly relevant: it combines local and global gradient-based information-gain scores with memory-constrained LoRA allocation and compensated aggregation~\cite{FM_PILOT}. FedMATRIX-LoRA instead makes individual target-projection choices available within each block and coordinates client configurations under memory, latency, and shared round-budget constraints. The distinction is the decision granularity and constraint coupling, not the use of local information or knapsack optimization by itself.

\noindent\textbf{Aggregation and resource coordination.}
Complementary work refines the aggregation and initialization of heterogeneous LoRA updates~\cite{FM_AGGREGATION_KEYS}. Resource-aware federated methods also select participants or regulate training pace under system constraints~\cite{FM_SCHEDULER_KEYS}. FedMATRIX-LoRA couples participant selection with the trainable matrix subset assigned to each client, so the configuration itself, rather than only client participation, is a coordination variable.
```
`FM_AGGREGATION_KEYS`: use the existing keys for FedEx-LoRA and LoRA-FAIR only. `FM_SCHEDULER_KEYS`: use existing Oort, FedBalancer, and PyramidFL keys. Preserve the bibliography data from the current source. Do not infer that these are the only relevant papers or that no other method supports client-specific adaptation.

## 6. System Model: surgical edits, not a new model

Keep original equations (1)--(6) and (9)--(16), their definitions, and the client-uniform global objective. Do not silently change it to sample-weighted training. Keep the current formulas for approximate memory and latency.

6.1 Replace the paragraph beginning `Unlike conventional federated LoRA methods that activate` and ending `local adaptation utility.` with:
```latex
We treat the trainable adapter subset as a client-specific decision. A target matrix denotes a pretrained projection, such as Query, Key, or Value; selecting it means updating its associated LoRA factors, not the frozen pretrained matrix itself. The rank of every selected adapter is fixed to the same value, so configuration differences arise from target selection.
```

6.2 Replace the paragraph beginning `To evaluate the benefit of different configurations before optimization` and ending `V_i^k(0)=0` with:
```latex
Let $V_i^k(\mathbf m_i^k)$ denote the profiled utility of client $i$'s matrix configuration. It is computed from local data at the current global adapter and summarizes the estimated priority of the selected updates. We set $V_i^k(\mathbf 0)=0$. The profiling procedure is defined in Section~\ref{sec:fm-profiling}.
```

6.3 Delete the paragraph beginning `Compared with conventional layer-level allocation` through `selecting important matrices within each Transformer layer.`, INCLUDING original equations (7)--(8). Replace with one sentence:
```latex
Layer-group allocation is recovered by constraining all candidate matrices in a Transformer block to share the same selection indicator.
```
Do not call this a theorem or use feasible-set inclusion as evidence of better trained-model accuracy.

6.4 Keep the original normalized-count caveat immediately before the memory model. After the latency formula insert exactly:
```latex
The coefficients define an analytical resource profile; equal matrix-equivalent costs need not correspond to identical measured hardware costs.
```

6.5 Replace the NP-hardness paragraph beginning `The above optimization problem is NP-hard.` through `to solve the proposed problem.` with:
```latex
The formulation couples client-level feasibility with a shared round budget. We implement it by constructing feasible configurations locally and coordinating these configurations at the server.
```
No separate NP-hardness reduction or complexity-compression subsection is needed.

## 7. Method: move the intellectual focus to client-conditioned profiling

Use these subsections under the existing Section IV (do not create a second methods section):
A. Framework Overview
B. Client-Conditioned Matrix Profiling
C. Resource-Feasible Matrix Allocation
D. Local Training and Matrix-Wise Aggregation
E. Convergence of Matrix-Wise Aggregation

### 7.1 Overview
Replace old IV-A with:
```latex
FedMATRIX-LoRA links data-dependent matrix assessment to resource-feasible execution. As illustrated in Fig.~\ref{fig:fm-framework}, clients profile candidate matrices at the current global adapter and construct configurations satisfying their local limits. The server coordinates these configurations under the round budget and latency objective. Clients then update the assigned adapters, and their results are aggregated matrix-wise. The scoring mechanism and the allocation procedure are described separately below.
```
Map `fig:fm-framework` to the existing workflow figure. Preserve the picture unless its editable source is available; in that source change only `One-batch local FIM` to `Local gradient-squared profiling` and `MCKP` to `Budget-constrained allocation`. Do not redraw the figure, modify results, or silently leave a stale FIM label. If no figure source is available, list that one label as pending.

Move the existing configuration tuple and its symbol definitions from old IV-A to subsection C, immediately before local configuration generation. Delete the duplicate displayed menu-optimization problem, original (17)--(21); the original problem (11)--(16) and the later recurrence already specify the decision. Preserve any necessary symbol definitions and reference the existing global objective label.

### 7.2 Profiling: fixed replacement around unchanged equations
Add `\label{sec:fm-profiling}` to subsection B. Keep the numerical definitions of original (22), (23), (24), the normalized depth, the complete evaluated rho rule, and the additive configuration score. Use the following prose around them; remove the old profiling prose to avoid duplication.

Before original (22):
```latex
The purpose of profiling is to compare candidate updates before allocating a training budget. At a common global adapter, the gradient of a client's loss reflects how that objective responds to changes in the trainable parameters. Gradient- and Fisher-based criteria have been used to prioritize parameters and LoRA layers~\cite{FM_FISH,FM_HELLO}. We use this principle at the target-matrix level, evaluating each client on its own data rather than assigning every client a shared importance vector.

During a refresh, client $i$ loads the current global adapter, attaches LoRA modules to the candidate projections, and performs one backward pass on a local mini-batch $\mathcal B_i^k$. The score of target matrix $j$ is the squared norm of the gradients of its associated LoRA factors:
```
Insert the unchanged original equation (22).

Immediately after (22):
```latex
Here, $\theta_j^k$ contains the trainable LoRA factors associated with target matrix $j$, and $\mathcal L_i(\theta^k;\mathcal B_i^k)$ is the average mini-batch loss. The score is a Fisher-inspired gradient-squared proxy for update priority. Because both the local examples and the current adapter enter the calculation, clients can assign different priorities to the same target matrix. It is not an exact Fisher estimate or a prediction of final task accuracy.

We additionally apply the following shared depth factor, motivated by position-dependent adaptation observed in prior work~\cite{FM_LEGEND}:
```
Insert the unchanged original equation (23), followed by the original explicit definitions of `d_j` and the evaluated `rho` rule. Then insert:
```latex
This factor is a structural prior applied to a client-specific score, rather than a ranking learned independently of local data. We retain it as an auxiliary design choice and isolate its contribution in the calibration ablation.

A common positive normalization places the calibrated scores on the scale used by the server objective while retaining their relative magnitudes:
```
Insert unchanged (24), `delta` definition, and the existing additive configuration-utility expression. Then:
```latex
The additive utility provides a tractable objective for configuration selection. Scores are cached between refreshes to amortize profiling; raw examples and gradients are not uploaded. The empirical relation between this utility and short-term training improvement is examined in Section~\ref{sec:fm-score-study}.
```
If A/B results are not available, keep their subsection placeholders visible; do not turn the final sentence into an unsupported effectiveness claim. Do not claim that common normalization removes client-selection bias. Do not introduce Taylor formulas or local-descent theorems here.

### 7.3 Allocation: preserve reproducibility in approximately half a page
Subsection C begins with the moved configuration tuple and definitions. Then add the following text, with the existing formulas inserted at the specified positions.

```latex
\noindent\textbf{Local configurations.}
Under the adopted memory model, feasibility depends on the selected-matrix count and the earliest selected position through the retained-activation term. For each count $c$, the client therefore searches over feasible earliest positions and retains a configuration with the largest profiled utility. Let $Q_{i,e}^k(t)$ denote the maximum utility of selecting $t$ matrices from the suffix $\{e,\ldots,L\}$. Its recursion and the utility for configurations whose earliest selected position is $e$ are:
```
Insert unchanged original (25), INCLUDING boundary states `Q_{i,e}^k(0)=0` and `Q_{i,L+1}^k(t>0)=-\infty`.

```latex
Only configurations satisfying the matrix-count, memory, and latency constraints are retained. Under the current count-based latency model, configurations with the same cost consume the same server budget and have the same latency; retaining the highest-utility feasible configuration at each cost therefore suffices for subsequent coordination.

\noindent\textbf{Server coordination.}
The server enumerates the distinct feasible latency thresholds $\tau\le T_{\max}$. For each threshold, it removes configurations exceeding $\tau$ and solves the remaining multiple-choice knapsack problem, choosing at most one configuration per client. With $H_i(w)$ denoting the largest utility attainable from the first $i$ client menus at budget $w$, the recursion is:
```
Insert unchanged original (26), the zero-utility inactive choice, and initial condition `H_0(w)=0`.

```latex
The server selects the threshold and configuration assignment with the largest total utility minus $\lambda\tau$. This procedure optimizes the stated profiled objective; its role is to realize client-conditioned selection under the resource model. Algorithm~\ref{alg:fm-main} summarizes the complete training round.
```

Delete original Lemma 1, Lemma 2 and their proofs from the BODY. Preserve them unchanged in a separate supplementary `.tex` file, with labels mapped if necessary; do not automatically include them in the main submission or reference a nonexistent appendix. Delete both explanatory complexity paragraphs, including the exponential-to-polynomial promotion. No need to repeat their asymptotic expressions in the main text. Do not delete recurrence boundary conditions or the reason same-cost pruning is valid.

### 7.4 Training and aggregation
Move old IV-C2 to subsection D. Preserve original equation (27), the definition of updating-client set, and the zero-updater case. Keep task-head training described as in the actual experiment.

Replace `while unselected matrices remain frozen during local optimization` with `Only selected LoRA parameters are updated locally`. This avoids asserting that an omitted adapter was retained in the forward model. Check the experiment's actual model-construction path and report any omission/freezing mismatch in the edit report; do not change the code or silently claim a different execution model.

Replace the final paragraph beginning `The updated global adapter` with:
```latex
The updated global adapter is used to initialize the next round. Because the updating client set can differ across target matrices, the aggregation averages only the clients contributing to each matrix and preserves the previous value when no update is available.
```
Keep Algorithm 1's computation unchanged. Relabel only its section comments to match subsections B--D; preserve scoring, calibration, normalization, cache, DP, threshold enumeration, and aggregation steps. Do not replace it with generic pseudocode.

## 8. Conditional convergence: insert the agreed result, not a new theory project

Insert subsection E after aggregation. Use the existing theorem/lemma/proof environments; add their declarations only if missing. `gamma` below is an effective round scale, not the per-step AdamW learning rate. Include every actually trained shared block in the analyzed parameter vector. If the actual aggregation is no longer the manuscript's fixed-rank per-block mean, stop this block and report the specific discrepancy. Do not alter the theorem to accommodate an unverified implementation.

This block restates the already discussed effective-update result. It does not include the separately deferred local-descent or score-error propositions.

```latex
\subsection{Convergence of Matrix-Wise Aggregation}
\label{sec:fm-convergence}
We analyze the effective update induced by the matrix-wise aggregation rule. For this analysis, $\theta$ includes the LoRA parameters and any jointly trained shared task modules. Let $P^k$ project onto the parameter blocks selected for update in round $k$, as determined before local training. For a common positive round scale $\gamma$, define the actual aggregated direction by $v^k=(\theta^k-\theta^{k+1})/\gamma$. Conditioning on the current model, profiling information, and selected configuration, denoted by $\mathcal H_k$, write
\begin{align}
 b^k&=\mathbb E[v^k\mid\mathcal H_k]-P^k\nabla F(\theta^k),\\
 \xi^k&=v^k-\mathbb E[v^k\mid\mathcal H_k].
\end{align}
Thus $\mathbb E[\xi^k\mid\mathcal H_k]=0$, and the update is
\begin{equation}
 \theta^{k+1}=\theta^k-\gamma\bigl(P^k\nabla F(\theta^k)+b^k+\xi^k\bigr).
\end{equation}
The bias $b^k$ accounts for selective aggregation and the difference between local optimizer updates and the selected global gradient. This representation does not replace the experimental AdamW optimizer with SGD.

\noindent\textbf{Assumptions.}
Assume that $F$ is $\beta$-smooth on the relevant update segments and bounded below by $F_{\inf}$. Suppose the effective update errors satisfy
\begin{equation}
 \mathbb E\|b^k\|^2\le B_{\mathrm{upd}}^2,\qquad
 \mathbb E\|\xi^k\|^2\le S_{\mathrm{upd}}^2.
\end{equation}
We additionally assume effective matrix coverage: for some $0<\alpha_{\mathrm{cov}}\le1$ and $\varepsilon_{\mathrm{cov},k}\ge0$,
\begin{equation}
 \mathbb E\|P^k\nabla F(\theta^k)\|^2
 \ge\alpha_{\mathrm{cov}}\mathbb E\|\nabla F(\theta^k)\|^2
       -\varepsilon_{\mathrm{cov},k}.
\end{equation}
This condition quantifies the global gradient energy captured by the selected blocks.

\begin{theorem}[Expected stationarity]
\label{thm:fm-stationarity}
Under the stated assumptions, for $0<\gamma\le1/\beta$ and $K$ rounds,
\begin{align}
 \frac1K\sum_{k=0}^{K-1}\mathbb E\|\nabla F(\theta^k)\|^2
 \le{}&\frac{2D_0}{\alpha_{\mathrm{cov}}\gamma K}\\
 &+\frac{B_{\mathrm{upd}}^2+\beta\gamma S_{\mathrm{upd}}^2
              +\bar\varepsilon_{\mathrm{cov}}}{\alpha_{\mathrm{cov}}},\nonumber
\end{align}
where $D_0=F(\theta^0)-F_{\inf}$ for a fixed initialization and
$\bar\varepsilon_{\mathrm{cov}}=K^{-1}\sum_k\varepsilon_{\mathrm{cov},k}$.
\end{theorem}
For a fixed horizon, setting $\gamma=c/\sqrt K\le1/\beta$ yields an $O(K^{-1/2})$ optimization and noise term when the error bounds and coverage constant are uniform across the analyzed runs. The residual is governed by effective-update bias and uncovered gradient energy. The result characterizes average stationarity, rather than optimal test accuracy.

The contribution of client selection can be made explicit. Let $n_j=|\mathcal U_j|>0$, $g_{i,j}=\nabla_jF_i(\theta)$, $g_j=N^{-1}\sum_i g_{i,j}$, and $\zeta_j^2=N^{-1}\sum_i\|g_{i,j}-g_j\|^2$.
\begin{lemma}[Matrix-wise selection bias]
\label{lem:fm-selection-bias}
For any updating-client set $\mathcal U_j$,
\begin{equation}
 \left\|\frac1{n_j}\sum_{i\in\mathcal U_j}g_{i,j}-g_j\right\|^2
 \le\left(\frac N{n_j}-1\right)\zeta_j^2.
\end{equation}
\end{lemma}
The bound relates aggregation bias to participation and gradient heterogeneity at each target matrix. Proofs are provided in Appendix~\ref{app:fm-convergence}.
```

Append the following proof section using the manuscript's appendix mechanism; do not overwrite existing appendices. Check two-column line breaks. Do not add a separate theorem claiming that AdamW, clipping, or high local scores automatically establish small bias or positive global coverage.

```latex
\section{Proofs for Matrix-Wise Aggregation}
\label{app:fm-convergence}
\begin{proof}[Proof of Theorem~\ref{thm:fm-stationarity}]
Condition on $\mathcal H_k$ and set $a=P^k\nabla F(\theta^k)$ and
$\bar v=\mathbb E[v^k\mid\mathcal H_k]=a+b^k$.
Because the update is supported on $P^k$, smoothness gives
\begin{align}
 \mathbb E[F(\theta^{k+1})\mid\mathcal H_k]
 \le{}&F(\theta^k)-\gamma\langle a,\bar v\rangle\\
 &+\frac{\beta\gamma^2}{2}
 \left(\|\bar v\|^2+\mathbb E[\|\xi^k\|^2\mid\mathcal H_k]\right).\nonumber
\end{align}
Use $2\langle a,\bar v\rangle=\|a\|^2+\|\bar v\|^2-\|b^k\|^2$ and
$\gamma\le1/\beta$ to discard the nonpositive term
$-\gamma(1-\beta\gamma)\|\bar v\|^2/2$. Taking total expectations yields
\begin{align}
 \mathbb E F(\theta^{k+1})\le{}&\mathbb E F(\theta^k)
 -\frac\gamma2\mathbb E\|P^k\nabla F(\theta^k)\|^2\\
 &+\frac\gamma2B_{\mathrm{upd}}^2
 +\frac{\beta\gamma^2}{2}S_{\mathrm{upd}}^2.\nonumber
\end{align}
Summing over $k$ telescopes the loss terms. The lower bound on $F$ gives
\begin{equation}
 \frac1K\sum_k\mathbb E\|P^k\nabla F(\theta^k)\|^2
 \le\frac{2D_0}{\gamma K}+B_{\mathrm{upd}}^2+\beta\gamma S_{\mathrm{upd}}^2.
\end{equation}
Apply the coverage condition and divide by $\alpha_{\mathrm{cov}}$.
\end{proof}

\begin{proof}[Proof of Lemma~\ref{lem:fm-selection-bias}]
Let $d_i=g_{i,j}-g_j$ and $w_i=\mathbf1\{i\in\mathcal U_j\}/n_j$.
Since $\sum_i d_i=0$, the selection bias equals $\sum_i(w_i-1/N)d_i$.
Cauchy--Schwarz gives
\begin{align}
 \left\|\sum_i(w_i-1/N)d_i\right\|^2
 &\le\sum_i(w_i-1/N)^2\sum_i\|d_i\|^2\\
 &=(1/n_j-1/N)N\zeta_j^2,
\end{align}
which is the claimed bound. For the full effective bias, define the remaining local-update discrepancy as $r=b-s$, with zero selection-bias blocks when no client updates a block. Then $\|b\|^2\le2\|s\|^2+2\|r\|^2$. The latter term includes local drift, optimizer effects, and any local-model mismatch; the selection lemma alone does not bound it.
\end{proof}
```
This is the agreed conditional theorem, not a verified claim that all current experimental runs satisfy its sufficient conditions. Retain the assumptions once in the subsection; do not repeat caveats throughout the paper. Do not infer a last-iterate or parameter-convergence claim. Check that $P^k$ is measurable with respect to $\mathcal H_k$ and that $v^k=P^kv^k$.

## 9. Experiments: preserve existing evidence, add only the agreed analyses

Keep the existing evaluation settings, numeric results, heatmap, budget curves, modeled-time curves, and table of savings unchanged. Do not mix newly reserved proxy-data splits with old full-training-set results as if their protocols were identical.

9.1 In Evaluation Setup, replace ONLY the sentence `Main comparisons share seed 2024, partitions, and resource draws; Fig. 1 uses seeds 2024--2026.` with:
```latex
The main comparisons use seed 2024 with shared partitions and resource draws. The additional scoring and ablation studies report their seed sets and data splits separately.
```
Preserve the exclusion of profiling from historical cumulative costs and the distinction between modeled time and wall-clock time. If new overhead timing is available, report it separately; do not retrospectively change old cost numbers.

9.2 Replace the lead-in `In the first experiment, we compare the best task performance of all methods across 14 evaluation scenarios.` with:
```latex
Figure~[[FIG3]] compares the best observed task metric across 14 evaluation settings.
```
Here replace the complete `Figure~[[FIG3]]` expression with `Fig.~\ref{existing-label}`. Preserve the following numerical comparisons. Replace only their causal closing clause `demonstrating the advantage of client-aware matrix selection over solely adjusting adapter capacity` with `showing the performance of the complete framework under the reported evaluation protocol`.

9.3 Replace the paragraphs beginning `In the second experiment` and `In the third experiment` with:
```latex
The budget--quality trajectories in Fig.~[[FIG4]] characterize the performance obtained as the cumulative matrix-equivalent cost increases. Together with the matched-target comparison in Table~[[TABLE3]], they quantify the resource trade-off of the complete framework.

Figure~[[FIG5]] reports the corresponding trajectories against cumulative modeled latency under the same analytical client profiles. The matched-target results in Table~[[TABLE3]] summarize the modeled-time savings; these values are distinct from end-to-end measured runtime.
```
Map each figure/table token to its existing `\ref` label without leaving duplicate `Fig.` or `Table`. Preserve the existing table and its verified summary values; do not repeat every curve in prose.

9.4 Add subsection `Scoring Reliability`, label `sec:fm-score-study`, after the existing main comparisons. Use this exact text with factual metadata slots:
```latex
We examine whether profiled configuration utility is associated with short-term local improvement. At each selected client and checkpoint, candidate configurations share the same rank, matrix-equivalent budget, and training length and include both score-guided and randomly generated feasible subsets. Each configuration is initialized from the same checkpoint, and improvement is measured as its own pre-training validation loss minus its post-training validation loss on held-out local examples. Spearman correlation is computed separately for each client--checkpoint pair before aggregation. Raw and depth-calibrated scores are evaluated against the same configuration outcomes.
\FMtodo{Insert verified A protocol: partition, checkpoint rounds, clients, configurations, steps, validation split, and seeds.}
\FMtodo{Insert A correlation table/figure and numeric findings; report the aggregation unit and uncertainty.}
```
Do not treat a loss decrease computed from a different model configuration's starting loss as a valid paired improvement. Do not describe correlation as proof of global performance.

9.5 Add subsection `Ablation of Client-Aware Matrix Selection`, label `sec:fm-ablations`:
```latex
We isolate the scoring source, selection granularity, and depth prior using controlled variants of the same training pipeline. Server-Proxy replaces client-specific scores with scores computed on a separate server-held proxy set. Layer-Level retains local assessment but ties together the candidate matrices within each Transformer block. No-Depth removes only the depth calibration. The full method serves as the reference. All variants share the predefined data splits, candidate-client protocol, optimizer settings, rank, resource limits, and training horizon; the selected participants and matrix subsets may differ as outcomes of the allocation procedure.
\FMtodo{Insert verified B metadata and mean/std results for final and best Accuracy, plus actual consumed matrix-equivalent budgets.}
```
Use the agreed SST-2/RoBERTa-base, Dirichlet 1.0, 80-round protocol only if confirmed by the runs. Do not say actual client participation is forced identical: configuration-dependent participation is part of the method. Do not claim Server-Proxy is a reproduction of Fed-HeLLo. Do not relabel one-seed historical results as three-seed means.

For a compact results paragraph, use this neutral template and fill actual differences:
```latex
Relative to Server-Proxy, Layer-Level, and No-Depth, the full method changes final Accuracy by \FMtodo{three signed percentage-point differences}, respectively, with the corresponding run-to-run variation reported in Table~\FMtodo{label}. The actual consumed budgets are \FMtodo{values}. These comparisons separate the effects of scoring source, matrix-level choice, and calibration within the evaluated setting.
```
Do not add new tasks, post-hoc favorable checkpoints, or unapproved significance claims. Leave any interpretation not justified by this fixed template for the author.

## 10. Conclusion and editorial consistency

Replace the current conclusion with:
```latex
FedMATRIX-LoRA studies client-aware target-matrix selection for resource-constrained federated fine-tuning. Local profiling connects the current adapter to each client's data, while resource-feasible allocation coordinates the resulting preferences across clients. Matrix-wise aggregation supports the resulting heterogeneous update patterns. The reported experiments demonstrate the performance and resource trade-offs of the complete framework, and the conditional analysis relates its average stationarity to effective-update bias and matrix coverage.
```
If subsection E was blocked by a genuine aggregation mismatch, remove ONLY the final clause beginning `, and the conditional analysis` and end the sentence after `framework`.

Use `client-aware` or `client-conditioned` rather than `personalized model`: the learned global model remains shared. Preserve `modeled time` for analytical latency. Remove unsupported `first`, `breakthrough`, `globally optimal accuracy`, `guaranteed improvement`, and `all existing methods ignore importance`. Necessary assumptions appear in their mathematical subsection; do not add a defensive list of failures to the Introduction.

## 11. Mandatory mechanical checks and output

- Build the pre-edit canonical source first if possible; record whether pre-existing failures exist. After patching, compile with the project's actual engine/bibliography chain. Fix introduced syntax, missing labels, duplicate environments, and obvious overfull boxes without changing locked prose or numerical content.
- Ensure old Figure 1, its 85.1--92.1 / 91.1 / 92.1 / 92.2 discussion, and its seed sentence are absent ONLY from their old placement-experiment contexts. Do not globally delete matching numbers from unrelated result tables.
- Ensure equations (22)--(27) retain their mathematics despite automatic renumbering; only old (7)--(8) and the duplicate menu display (17)--(21) are removed as specified.
- Verify no dangling reference points to the removed DP lemmas or placement figure. Reconcile Algorithm 1 labels, figure text, section headings, and cited keys.
- Save `rewrite_evidence_map.md` with the canonical source path; new result slots linked to CSV/config/seed files; blocked anchors; compilation status; and remaining `AUTHOR INPUT` markers. Do not append this engineering report to the academic paper.
- If no verified P/A/B result is available, still apply the independent text edits and compile the visibly marked draft. Do not wait, invent results, or start training.
- Output the edited LaTeX files, generated PDF if compilation succeeds, and a unified diff. Final Chinese report: changed sections, unresolved evidence slots, and compilation status only. No long explanation and no unsolicited next experiment plan.
