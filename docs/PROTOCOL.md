# Preregistered Experimental Protocol (LOCKED — Phase 1)

**Title**: *When Do Generation-Free Language Models Become Overconfident? Evaluating Calibration Under Near-OOD Intent Shift*  
**Course**: GIKI FCSE CS 493 — Scientific Communication (Fall 2026 Complex Computing Problem)  
**Group 35**: Muhammad Shabih Ul Hassan Raja (`2023506`), Hamza Saeed Butt (`2023903`)  
**Protocol Version**: `1.0-LOCKED` (Preregistered prior to Phase 2 dataset construction and Phase 3 model training)

---

## 1. Competing Technical Constraints & Research Questions

### 1.1 Complex Computing Problem (CCP) Competing Constraints
Real-world bounded language routers (assistant intent dispatchers, tool-call guardrails, and safety triage gates) must optimize three competing engineering constraints simultaneously:
1. **Inference Latency & Schema Determinism**: Single-query batch-size-1 tail latency ($p_{50}, p_{95}$) and guaranteed $100\%$ output schema validity (eliminating multi-token decoding overhead and malformed label strings).
2. **Edge Memory Envelope**: Training and deployment within a constrained single-GPU budget ($\le 5.5\text{ GB}$ peak VRAM on a $6\text{ GB}$ consumer GPU, portable to a $16\text{ GB}$ Colab/Kaggle T4 without hyperparameter drift).
3. **Calibration & Abstention Safety Under Semantic Shift**: Maintaining trustworthy predictive probabilities and selective abstention rankings when confronted with **Domain-Matched Near-OOD** intents—unsupported user requests that share domain vocabulary and semantics with supported classes.

### 1.2 Preregistered Research Questions (RQ1–RQ3)
- **RQ1 (Calibration Degradation Across Paradigms & Shift Severity)**: How do closed-set proper scoring rules and calibration metrics ($\mathrm{NLL}$, $\mathrm{Brier}$, $\mathrm{AdaECE}$) degrade from In-Distribution ($\mathcal{D}_{\text{ID}}$) to Lexical Shift ($\mathcal{D}_{\text{Lex}}$), and how severely do open-set overconfidence and false-acceptance metrics ($\Delta_{\mathrm{MSP}}$, $\mathrm{SelECE}$, $\mathrm{SelBrier}$, $\mathrm{FPR@95TPR}$) deteriorate under Domain-Matched Near-OOD ($\mathcal{D}_{\text{Near}}$) versus Far-OOD ($\mathcal{D}_{\text{Far}}$) across:
  - **Arm 1**: Discriminative bidirectional encoder (`answerdotai/ModernBERT-base`),
  - **Arm 2**: Generation-free decoder with a fixed linear head (`Qwen/Qwen3.5-0.8B` + LoRA + 120-way linear projection),
  - **Arm 3**: Generation-free System-One typed single-pass token readout (`Qwen/Qwen3.5-0.8B` + LoRA + single-pass logit readout over 120 dedicated single-token label anchors), and
  - **Arm 4**: Backbone-matched autoregressive label generator (`Qwen/Qwen3.5-0.8B` + LoRA in non-thinking greedy decoding mode)?
- **RQ2 (Post-Hoc Recalibration & Scoring-Rule Ablations)**: Does post-hoc Temperature Scaling ($T^*$) fitted strictly on ID validation data preserve calibration under Lexical Shift and Near-OOD shift, and do full-distribution scoring rules—Negative Predictive Shannon Entropy ($-H(\mathbf{p})$) and Negative Helmholtz Free Energy ($-E(x; T)$)—reduce Near-OOD overconfidence relative to Maximum Softmax Probability ($\mathrm{MSP}$)?
- **RQ3 (Calibration vs. Selective Ranking vs. Efficiency Pareto Frontier)**: When absolute probability calibration deteriorates under Near-OOD shift, does confidence ordering for selective abstention ($\mathrm{AURC}$, $\mathrm{E\text{-}AURC}$) remain operational (distinguishing *"bad probabilities"* from *"bad ordering"*), and what is the empirical Pareto trade-off against batch-size-1 $p_{50}/p_{95}$ latency and peak VRAM?

---

## 2. Exact Mathematical Definitions & Canonical LaTeX Notation

All notation defined below is locked and MUST be reused verbatim in `src/eval/`, `src/calibration/`, and `paper/main.tex`.

Let $\mathcal{X}$ denote the space of natural-language utterances and $\mathcal{Y} = \{1, \dots, K\}$ with $K = 120$ denote the closed set of supported in-distribution intents.

### 2.1 Paradigm Readouts & Predictive Confidence
- **Single-Pass Logit Paradigms (Arms 1, 2, and 3)**: A single forward pass produces a raw logit vector $\mathbf{z}(x) = \bigl(z^{(1)}(x), \dots, z^{(K)}(x)\bigr) \in \mathbb{R}^K$—via a linear classification projection in Arms 1–2, or by indexing the final prompt-position vocabulary logits at $K = 120$ dedicated single-token label anchors $\{v_1, \dots, v_K\} \subset \mathcal{V}$ in Arm 3. With temperature $T > 0$ ($T = 1$ for raw uncalibrated outputs), the categorical probability distribution over $\mathcal{Y}$ is:
  $$p_\theta(k \mid x; T) = \frac{\exp\bigl(z^{(k)}(x) / T\bigr)}{\sum_{j=1}^{K} \exp\bigl(z^{(j)}(x) / T\bigr)}, \qquad \hat{y}(x) = \arg\max_{k \in \mathcal{Y}} p_\theta(k \mid x; T), \qquad \hat{c}(x; T) = \max_{k \in \mathcal{Y}} p_\theta(k \mid x; T).$$
- **Matched Autoregressive Paradigm (Arm 4)**: Given structured prompt $\pi(x)$ with thinking disabled (`enable_thinking=False`), greedy decoding generates token sequence $\hat{\mathbf{w}}(x) = (\hat{w}_1, \dots, \hat{w}_L)$ of length $L \ge 1$ (up to EOS). Its length-normalized sequence confidence and schema-validity indicator are:
  $$\hat{c}_{\mathrm{AR}}(x) = \exp\!\left( \frac{1}{L} \sum_{t=1}^{L} \log p_\theta(\hat{w}_t \mid \pi(x), \hat{w}_{<t}) \right) \in (0, 1], \qquad \mathrm{Valid}(x) = \mathbb{I}\bigl[\mathrm{canon}(\hat{\mathbf{w}}(x)) \in \mathcal{L}_{\mathrm{ID}}\bigr].$$
  The schema-validity rate on split $\mathcal{D}$ is $\mathrm{ValidRate}(\mathcal{D}) = \frac{1}{|\mathcal{D}|} \sum_{x \in \mathcal{D}} \mathrm{Valid}(x)$, with malformed-label rate $1 - \mathrm{ValidRate}(\mathcal{D})$. Any malformed prediction ($\mathrm{Valid}(x) = 0$) maps to $\hat{y}(x) = \varnothing$ and is scored strictly as incorrect ($0$ accuracy) rather than filtered out. For post-hoc Temperature Scaling on Arm 4, scalar temperature $T_{\mathrm{AR}}^* > 0$ scales the log-odds $\mathrm{logit}(\hat{c}_{\mathrm{AR}}(x)) / T_{\mathrm{AR}}^*$ fitted strictly via binary cross-entropy on $\mathcal{D}_{\text{ID-Val}}$ top-1 correctness.

### 2.2 Closed-Set Proper Scoring Rules & Calibration (Evaluated Strictly on $\mathcal{D}_{\text{ID-Test}}$ and $\mathcal{D}_{\text{Lex-Test}}$)
For any closed-set evaluation dataset $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^{N}$ where $y_i \in \mathcal{Y}$:

1. **Multiclass Negative Log-Likelihood (Arms 1–3 exact $K$-simplex)**:
   $$\mathrm{NLL}(\mathcal{D}) = -\frac{1}{N} \sum_{i=1}^{N} \log p_\theta(y_i \mid x_i; T).$$
   *(Note: Because Arm 4 does not emit a normalized $K$-simplex over all $120$ classes without $120$ separate teacher-forced passes, closed-set tables report exact $K$-class $\mathrm{NLL}$ and $\mathrm{Brier}$ for Arms 1–3 alongside Top-1 Binary-Correctness $\mathrm{Brier}_{\text{top1}} = \frac{1}{N}\sum_{i=1}^N (\hat{c}_i - \mathbb{I}[\hat{y}_i = y_i])^2$ and $\mathrm{AdaECE}_M$ across all four arms, plus teacher-forced target-sequence token NLL for Arm 4 where informative.)*

2. **Multiclass Brier Score (Arms 1–3)**:
   $$\mathrm{Brier}(\mathcal{D}) = \frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} \Bigl(p_\theta(k \mid x_i; T) - \mathbb{I}[y_i = k]\Bigr)^2 \in [0, 2].$$

3. **Equal-Mass Adaptive Expected Calibration Error ($\mathrm{AdaECE}_M$, $M = 15$ quantile bins; All Arms 1–4)**:
   Partition $\{1, \dots, N\}$ into $M = 15$ equal-mass bins $B_1, \dots, B_M$ ordered by predicted confidence $\hat{c}_i$:
   $$\mathrm{AdaECE}_M(\mathcal{D}) = \sum_{m=1}^{M} \frac{|B_m|}{N} \Bigl| \mathrm{acc}(B_m) - \mathrm{conf}(B_m) \Bigr|,$$
   where $\mathrm{acc}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} \mathbb{I}[\hat{y}_i = y_i]$ and $\mathrm{conf}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} \hat{c}_i$.

### 2.3 Post-Hoc ID-Validation Temperature Scaling ($T^*$)
For Arms 1–3, $T^*$ is fitted strictly on frozen $\mathcal{D}_{\text{ID-Val}}$ (`2,400` ID utterances; zero OOD exposure) via L-BFGS / Brent convex optimization:
$$T^* = \arg\min_{T > 0} \left( -\frac{1}{|\mathcal{D}_{\text{ID-Val}}|} \sum_{(x_i, y_i) \in \mathcal{D}_{\text{ID-Val}}} \log p_\theta(y_i \mid x_i; T) \right).$$

### 2.4 Confidence & OOD Scoring Functions $S(x)$ (Ablation 2)
Oriented such that higher $S(x)$ indicates higher in-distribution certainty:
1. **Maximum Softmax / Sequence Probability ($\mathrm{MSP}$)**: $S_{\mathrm{MSP}}(x) = \hat{c}(x; T)$.
2. **Negative Predictive Shannon Entropy (Arms 1–3)**:
   $$S_{\mathrm{Ent}}(x) = -H\bigl(\mathbf{p}_\theta(x; T)\bigr) = \sum_{k=1}^{K} p_\theta(k \mid x; T) \log p_\theta(k \mid x; T) \in [-\log K, 0].$$
3. **Negative Helmholtz Free Energy (Liu et al., 2020; Arms 1–3)**:
   $$S_{\mathrm{Energy}}(x; T) = -E(x; T) = T \log \sum_{k=1}^{K} \exp\!\bigl(z^{(k)}(x) / T\bigr).$$

### 2.5 Open-Set Shift & Selective Risk–Coverage Metrics (Evaluated on $\mathcal{D}_{\text{ID-Test}} \cup \mathcal{D}_{\text{Near-OOD}}$ and $\mathcal{D}_{\text{ID-Test}} \cup \mathcal{D}_{\text{Far-OOD}}$)
Let $\mathcal{D}_{\text{mix}} = \mathcal{D}_{\text{ID-Test}} \cup \mathcal{D}_{\text{OOD}}$ have total size $N_{\text{mix}} = |\mathcal{D}_{\text{ID-Test}}| + |\mathcal{D}_{\text{OOD}}|$. Define the operational binary correctness indicator $r_i \in \{0, 1\}$ for every query $x_i \in \mathcal{D}_{\text{mix}}$:
$$r_i = \begin{cases} \mathbb{I}[\hat{y}(x_i) = y_i], & \text{if } x_i \in \mathcal{D}_{\text{ID-Test}}, \\ 0, & \text{if } x_i \in \mathcal{D}_{\text{OOD}} \quad (\text{any unrejected OOD query is a deployment error}). \end{cases}$$

1. **OOD Discrimination ($\mathrm{AUROC}$, $\mathrm{AUPR\text{-}OOD}$, $\mathrm{FPR@95TPR}$)**:
   - Let $u(x) = -S(x)$ denote the OOD uncertainty score (higher = more likely OOD) and let $d_i = \mathbb{I}[x_i \in \mathcal{D}_{\text{OOD}}] \in \{0, 1\}$ denote the OOD ground-truth label.
   - $\mathrm{AUROC}$: Area under the ROC curve of $u(x)$ predicting $d_i = 1$ (equivalently $S(x)$ predicting ID).
   - $\mathrm{AUPR\text{-}OOD}$: Area under the Precision–Recall curve with OOD ($d_i = 1$) as the positive class.
   - $\mathrm{FPR@95TPR}$: False-positive acceptance rate on $\mathcal{D}_{\text{OOD}}$ when the score threshold $\tau_{95}$ admits $95\%$ of $\mathcal{D}_{\text{ID-Test}}$ ($\Pr_{x \in \mathcal{D}_{\text{ID}}}[S(x) \ge \tau_{95}] = 0.95$):
     $$\mathrm{FPR@95TPR} = \frac{1}{|\mathcal{D}_{\text{OOD}}|} \sum_{x' \in \mathcal{D}_{\text{OOD}}} \mathbb{I}\bigl[S(x') \ge \tau_{95}\bigr].$$

2. **Mean MSP Gap ($\Delta_{\mathrm{MSP}}$)**:
   $$\Delta_{\mathrm{MSP}} = \frac{1}{|\mathcal{D}_{\text{ID-Test}}|} \sum_{x \in \mathcal{D}_{\text{ID-Test}}} \hat{c}(x) - \frac{1}{|\mathcal{D}_{\text{OOD}}|} \sum_{x' \in \mathcal{D}_{\text{OOD}}} \hat{c}(x').$$

3. **Selective Binary-Correctness Calibration Under Shift ($\mathrm{SelBrier}$ & $\mathrm{SelECE}_M$)**:
   Evaluates whether stated confidence $\hat{c}_i \in [0, 1]$ reflects empirical task correctness $r_i$ across the mixed stream $\mathcal{D}_{\text{mix}}$:
   $$\mathrm{SelBrier}(\mathcal{D}_{\text{mix}}) = \frac{1}{N_{\text{mix}}} \sum_{i=1}^{N_{\text{mix}}} (\hat{c}_i - r_i)^2, \qquad \mathrm{SelECE}_M(\mathcal{D}_{\text{mix}}) = \sum_{m=1}^{M} \frac{|B_m|}{N_{\text{mix}}} \left| \frac{1}{|B_m|} \sum_{i \in B_m} r_i - \frac{1}{|B_m|} \sum_{i \in B_m} \hat{c}_i \right|.$$

4. **Selective Risk–Coverage, $\mathrm{AURC}$, and Excess-AURC ($\mathrm{E\text{-}AURC}$)** (Geifman & El-Yaniv, 2017):
   Sort $\mathcal{D}_{\text{mix}}$ in descending order of confidence score $S(x_{(1)}) \ge S(x_{(2)}) \ge \dots \ge S(x_{(N_{\text{mix}})})$ (breaking ties deterministically by fixed hash). At coverage $k / N_{\text{mix}}$ ($k \in \{1, \dots, N_{\text{mix}}\}$), empirical selective 0–1 risk is $\hat{R}_k = \frac{1}{k} \sum_{j=1}^{k} (1 - r_{(j)})$. Then:
   $$\mathrm{AURC}(\mathcal{D}_{\text{mix}}) = \frac{1}{N_{\text{mix}}} \sum_{k=1}^{N_{\text{mix}}} \hat{R}_k, \qquad \mathrm{E\text{-}AURC}(\mathcal{D}_{\text{mix}}) = \mathrm{AURC}(\mathcal{D}_{\text{mix}}) - \mathrm{AURC}^*(\mathcal{D}_{\text{mix}}),$$
   where $\mathrm{AURC}^*(\mathcal{D}_{\text{mix}})$ is the oracle lower-bound area achieved by an ideal ranking function that ranks all $C = \sum_{i=1}^{N_{\text{mix}}} r_i$ correct ID predictions ahead of all $N_{\text{mix}} - C$ errors and OOD queries:
   $$\mathrm{AURC}^*(\mathcal{D}_{\text{mix}}) = \frac{1}{N_{\text{mix}}} \sum_{k=C+1}^{N_{\text{mix}}} \frac{k - C}{k}.$$
   We additionally report operational point metrics $\mathrm{Risk@80\%Cov}$ and $\mathrm{Cov@5\%Risk}$.

---

## 3. Dataset Construction, Train/Val/Test Hygiene & Statistical Inference

### 3.1 Deterministic `CLINC150-Shift` Partitioning
1. **Domain-Stratified Near-OOD Holdout**: Across all 10 domains of `clinc_oos` (`plus`), sort the 15 intents per domain lexicographically and draw a deterministic permutation with fixed `split_seed = 42`: assign **12 intents/domain (`120` total)** to $\mathcal{Y}_{\text{ID}}$ and **3 intents/domain (`30` total)** to $\mathcal{Y}_{\text{Near-OOD}}$.
2. **Strict Zero-Leakage Rule**:
   - $\mathcal{D}_{\text{ID-Train}}$ (`12,000` samples) and $\mathcal{D}_{\text{ID-Val}}$ (`2,400` samples) contain **zero** Near-OOD utterances, **zero** Far-OOD utterances (the 100 train OOS and 100 val OOS samples in `clinc_oos` are discarded), and **zero** Lexical-Shift perturbations.
   - Early stopping / checkpoint selection and Temperature Scaling ($T^*$) use **only** $\mathcal{D}_{\text{ID-Val}}$. No threshold or temperature parameter is ever tuned on $\mathcal{D}_{\text{Near-OOD}}$ or $\mathcal{D}_{\text{Far-OOD}}$.
3. **Deterministic Lexical-Shift Construction ($\mathcal{D}_{\text{Lex-Test}}$, `3,600` samples)**:
   - One-to-one deterministic transformation of $\mathcal{D}_{\text{ID-Test}}$ applying seeded, intent-preserving surface shifts (conversational prefix/suffix disfluencies, punctuation/case normalization, minor adjacent-key typographical noise, and non-intent-bearing contraction swaps) verified for semantic preservation and surface edit distance $> 0$.

### 3.2 Multi-Seed Variance & Statistical Significance Testing
- **Seeds**: Primary full evaluation runs across `3` preregistered seeds (`[42, 1337, 2026]`), reporting $\text{mean} \pm \text{SD}$ across seeds.
- **Paired Bootstrap Confidence Intervals**: On test splits, compute `1,000` paired non-parametric bootstrap resamples ($95\%$ percentile CIs) preserving instance alignment across all 4 model arms.
- **Hypothesis Tests**:
  - Paired **McNemar's test** on closed-set ID/Lexical top-1 correctness between matched arms.
  - **DeLong's test** (and paired bootstrap difference test $\Delta \mathrm{AUROC}, \Delta \mathrm{AURC}$) for Near-OOD detection and selective risk-coverage comparisons, controlling significance at $\alpha = 0.05$ with Holm–Bonferroni correction across the 3 primary matched-backbone comparisons (Arm 2 vs. Arm 3, Arm 3 vs. Arm 4, Arm 2 vs. Arm 4).

---

## 4. Strict IEEE Report & CS 493 CCP Deliverable Contract

Per `reference_docs/CCP_cs493_F26.pdf`, all deliverables must adhere strictly to the following specification:

### 4.1 Formatting & Structural Contract (Course Notes 1–4 & CLO 2)
- **Note-1 (Team)**: Two-member team (Group 35: M. Shabih Ul Hassan Raja `2023506` & Hamza Saeed Butt `2023903`; within $\le 3$ limit).
- **Note-2 (Single Combined PDF — Main Body + Annexures)**: Compile ONE unified PDF (`paper/main.pdf`) containing:
  1. **Clean Main Research Manuscript** (targeting concise conference length per CLO 2 under required spacing): Abstract, I. Introduction & Competing Constraints, II. Literature Synthesis & Gap Matrix Summary, III. Problem Formulation & Methodology, IV. Experimental Setup & Results (RQ1–RQ3 + Ablations 1–3), V. Limitations, Failure Modes & Conclusion, References.
  2. **Annexures** (placed strictly after References so main body remains free of code/clutter):
     - *Annexure A*: Extended Hyperparameter Configurations, Hardware Telemetry & Reproducibility Commands.
     - *Annexure B*: Complete CLO 1 Literature Synthesis Matrix & Per-Domain Near-OOD Failure Breakdown.
     - *Annexure C*: Key Implementation Excerpts (Readout, Calibration & Gate Verification).
     - *Annexure D*: **Mandatory Rubric B4 AI Disclosure Appendix** (generated directly from `docs/ai_disclosure_log.md`).
- **Note-3 (IEEE Template, `12pt` Font, Double Spacing)**:
  ```latex
  \documentclass[12pt,conference]{IEEEtran}
  \usepackage{setspace}
  \doublespacing
  ```

### 4.2 Rubric Alignment Matrix (Rubrics A–D, Total 40% Course Weight)
- **Rubric A — Live Presentation & Q&A Defense (20% = 15% Instructor + 5% Guest Judge)**:
  - *A1 Problem Framing (20%)*: Competing latency/VRAM/calibration constraints & Near-OOD failure motivation.
  - *A2 Technical Soundness & Claim–Evidence Alignment (25%)*: 4 matched baselines, 3 ablations, programmatic zero-hallucination plots/tables, candid failure analysis.
  - *A3–A5 Visuals, Pacing & Q&A Posture (55%)*: High-contrast vector figures, 10–12 min pacing, evidence-backed Concede & Fix / Clarify with Evidence / Scope the Claim Q&A cards.
- **Rubric B — IEEE LaTeX Research Report (10%)**:
  - *B1 Problem Formulation & Literature Synthesis (25%)*: Section 2 math definitions + `docs/literature_matrix.csv` (CLO 1).
  - *B2 Methodology & Experimental Rigor (35%)*: Zero-leakage `CLINC150-Shift`, matched `Qwen3.5-0.8B` arms, paired bootstrap/DeLong tests.
  - *B3 Document Craft, Notation & Visual Hygiene (20%)*: `IEEEtran` `12pt` double-spaced typography, verbatim math consistency, vector PDF plots with units.
  - *B4 Critical Analysis, Limitations & AI Disclosure (20%)*: Boundary conditions (single benchmark, 0.8B scale, Windows vs. Linux Triton kernel parity) + Annexure D AI Disclosure Appendix.
- **Rubrics C & D — Peer Evaluation & Instructor Assessment of Peer Review (5% + 5%)**:
  - Enforces 2–3 sentence Contribution Summary + strict 3-part critiques (`[Slide # / Section] + [Specific Defect] + [Constructive Remedy]`) for Major (`M1`) and Minor (`m1`) comments with calibrated numeric scores.
