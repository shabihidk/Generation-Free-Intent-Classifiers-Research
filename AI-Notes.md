# AI-Notes: Shared Working Memory & Model Handoff

> **READ FIRST (For Teammates & All AI Models):** This file is the single operational handoff memory for **Group 35** (`Muhammad Shabih Ul Hassan Raja [2023506]` & `Hamza Saeed Butt [2023903]`). Any human contributor or AI assistant (Antigravity, Claude, Codex, Cursor, Gemini, GPT) starting a session MUST read this file alongside `.agents/rules/ccp-research-workflow.md` and `docs/PROTOCOL.md` before running code or editing files, and MUST update this file + `docs/ai_disclosure_log.md` before finishing a phase.

---

## 1. Project Identity & Locked Research Question

- **Course & Deliverable**: GIKI FCSE CS 493 — Scientific Communication (Fall 2026), Complex Computing Problem (CCP, 40% weight; Instructor: Dr. M. Omer Bin Saeed).
- **Team (Group 35)**:
  - Muhammad Shabih Ul Hassan Raja (Reg. No. `2023506`)
  - Hamza Saeed Butt (Reg. No. `2023903`)
- **Repository**: `https://github.com/shabihidk/Generation-Free-Intent-Classifiers-Research`
- **Project Title**: *When Do Generation-Free Language Models Become Overconfident? Evaluating Calibration Under Near-OOD Intent Shift*
- **Locked Core Research Question**:
  How does predictive probability calibration (NLL, Brier score, Adaptive ECE) and selective abstention reliability (AUROC, FPR@95TPR, AURC, E-AURC) degrade across controlled distribution shifts—from In-Distribution (ID) to Lexical Shift, Domain-Matched Near-OOD, and Far-OOD—when comparing generation-free single-pass classifiers (fixed linear head and System-One typed token readout) against a backbone-matched autoregressive label generator (`Qwen/Qwen3.5-0.8B`) and a modern discriminative encoder (`answerdotai/ModernBERT-base`) under single-GPU latency and memory constraints?

---

## 2. Active Non-Negotiable Rules (Read Before Doing Anything)

Mirrors `.agents/rules/ccp-research-workflow.md`:

1. **Zero Hallucination & Zero Hand-Typed Metrics**: Every numeric value in `paper/main.tex` or `presentation/` MUST be auto-generated into `paper/generated/metrics_macros.tex` and `paper/generated/tables/*.tex` from `results/master_metrics.json`. Never type or estimate numbers manually.
2. **Verified Citations Only**: Every entry in `docs/references.bib` MUST pass live HTTP 200 / API title+author verification via `scripts/gate_1.py` (or subsequent gate checks). Never guess arXiv IDs, URLs, or venues.
3. **Strict IEEE CCP Contract (Note-2 & Note-3)**:
   - **Note-2**: Deliver ONE combined PDF containing the main research body followed by Annexures (code excerpts, extended hyperparameter/per-domain tables, and the mandatory Rubric B4 AI Disclosure Appendix go in Annexures, NOT the main body).
   - **Note-3**: Use the IEEE conference LaTeX template (`\documentclass[12pt,conference]{IEEEtran}`) with **`12pt` font** and **double spacing** (`\usepackage{setspace}` + `\doublespacing`).
4. **Mandatory Phase Gates**: Never move from Phase `N` to Phase `N+1` until `python scripts/gate_N.py` exits with code `0` AND a human teammate approves the gate report.
5. **Dual Handoff & Disclosure Sync**: Update BOTH `AI-Notes.md` and `docs/ai_disclosure_log.md` before closing any phase or pushing to GitHub.
6. **No Silent Kernel/LoRA Failures**: Verify LoRA save->reload logit parity before training, and always log active precision (`bf16`/`fp16`/`4bit`) and linear-attention kernel state (`triton`/`flash-linear-attention`/`causal-conv1d` vs. PyTorch fallback) alongside latency benchmarks.

---

## 3. Current Phase Status & Checklist

| Phase | Scope & Deliverable | Status | Owner | Last Verified Gate | Commit Hash |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Workspace Bootstrap, Shared `AI-Notes.md`, Hardware/LoRA Smoke Test, Errata Audit, Verified BibTeX & CLO 1 Matrix, Locked `PROTOCOL.md` | `COMPLETE (Pushed)` | Shabih + AI | `scripts/gate_1.py` (`PASS — EXIT 0`, 2026-12-19) | `32a3e1e` |
| **Phase 1B** | Curated 10-Skill Stack (8 Third-Party + 2 Custom), Cross-Tool `.claude/skills` Mirror, Lean 3-Server MCPs & Token-Efficiency Protocol | `COMPLETE (Pushed)` | Shabih + AI | `scripts/gate_1b.py` (`PASS — EXIT 0`, 2026-12-19) | `5bdf7f5` |
| **Phase 2** | Deterministic `CLINC150-Shift` Builder (120 ID / 30 Near-OOD / 1,000 Far-OOD / 3,600 Lexical-Shift) + Zero-Leakage & Distance Audit | `COMPLETE (Pushed)` | Shabih + AI | `scripts/gate_2.py` (`PASS — EXIT 0`, 2026-12-19) | `49ddf37` |
| **Phase 3** | Model Training & LoRA Fine-Tuning Across All 4 Arms × 3 Seeds (`42, 1337, 2026`), ID-Val Temperature Scaling (`T*`) & Compressed `.npz` Caching | `COMPLETE (Pushed)` | Shabih + AI | `scripts/gate_3.py` (`PASS — EXIT 0`, 2026-12-20) | `b616458` |
| **Phase 4** | Calibration, Post-Hoc Temperature Scaling (`T*`), Scoring Ablations (MSP/Entropy/Energy), Selective Risk-Coverage, Significance Tests & Latency Benchmarking | `COMPLETE (Pushed)` | Shabih + AI | `scripts/gate_4.py` (`PASS — EXIT 0`, 2026-12-20) | `6f244ce` |
| **Phase 5** | Programmatic LaTeX Macro/Table Generation (`paper/generated/`) & Publication-Grade Vector Figures (`results/figures/` -> `paper/figures/`) | `COMPLETE (Pushed)` | Shabih + AI | `scripts/gate_5.py` (`PASS — EXIT 0`, 2026-12-20) | `9dd0cc7` |
| **Phase 6** | IEEE `12pt` Double-Spaced Manuscript (`paper/main.tex` + Annexures A–C incl. Rubric B4 AI Disclosure) & Claim–Evidence Audit | `COMPLETE (Pending Human Sign-Off)` | Shabih + AI | `scripts/gate_6.py` (`PASS — EXIT 0`, 2026-12-20) | `Pending approval` |
| **Phase 7** | 10–12 Min Defense Presentation (`presentation/`), Q&A Contingency Deck, and Rubric C/D Structured Peer-Review Templates (`peer_review/`) | `PENDING` | Shared | `scripts/gate_7.py` | `TBD` |

---

## 4. Locked Experimental Decisions & Rationale

### 4.1 Four Model Arms (`configs/experiment.yaml`)
1. **Arm 1 — Discriminative Encoder Baseline (`modernbert_base`)**: `answerdotai/ModernBERT-base` (~149M params) fine-tuned end-to-end with a 120-way linear classification head. Replaces deprecated/unofficial `ModernBERT-small` from early Assignment 1 notes.
2. **Arm 2 — Generation-Free Fixed Classification Head (`qwen35_fixed_head`)**: `Qwen/Qwen3.5-0.8B` + LoRA + last-token pooled 120-way linear head (`AutoModelForSequenceClassification` / explicit linear projection, `bias=False` or standard head as locked in config), trained with standard cross-entropy over the 120 ID intents.
3. **Arm 3 — Generation-Free Typed Single-Pass Readout / System-One Interface (`qwen35_typed_readout`)**: `Qwen/Qwen3.5-0.8B` + LoRA evaluated via a single forward pass at a structured decision prompt position, reading out logits restricted strictly to 120 dedicated single-token label anchors (`|\mathcal{Y}| = 120`), producing an exact categorical distribution in one pass with 100% schema validity and zero decoding steps.
4. **Arm 4 — Matched Autoregressive Baseline (`qwen35_autogen`)**: Identical `Qwen/Qwen3.5-0.8B` backbone + matched LoRA rank/alpha/target modules in **non-thinking mode** (`enable_thinking=False`), generating the canonical intent label string autoregressively via greedy decoding (`do_sample=False`), extracting length-normalized sequence confidence and recording malformed/out-of-schema generation rates.

*Rationale*: Comparing Arms 2, 3, and 4 on the exact same `Qwen/Qwen3.5-0.8B` pretrained backbone isolates the **inference and readout interface** (fixed linear projection vs. vocabulary-anchored System-One single-pass readout vs. multi-token autoregressive decoding) without confounding parameter count or pretraining corpus (directly addressing Gap B & CLO 1).

### 4.2 Dataset Split Specification (`CLINC150-Shift`)
Built deterministically from `clinc_oos` (`plus` / full 150-intent + 1,200 OOS benchmark, Larson et al., EMNLP-IJCNLP 2019):
- **120 In-Distribution (ID) Intents**: Across all 10 domains (15 intents/domain), deterministically hold out 3 intents per domain as Near-OOD and keep 12 intents per domain as ID (`12 x 10 = 120` ID classes):
  - `ID-Train`: `120 x 100 = 12,000` utterances.
  - `ID-Val`: `120 x 20 = 2,400` utterances (strictly ID-only; used for early stopping and post-hoc Temperature Scaling `T*`—zero OOD leakage).
  - `ID-Test`: `120 x 30 = 3,600` utterances.
- **30 Domain-Matched Near-OOD Intents (`Near-OOD-Test`)**: All utterances from the `3 x 10 = 30` held-out intents belonging to the *same* 10 domains (primary evaluation on the test split: `30 x 30 = 900` test utterances, plus optional full-pool sensitivity check on all `30 x 150 = 4,500` held-out utterances, zero of which ever appear in training or validation).
- **1,000 Official Far-OOD (`Far-OOD-Test`)**: Official `clinc_oos` test out-of-scope split (`1,000` utterances outside the 10 domains; the `100` train OOS and `100` val OOS utterances are **excluded** from training and validation to enforce strict unseen-OOD zero-leakage).
- **3,600 Lexical-Shift ID (`Lexical-ID-Test`)**: Deterministic, label-preserving surface perturbations applied to the `3,600` `ID-Test` utterances (conversational disfluencies/fillers, casing/punctuation stripping, keyboard/ASR character noise, and contraction/synonym surface shifts) preserving intent semantics while shifting surface token statistics.
- **Phase 2 Verified Audit Telemetry (`data/dataset_audit.json`, `scripts/gate_2.py` PASS — EXIT 0)**:
  - *Exact Split Counts*: `train_id=12,000`, `val_id=2,400`, `test_id=3,600`, `test_lexical_shift=3,600`, `test_near_ood=900`, `test_far_ood=1,000` (exact `12` ID + `3` Near-OOD intents across all `10` official domains from `data/raw/domains.json`; `seed=42`).
  - *Leakage Audit*: Detected `38` upstream CLINC150 cross-split normalized text duplicates (including `2` upstream cross-intent label collisions: `"turn up your volume"` and `"where did you grow up"`). Resolved deterministically via `51` within-intent swaps consolidating duplicate groups strictly into `train_id`, yielding **`0` post-resolution normalized overlap** across all split pairs (both punctuation-strip and punctuation-space normalization).
  - *Near-OOD vs. Far-OOD Embedding Distance (`sentence-transformers/all-MiniLM-L6-v2` max cosine sim to 120 `train_id` centroids)*: ID-Test **`0.6949 ± 0.1336`** > Near-OOD **`0.5187 ± 0.1284`** > Far-OOD **`0.3369 ± 0.1168`**; one-sided Mann-Whitney U **`p = 3.383e-153`** (`<< 0.01`) and one-sided Welch's `t = 32.1503` (**`p = 2.182e-180`**).
  - *Lexical-Shift Integrity*: `mean_cos = 0.9320 ± 0.0396`, `min_cos = 0.8511` (`100.0% >= 0.85`), `raw_mod_rate = 100.0%`, `norm_mod_rate = 99.19%`; stratified 50-row human spot-check exported to `data/lexical_audit_50.csv`.

### 4.3 Three Locked Ablations
- **Ablation 1 (Post-Hoc Recalibration)**: Raw uncalibrated probabilities vs. ID-Validation Temperature Scaling (`T*` fitted strictly by minimizing NLL on `ID-Val`). Tests whether ID recalibration transfers or collapses under Lexical Shift and Near-OOD.
- **Ablation 2 (Confidence / OOD Scoring Rule)**: Maximum Softmax Probability (`MSP`) vs. Negative Predictive Shannon Entropy (`-H(p)`) vs. Negative Free Energy Score (`-E(x; T)` across Arms 1–3 where full 120-logit vectors exist).
- **Ablation 3 (Matched-Backbone Readout Interface)**: Fixed Linear Head (Arm 2) vs. System-One Typed Single-Pass Token Readout (Arm 3) vs. Autoregressive Label Generation (Arm 4) on identical `Qwen/Qwen3.5-0.8B` + LoRA budgets.

### 4.4 Metric Split Across Regimes (Avoiding Mathematical Undefinedness)
- **Closed-Set Multiclass Calibration** (`Multiclass NLL`, `Multiclass Brier`, `15-bin Equal-Mass Adaptive ECE`, `Top-1 Accuracy`, `Macro-F1`): Computed strictly on **`ID-Test`** and **`Lexical-ID-Test`**, where true labels $y \in \{1, \dots, 120\}$ exist (`Multiclass NLL` is mathematically undefined on OOD inputs with $y \notin \mathcal{Y}$).
- **Open-Set Shift & Selective Abstention** (`AUROC`, `AUPR-OOD`, `FPR@95TPR`, `Mean MSP Gap`, `Selective Binary-Correctness ECE & Brier` where any OOD sample is treated as incorrect if accepted, `AURC`, `E-AURC`, `Risk@80%Coverage`, `Coverage@5%Risk`): Computed on mixed deployment pools **`ID-Test + Near-OOD-Test`** and **`ID-Test + Far-OOD-Test`**.

---

## 5. Hardware Profiles & Kernel Findings

- **Primary Local Workstation (`configs/hw_local_6gb.yaml`)**:
  - Detected GPU: `NVIDIA GeForce RTX 4050 Laptop GPU` (`6141 MiB` total VRAM, Ada Lovelace CC 8.9, native BF16 hardware support, Windows WDDM).
  - Target ceiling: Peak PyTorch allocated/reserved VRAM `<= 5.5 GB` via gradient checkpointing, micro-batching (`4` for Qwen3.5, `16` for ModernBERT) + gradient accumulation to effective batch size `32`, `max_seq_len = 64` (covers 100% of CLINC150 utterances cleanly; Arm 4 prompt+label capped at `96`), and automatic 4-bit NF4 QLoRA fallback (`use_4bit: auto`) if BF16 exceeds `5.5 GB`.
- **Portable Cloud Profile (`configs/hw_t4_16gb.yaml`)**:
  - Target GPU: Colab / Kaggle `NVIDIA Tesla T4` (`16 GB` VRAM, Turing CC 7.5, FP16 native).
  - Preserves identical effective batch size (`32`), learning rates, weight decay, epochs, and LoRA rank/alpha (`r=16, alpha=32`) for mathematical comparability, while allowing larger micro-batches and Linux Triton kernel execution.
- **Phase 1 Measured Smoke-Test Telemetry (`scripts/gate_1.py` -> `results/env_report.json`)**:
  - *Status*: `VERIFIED (gate_1.py PASS)` on `NVIDIA GeForce RTX 4050 Laptop GPU` (`6140.5 MiB` total VRAM, `bf16`, PyTorch `2.14.1+cu130`, transformers `5.27.1`, peft `0.22.0`).
  - `ModernBERT-base` (8-sample fwd+bwd peak VRAM, `seq_len=64`): **`606.13 MiB` (`0.592 GiB`) allocated** / `624.0 MiB` (`0.609 GiB`) reserved (`<= 5.5 GiB` PASS).
  - `Qwen3.5-0.8B` mode & 8-sample fwd+bwd+LoRA peak VRAM: **`bf16_lora`** (`fallback_to_4bit=False`), **`1903.57 MiB` (`1.859 GiB`) allocated** / `2094.0 MiB` (`2.045 GiB`) reserved (`<= 5.5 GiB` PASS).
  - `Qwen3.5-0.8B` cross-process non-zero LoRA save->reload max abs logit diff: **`0.000e+00`** (tolerance `< 1e-04`, active LoRA delta `1.612e+01`; target modules: `['down_proj', 'gate_proj', 'in_proj_a', 'in_proj_b', 'in_proj_qkv', 'in_proj_z', 'k_proj', 'o_proj', 'out_proj', 'q_proj', 'up_proj', 'v_proj']`).
  - Fast Linear-Attention Kernels (`triton` / `flash-linear-attention` / `causal-conv1d`): `triton=False, flash-linear-attention=False, causal-conv1d=False`.
  - Recommended Latency Benchmark Target: **`hw_t4_16gb (Colab/Kaggle Linux T4 unified single-GPU latency profiling; local Windows uses PyTorch fallback for Qwen3.5 Gated DeltaNet)`**.

- **Phase 3 Verified Training, Calibration & Caching Telemetry (`results/phase3_summary.json`, `scripts/gate_3.py --seeds 42 1337 2026` PASS — EXIT 0)**:
  - *Execution*: All `12` isolated subprocess runs (`4` arms × `3` seeds: `42, 1337, 2026`) completed on local `RTX 4050 6 GB` (`bf16`, `effective_batch_size=32`, `epochs=5`; Qwen3.5 arms run with `--qwen-micro-batch 8`, `grad_accum=4`, `r=16, alpha=32`, exact 12 target modules, `fallback_to_4bit=False`, `30s` thermal cooldown). All `12` runs achieved exact **`0.0` save→reload logit parity** (`< 1e-4`), zero NaN/Inf, and `peak_vram_gib <= 2.90 GiB` (`<= 5.5 GiB`). Total `results/predictions/` size: **`23.1 MB`** (`12` compressed `.npz` + `12` `_meta.json` + `arm3_anchor_map.json`).
  - `arm1_modernbert`: `val_acc = 0.9724 ± 0.0023`, `val_nll = 0.1238 → 0.1187`, `T* = 1.1975 ± 0.0382`, `peak_vram = 2.899 GiB`, `total_train = 1927.2 s`.
  - `arm2_qwen_head`: `val_acc = 0.9789 ± 0.0002`, `val_nll = 0.1548 → 0.1162`, `T* = 1.7149 ± 0.0307`, `peak_vram = 1.763 GiB`, `total_train = 14875.6 s`.
  - `arm3_qwen_typed`: `val_acc = 0.9785 ± 0.0024`, `val_nll = 0.1459 → 0.1131`, `T* = 1.6407 ± 0.0296`, `peak_vram = 1.761 GiB`, `total_train = 14731.5 s`.
  - `arm4_qwen_ar`: `val_acc = 0.9765 ± 0.0035`, `val_schema_valid = 0.9971`, `val_bce = 0.0835 → 0.0641`, `T* = 1.7262 ± 0.0281`, `peak_vram = 2.482 GiB`, `total_train = 15227.5 s`.

- **Phase 4 Verified Calibration, Ablation, Significance & Latency Telemetry (`results/phase4_summary.json`, `scripts/gate_4.py` PASS — EXIT 0)** (`raw -> T*-calibrated`, 3-seed means):
  - `arm1_modernbert`: ID acc `0.9682+/-0.0006`, Lex acc `0.9627+/-0.0042`, ID AdaECE `0.0117 -> 0.005`, Near-OOD AUROC `0.9226 -> 0.9241`, AURC `0.0441 -> 0.044`, Shift ECE `0.1563 -> 0.1371`, Far-OOD AUROC `0.9725 -> 0.9749`, schema-valid (ID) `1.0`, p50/p95 `23.1 / 43.9 ms` (p50 of the 3 passes: `23.2/23.1/21.7`), peak VRAM `0.589 GiB`.
  - `arm2_qwen_head`: ID acc `0.9718+/-0.0008`, Lex acc `0.9665+/-0.0022`, ID AdaECE `0.0189 -> 0.005`, Near-OOD AUROC `0.9328 -> 0.9322`, AURC `0.0413 -> 0.0419`, Shift ECE `0.1797 -> 0.135`, Far-OOD AUROC `0.972 -> 0.976`, schema-valid (ID) `1.0`, p50/p95 `111.1 / 171.9 ms` (p50 of the 3 passes: `88.8/111.1/111.2`), peak VRAM `1.484 GiB`.
  - `arm3_qwen_typed`: ID acc `0.9707+/-0.0020`, Lex acc `0.9674+/-0.0008`, ID AdaECE `0.0169 -> 0.0061`, Near-OOD AUROC `0.9382 -> 0.9431`, AURC `0.0393 -> 0.0383`, Shift ECE `0.1775 -> 0.1346`, Far-OOD AUROC `0.9593 -> 0.9666`, schema-valid (ID) `1.0`, p50/p95 `115.3 / 187.9 ms` (p50 of the 3 passes: `88.7/120.2/115.3`), peak VRAM `1.484 GiB`.
  - `arm4_qwen_ar`: ID acc `0.9700+/-0.0049`, Lex acc `0.9677+/-0.0048`, ID AdaECE `0.0245 -> 0.0177`, Near-OOD AUROC `0.9446 -> 0.9446`, AURC `0.0393 -> 0.0393`, Shift ECE `0.1956 -> 0.1713`, Far-OOD AUROC `0.9727 -> 0.9727`, schema-valid (ID) `0.998`, p50/p95 `332.8 / 603.6 ms` (p50 of the 3 passes: `313.5/352.2/332.8`), peak VRAM `1.507 GiB`.
  - *Arm 4 schema validity falls under shift*: `0.8304` on Near-OOD and `0.5240` on Far-OOD.
  - *Headline Near-OOD tests* (utterance-clustered, Holm over 6 pairs, delta = first arm minus second):
    - Arm 3 vs Arm 2 — raw: AUROC `+0.0054` (`p_holm=0.07`, n.s.), AURC `-0.0021` (`p_holm=0.042`), Shift ECE `-0.0022` (`p_holm=0.24`, n.s.); cal: AUROC `+0.0110` (`p_holm=0.00043`), AURC `-0.0036` (`p_holm=0.012`), Shift ECE `-0.0005` (`p_holm=0.79`, n.s.).
    - Arm 3 vs Arm 1 — raw: AUROC `+0.0158` (`p_holm=0.00024`), AURC `-0.0049` (`p_holm=0.016`), Shift ECE `+0.0212` (`p_holm=0.012`); cal: AUROC `+0.0186` (`p_holm=3.3e-06`), AURC `-0.0054` (`p_holm=0.012`), Shift ECE `-0.0026` (`p_holm=0.65`, n.s.).
    - Arm 3 vs Arm 4 — raw: AUROC `-0.0065` (`p_holm=0.06`, n.s.), AURC `-0.0001` (`p_holm=0.94`, n.s.), Shift ECE `-0.0181` (`p_holm=0.012`); cal: AUROC `-0.0018` (`p_holm=0.53`, n.s.), AURC `-0.0009` (`p_holm=0.34`, n.s.), Shift ECE `-0.0368` (`p_holm=0.012`).
  - *Latency `hardware_tag`*: **`local_rtx4050_6gb_windows_pytorch_fallback`** (`NVIDIA GeForce RTX 4050 Laptop GPU`, `bf16`, batch 1, 20 warmup / 200 measured, 3 rotated passes, headline = median-p50 pass). No fused kernel was active. Never quote these Qwen3.5 timings without this tag.
  - `scripts/colab_t4_latency_benchmark.py` + `docs/t4_latency_instructions.md` are ready for optional T4 fused-kernel numbers (**not yet run on a T4**; needs the gitignored `checkpoints/*_seed42/` uploaded).

- **Phase 5 Verified Error-Analysis & Paper-Asset Telemetry (`results/phase5_summary.json`, `scripts/gate_5.py` PASS — EXIT 0)**:
  - *Assets*: `699` macros in `paper/generated/metrics_macros.tex` (prefix `\Res`, each with its JSON source in a trailing comment), `6` caption macros in `paper/generated/figure_captions.tex`, `5` tables, `6` vector PDFs (`440.6 KB`) in `results/figures/` and `paper/figures/`, plus PNG previews. Regeneration is byte-identical.
  - *Arm 4 invalid outputs*: Near-OOD `17.0%` of queries (`458` over 3 seeds): `40.6%` exact held-out intent names (`176` of `187` match their own query), `59.4%` invented names. Far-OOD `47.6%` (`1428`): `99.8%` invented names. Abstention-like text: `0`. Truncated: `0`.
  - *Held-out `no` predicted as `yes`*: `96.7% / 94.4% / 83.3% / 70.0%` of rows for Arms 1–4, so this is **not** an Arm 2-only failure. Only Arm 2 seed 42 drops below 0.50 AUROC; Arm 1 is weak on all seeds (raw `0.756 / 0.711 / 0.601`).
  - *Arm 3 vs Arm 2 (calibrated MSP AUROC, clustered DeLong)*: Near-OOD `+0.0110` (`p_holm=0.00029`) but Far-OOD `-0.0095` (`p_holm=2.2e-06`). Report both directions.
  - *Worst domain per arm (calibrated FPR@95TPR)*: arm1_modernbert `meta` (`0.66`), arm2_qwen_head `home` (`0.59`), arm3_qwen_typed `home` (`0.51`), arm4_qwen_ar `home` (`0.41`). `meta` is outlined in Fig. 4 because of the `no` case, not because it is the worst domain for every arm.

- **Phase 6 Verified Manuscript Telemetry (`results/phase6_summary.json`, `results/claim_evidence_audit.json`, `scripts/gate_6.py` PASS — EXIT 0)**:
  - *Manuscript*: `paper/main.tex`, `220` words in the abstract, `3765` in the main body, `671` in the annexures (floats excluded). `208` macro calls (`170` distinct), `19` of `20` references cited (`localllama2026typed` is not cited), `6` generated tables, `6` figures.
  - *Compile state*: **`latex_compiled: false`** and no page count. No LaTeX compiler is installed, so all LaTeX checks are static. The first real compile happens on Overleaf (`paper/OVERLEAF_BUILD.md`).
  - *Claim audit*: `28` claims, each recomputed from the results JSON and matched in the rendered text; `0` unregistered typed numbers. The gate rejected `13` of `13` deliberately corrupted copies.
  - *New files*: `src/viz/generate_annex_table.py` -> `paper/generated/tables/tab6_annex_per_domain.tex`; `paper/references.bib` is a byte copy of `docs/references.bib` (edit only the `docs/` file, then copy; the gate compares them). `python scripts/gate_6.py --print-text` prints the manuscript as plain text for proofreading.

---

## 6. Known Errata & Pitfalls Already Caught

Full details logged in `docs/errata_log.md`:
1. **Larson et al. (2019) Table 2 Metric Conflation Fixed**: Group 35's earlier slide deck paired `96.9%` in-scope accuracy (`oos-train` Full BERT, whose actual OOS recall is `40.3%`) with `52.3%` OOS recall (`oos-threshold` Full BERT, whose actual in-scope accuracy is `96.2%`). Corrected across all project docs (`oos-train` `OOS+` BERT is `96.7%` ID / `59.2%` OOS recall).
2. **`OOS+` Training Count Corrected**: In Larson et al. (2019), `Full` (`oos-train`) already contains `100` OOS training examples and `OOS+` contains `250` *total* OOS training examples (`+150` extra over `Full`, NOT `+250` extra over `Full`).
3. **Assignment 1 Bibliography & Truncated URL Fixed**: Fixed citation bracket typos (`[[1]`, `10]`) and truncated Guo et al. (2017) URL (`.../v70/guo17a.ht` -> `https://proceedings.mlr.press/v70/guo17a.html`).
4. **Unofficial `ModernBERT-small` Replaced**: Replaced non-canonical `ModernBERT-small` reference with the official `answerdotai/ModernBERT-base` (Warner et al., 2024, `arXiv:2412.13663`), which fits comfortably in `< 1.5 GB` VRAM.
5. **Windows WDDM & `Qwen3.5-0.8B` Hybrid DeltaNet Kernel Pitfall**: `Qwen/Qwen3.5-0.8B` uses hybrid Gated DeltaNet + Gated Attention layers. On Windows without Linux `triton`/`flash-linear-attention`/`causal-conv1d`, `transformers` falls back to pure PyTorch recurrent/chunked execution—mathematically identical for logits/calibration, but slower for wall-clock latency. If local fast kernels are inactive, wall-clock latency comparisons in Phase 4 should either run on Linux T4 (`hw_t4_16gb.yaml` with `unified_latency_profile: true`) or explicitly report kernel fallback state.
6. **Windows Store `python.exe` Stub & CUDA Wheel Pitfall**: On the local Windows machine, the Microsoft Store `WindowsApps\python.exe` alias throws OS error 1920, and default PyPI serves CPU-only `torch`; always use `.venv\Scripts\python.exe` and install CUDA PyTorch from `--index-url https://download.pytorch.org/whl/cu130` (`torch==2.14.1+cu130`).
7. **`transformers 5.x` Hub Kernels (`use_kernels=False` on Windows)**: In `transformers==5.27.1`, `AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B")` attempts by default to fetch remote Hub kernel `kernels-community/fla`. Pass `use_kernels=False` whenever `triton` / `fla` are absent so offline and Windows runs load cleanly in 1.2s without remote trust-check exceptions.
8. **16 GB System RAM Windows Virtual Commit Isolation (`os error 1455`)**: Loading multiple large checkpoints sequentially inside a single Python process on 16 GB RAM Windows (with `safetensors` `pread` buffers + CUDA context commit charge) can hit `OSError 1455` (paging file commit limit). Always execute each GPU model arm / training seed in its own isolated Python subprocess (`subprocess.run([sys.executable, ...])`), which releases 100% of Windows commit charge and CUDA memory between runs.
9. **`datasets==5.2.0` Namespace Requirement & Upstream CLINC150 Duplicates**: In `datasets>=5.x` / newer `huggingface_hub`, loading bare `'clinc_oos'` fails with `HfUriError`; `src/data/build_clinc150_shift.py` resolves `'clinc_oos'` -> `'clinc/clinc_oos'` and uses official `data/raw/domains.json` (`clinc/oos-eval`). Upstream CLINC150 `plus` also contains `38` cross-split normalized duplicate utterances (including `2` upstream cross-intent label collisions); `build_clinc150_shift.py` resolves all of them via deterministic within-intent consolidation into `train_id` (`51` eval rows swapped -> `0` cross-split overlap).
10. **Phase 3 Offline `ModernBERT` `use_kernels=False` & Qwen3.5 `chunk_size=64` Batching**: In `transformers==5.27.1`, `ModernBERT-base` also triggers an online trust check for `kernels-community/rotary` unless `use_kernels=False` is passed offline (fixed in `src/models/arm1_modernbert.py`). For `Qwen/Qwen3.5-0.8B` Windows PyTorch fallback, `chunk_gated_delta_rule` internally pads sequences `<= 64` to 1 chunk (`chunk_size=64`) and is dispatch-bound at `micro_batch=4`; using `micro_batch=8, grad_accum=4` (`effective_batch_size=32` preserved) doubles throughput while keeping peak allocated VRAM `<= 2.48 GiB`, whereas `eval_batch_size=16` avoids Windows WDDM paging during Arm 4 `generate(output_scores=True)`.
11. **Pooled 3-Seed Tests Are Anti-Conservative**: the 3 seeds score the same utterances, so `pooled_3N` (3 x N rows as independent) overstates significance. `results/stat_tests.json` also holds `pooled_clustered` (clustered by utterance); `10` of `108` pooled bootstrap cells change significance after 6-pair Holm correction. Prefer `pooled_clustered` for claims in the paper.
12. **Laptop Latency Noise**: GPU clocks drift during dispatch-bound Qwen3.5 calls, so one 200-call pass is not stable. `src/eval/profile_latency.py` runs 3 rotated passes and reports the median-p50 pass. The Arm 2 and Arm 3 passes overlap, so do not claim a latency difference between them.
13. **Fused Kernels Bind at Import**: transformers `5.27.1` uses locally installed `fla` / `causal_conv1d` even with `use_kernels=False`. Check `fast_kernels_bound_qwen35` in the latency JSON, not only whether the package is installed.
14. **Locked YAML vs. Executed Values**: `configs/experiment.yaml` says Arm 4 `max_new_tokens: 12`, but Phases 3–4 ran `16`; the longest generated sequence on any split, including `val_id`, is `8` tokens, so no output was affected. `configs/hw_t4_16gb.yaml` says 30/300 latency iterations, but the T4 runner uses 20/200 to match the local run. Both are recorded in `master_metrics.json["protocol_deviations"]`.
15. **One Single-Intent AUROC Below 0.50 Is Real**: in the per-intent top-5 failure list, one 30-row Near-OOD intent for Arm 2 (seed 42) ranks above ID data. Gate 4 reports it as a finding; all pool-level and domain-level AUROCs are above 0.50.
16. **Shift ECE Depends on the OOD Share**: every OOD row counts as an error, so Near-OOD Shift ECE is roughly the OOD share of the pool (`20%`) times the mean OOD confidence, plus a small ID term (Arm 4: `0.20 x 0.805 = 0.161` of the measured `0.171`). Compare arms with it, but do not present its size as a universal constant.
17. **Exact Held-Out Names Are Not Proof of Generalization**: CLINC150 is public, so Arm 4 may have seen the label names in pretraining. State this limitation next to the taxonomy result.
18. **LaTeX Is Only Statically Checked**: no LaTeX compiler is installed locally, so neither the Phase 5 assets nor `paper/main.tex` has been compiled yet. Do the first real compile on Overleaf (`paper/OVERLEAF_BUILD.md`).
19. **Binary Figures in Git**: `.gitattributes` marks `*.pdf` and `*.png` as binary, because `core.autocrlf` could corrupt a PDF that Git mistakes for text.

20. **`40.6%` Is a Seed Mean, Not `187/458`**: the pooled share is `40.8%`. The paper gives the counts and calls `40.6%` a mean over seeds. Do the same on slides.
21. **Holm Family Changes One Result**: Arm 3 vs Arm 4 on calibrated Far-OOD AUROC (`-0.0062`) has `p_holm=0.029` in the preregistered 3-pair family but `0.059` over 6 pairs. Call it borderline.
22. **Worst Domain Depends on the Metric and Variant**: `home` is the worst domain for Arms 2–4 only by *calibrated* FPR@95TPR. Raw FPR@95TPR gives `meta` for Arm 3, and calibrated AUROC gives `banking` for Arm 3.
23. **Shift ECE Identity**: nearly all bins are overconfident, so Shift ECE = `(1 - share) * ID gap + share * mean OOD confidence` to within `0.0005` (3-seed means). Mean OOD confidence is the prevalence-free number to quote.
24. **Annexure Layout Differs From `PROTOCOL.md` Section 4.1**: the protocol lists Annexures A–D with the full literature matrix and code excerpts. The Phase 6 specification asked for A–C, so the paper points to `docs/literature_matrix.csv` and to the code instead of printing them. Decide whether the rubric needs them in the PDF.
25. **Methods Without a Primary Citation**: the verified bibliography has no entry for the MSP baseline, AURC/E-AURC, DeLong, McNemar, Holm–Bonferroni or adaptive ECE. The paper names them without a citation. `docs/PROTOCOL.md` credits AURC to Geifman & El-Yaniv (2017); the paper cites that work only for the reject option and the risk–coverage trade-off. New entries must first pass live verification (`scripts/gate_1.py`).

---

## 7. Next Action for Teammate / Next Agent Session

1. **Phase 6 Complete — Pending Human Sign-Off**: `scripts/gate_6.py` passed (`EXIT 0`). Before approval: (a) compile once on Overleaf (`paper/OVERLEAF_BUILD.md`) and record the page count, (b) read the paper in full, (c) update the Phase 6 row of the AI table in Annexure C and the log entry in `docs/ai_disclosure_log.md`. Then commit. Rerun Gate 6 after every edit to `paper/main.tex`.
2. **Phase 7 (Next Active Phase — Start in a Fresh Session)**: defense slides (`presentation/`), Q&A deck and Rubric C/D peer-review templates (`peer_review/`), then `scripts/gate_7.py`. Per the MCP Toggle Table keep `arxiv` and `huggingface` **OFF**. Reuse `paper/generated/` and `results/figures/`, and keep every caveat listed in `results/claim_evidence_audit.json`.
3. **Optional before the final latency table**: run the T4 benchmark (`docs/t4_latency_instructions.md`). Until then, every latency claim must carry `local_rtx4050_6gb_windows_pytorch_fallback`.

---

## Shared Skills, MCPs & Token-Efficiency Protocol (Antigravity + Claude Code)

### 1. Approved 10-Skill Stack (Single Source of Truth: `.agents/skills/`)
Only these **10 curated skills** (8 third-party + 2 custom) are permitted in `.agents/skills/` (no bloated 100+ skill packs):

| # | Skill Folder | Origin / Commit | Active Phases | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `literature-review` | `K-Dense-AI/scientific-agent-skills@157fc7b` | Phases 1, 6 | Systematic literature synthesis & verified bibliography support |
| 2 | `peft` | `Orchestra-Research/AI-Research-SKILLs@773a529` | Phase 3 | LoRA/QLoRA fine-tuning best practices & hybrid-model debugging |
| 3 | `systematic-debugging` | `obra/superpowers@522986d` | Phases 2–5 | Root-cause-first debugging before patching code/training bugs |
| 4 | `verification-before-completion` | `obra/superpowers@522986d` | Phases 1–7 | Mandatory fresh command evidence before claiming pass/complete |
| 5 | `scientific-visualization` | `K-Dense-AI/scientific-agent-skills@157fc7b` | Phase 5 | Publication-grade, colorblind-safe vector plots with units |
| 6 | `scientific-writing` | `K-Dense-AI/scientific-agent-skills@157fc7b` | Phase 6 | Evidence-bounded academic prose & LaTeX reporting hygiene |
| 7 | `peer-review` | `K-Dense-AI/scientific-agent-skills@157fc7b` | Phases 6–7 | Structured claim-evidence critique aligned with Rubrics C & D |
| 8 | `scientific-slides` | `K-Dense-AI/scientific-agent-skills@157fc7b` | Phase 7 | High-contrast 10–12 min defense deck & visual hierarchy |
| 9 | `ccp-claim-evidence-audit` | Project-local custom (`<120` lines) | Phases 4–7 | Enforces Note-2/Note-3 IEEE `12pt` double-spaced PDF, zero hand-typed metrics, Rubrics A2/B2 |
| 10 | `phase-handoff` | Project-local custom (`<120` lines) | End of every phase | Standardizes gate check, `AI-Notes.md` + `docs/ai_disclosure_log.md` sync, git hygiene & human stop |

- **One-Command Teammate Setup for Claude Code**: After `git clone` or `git pull`, run:
  ```bash
  python scripts/sync_skills.py
  ```
  This creates a Windows directory junction (`mklink /J`) or POSIX relative symlink (`.claude/skills -> ../.agents/skills`) so Antigravity and Claude Code share identical skills (`.claude/skills` is gitignored).

### 2. Lean Cross-Tool MCP Architecture (3 Core + 1 Optional)
Configured identically (with tool-specific JSON schemas, zero hardcoded secrets) in `.agents/mcp_config.json` (Antigravity) and `.mcp.json` (Claude Code `--scope project`):
- **`context7`** (HTTP: `https://mcp.context7.com/mcp`; stdio fallback: `npx -y @upstash/context7-mcp`): Version-aware docs for `transformers`, `peft`, `bitsandbytes`, and `torch`.
- **`arxiv`** (Local stdio: `uvx arxiv-mcp-server --storage-path ./.arxiv-cache`): Bounded abstract snippets, verified BibTeX, and LaTeX section reading (`.arxiv-cache/` is gitignored).
- **`huggingface`** (HTTP: `https://huggingface.co/mcp?login&bouquet=files`): Read-only Hub search, model/dataset files, papers, and docs.
- **Optional 4th MCP — `serena` (Phases 3–4 only; NOT enabled by default)**:
  `uvx --from serena-agent serena start-mcp-server --project-from-cwd` (LSP symbol navigation once `src/` grows).
- **Antigravity Setup Note**: After trusting this workspace, run `/mcp` in Antigravity to verify `.agents/mcp_config.json` loaded. If your Antigravity build only reads global `~/.gemini/config/mcp_config.json`, copy the 3 server entries from `.agents/mcp_config.json` into `~/.gemini/config/mcp_config.json`.
- **Native CLI Rule**: Do NOT install GitHub MCP or filesystem MCP; use native `git` CLI and built-in workspace tools.

### 3. Phase-Based MCP Toggle Table (Avoid Idle Schema Token Overhead)

| Active Phase(s) | `arxiv` | `huggingface` | `context7` | Optional `serena` | Rationale |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Phases 1 & 6** (Literature & Manuscript) | **ON** | **ON** | ON when checking APIs | OFF | Citation/paper lookup & dataset/model card verification |
| **Phases 2–4** (Data, Training & Eval) | **OFF** | **ON** | **ON** | Optional ON (Phases 3–4) | Live HF/PyTorch/PEFT API docs; no paper search overhead |
| **Phases 5 & 7** (Plots & Defense Slides) | **OFF** | **OFF** | OFF (unless plotting API check) | OFF | Plots & slides read strictly from local `results/master_metrics.json` |

### 4. Five Mandatory Token-Efficiency Rules (Zero Quality Loss)
1. **Fresh Session Per Phase**: Start a new chat session for each phase; read ONLY `AI-Notes.md`, `docs/PROTOCOL.md`, and the target phase's files.
2. **No Verbose ML Stdout**: Always run training/eval commands with `TQDM_DISABLE=1` and `HF_HUB_DISABLE_PROGRESS_BARS=1`. Redirect full logs to `logs/` and inspect only compact JSON summaries or the last 40 lines (`Get-Content -Tail 40` / `tail -n 40`) on failure.
3. **Never Read Raw Data Into Context**: Inspect `data/*.jsonl`, large `.csv`, or `.npz` files exclusively through small Python scripts that emit `<2 KB` JSON summaries.
4. **Targeted Edits Only**: Read specific line ranges or symbols rather than dumping whole files repeatedly.
5. **No Lossy Prompt/Shell Compressors**: Do NOT install lossy output-compression hooks (`rtk`, `caveman`) that hide error lines and trigger extra re-read cycles.
