---
name: ccp-claim-evidence-audit
description: >-
  Enforces GIKI FCSE CS 493 CCP Note-2/Note-3 formatting, zero hand-typed metrics,
  and Rubric A2/B2 claim-evidence integrity. Trigger during Phases 4-7 when running
  evaluation scripts, generating figures/tables, drafting paper/main.tex, or building
  presentation slides.
---

# CS 493 CCP Claim-Evidence & Formatting Audit

Apply this checklist before finalizing any evaluation summary, figure, LaTeX section,
or defense slide in Phases 4-7 of Group 35's CCP study.

## 1. Zero Hand-Typed Metrics (Hard Gate)
1. **Single Source of Truth**: Every accuracy, macro-F1, NLL, Brier, AdaECE, AUROC,
   AUPR, FPR@95TPR, SelECE, SelBrier, AURC, E-AURC, p-value, bootstrap CI, latency
   (`p50`/`p95`), and VRAM number MUST come from `results/master_metrics.json` (or
   `results/env_report.json` for hardware telemetry).
2. **Programmatic Injection Only**:
   - In `paper/main.tex`, cite empirical values exclusively via macros from
     `paper/generated/metrics_macros.tex` and tables in `paper/generated/tables/*.tex`.
   - In `presentation/`, render figures and stat cards directly from the same JSON
     artifacts.
   - **NEVER** type, round by hand, interpolate, or copy-paste unverified numbers.
3. **Metric-Regime Separation**:
   - Closed-set (`ID-Test`, `Lexical-ID-Test`): `NLL`, `Brier`, `AdaECE_15`, Accuracy,
     Macro-F1.
   - Open-set mixed pools (`ID + Near-OOD`, `ID + Far-OOD`): `AUROC`, `AUPR-OOD`,
     `FPR@95TPR`, `Mean MSP Gap`, `SelECE`, `SelBrier`, `AURC`, `E-AURC`. Never report
     multiclass NLL on OOD queries.

## 2. Strict IEEE CCP Contract (Course Note-2 & Note-3)
1. **Template & Spacing (Note-3)**: `paper/main.tex` MUST use:
   ```latex
   \documentclass[12pt,conference]{IEEEtran}
   \usepackage{setspace}
   \doublespacing
   ```
2. **One Combined PDF — Clean Main Body vs. Annexures (Note-2 & CLO 2)**:
   - Main body contains ONLY: Abstract, Problem Formulation & Competing Constraints,
     Literature Synthesis, Methodology, Experimental Evaluation, Limitations/Failure
     Analysis, Conclusion, and References.
   - Place ALL code excerpts, extended hyperparameter/per-domain breakdown tables,
     reproducibility commands, and the **mandatory Rubric B4 AI Disclosure Appendix**
     (sourced from `docs/ai_disclosure_log.md`) strictly inside **Annexures** after
     References.

## 3. Claim-Evidence Audit Checklist (Rubrics A2 & B2)
Verify every claim in prose and slides against this table:
- [ ] **Fair Baselines**: All 4 arms present (`ModernBERT-base`, `Qwen3.5-0.8B` Fixed
      Head, Typed Readout, and Matched Autoregressive non-thinking) with identical
      `effective_batch_size = 32` and zero-leakage `ID-Val` checkpoint/temperature selection.
- [ ] **All 3 Locked Ablations Reported**:
      1. Raw vs. ID-Val Temperature Scaling (`T*`).
      2. MSP vs. Negative Shannon Entropy vs. Negative Free Energy.
      3. Matched-backbone interface isolation (Arms 2 vs. 3 vs. 4).
- [ ] **Statistical Rigor**: 3-seed mean +/- SD (or labeled pilot seed), 1,000-resample
      paired bootstrap 95% CIs, and paired McNemar / DeLong tests with Holm-Bonferroni
      correction.
- [ ] **Hardware & Kernel Honesty**: Latency figures explicitly state GPU device,
      precision (`bf16`/`fp16`), and whether native `triton`/`fla` kernels or PyTorch
      fallback executed.
- [ ] **Candid Failure Modes**: Explicitly analyze per-domain Near-OOD false-acceptance
      cases, Arm 4 schema-validity failures, and boundary conditions (single benchmark,
      0.8B scale).
- [ ] **Verified Citations Only**: Every `\cite{...}` key exists in `docs/references.bib`
      and passed live HTTP 200 verification.
