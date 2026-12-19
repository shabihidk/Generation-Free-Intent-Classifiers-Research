---
trigger: always_on
description: Non-negotiable research integrity, zero-hallucination, IEEE formatting, and phase-gate rules for GIKI FCSE CS 493 CCP Group 35.
---

# CS 493 CCP Research Workflow & Integrity Rules (Mandatory for All AI Agents)

Every AI agent and contributor operating in this repository MUST read `AI-Notes.md` and `docs/PROTOCOL.md` first, and strictly enforce the eight non-negotiable rules below across Phases 1–7.

## 1. Zero Hallucination & Zero Hand-Typed Metrics
- **Single Source of Truth**: Every empirical metric, p-value, confidence interval, latency measurement, and VRAM statistic cited in `paper/main.tex`, `presentation/`, or `peer_review/` MUST originate from `results/master_metrics.json` (or `results/env_report.json` for hardware audits).
- **Programmatic LaTeX Injection**: All numeric results in `paper/main.tex` and slides MUST be injected automatically via `paper/generated/metrics_macros.tex` and `paper/generated/tables/*.tex` compiled deterministically from `results/master_metrics.json`.
- **Prohibition**: NEVER type, hardcode, round by hand, interpolate, or estimate experimental numbers in prose, tables, or figures.

## 2. Verified Citations Only
- **Live Programmatic Verification**: Never add a paper, author, venue, arXiv ID, DOI, or URL to `docs/references.bib` or `docs/literature_matrix.csv` without programmatically verifying that the canonical URL/API returns HTTP 200 and matches the exact title, authors, and year.
- **No Fabricated Metadata**: If any reference cannot be verified live (e.g., transient server outage or unpublished source), flag it explicitly as `UNVERIFIED` and alert the human researcher—never guess page numbers, venues, or arXiv IDs.

## 3. Strict IEEE CCP Compliance (Course Note-2 & Note-3)
- **Template & Typography (Note-3)**: The final report (`paper/main.tex`) MUST compile using the IEEE conference template (`\documentclass[12pt,conference]{IEEEtran}`) with `12pt` font size and double spacing (`\usepackage{setspace}` + `\doublespacing`).
- **Single Combined PDF with Clean Main Body (Note-2 & CLO 2)**: Produce ONE combined PDF containing the main research manuscript followed by Annexures. Keep the main body focused on Problem Formulation, Literature Synthesis, Methodology, Experimental Evaluation, and Critical Analysis/Limitations; place code excerpts, extended hyperparameter/per-domain failure tables, reproducibility commands, and the **mandatory Rubric B4 AI Disclosure Appendix** inside Annexures.

## 4. Mandatory Phase Gates & Human Sign-Off
- **Gate Execution**: Never advance from Phase `N` to Phase `N+1` until `python scripts/gate_N.py` exits cleanly with return code `0`.
- **Human Review Stop**: After a gate script passes, present the concise Gate Verification Report and **STOP**. Wait for explicit human approval before committing/pushing or starting Phase `N+1`.
- **Git Safety**: Never ask for, hardcode, or log GitHub PATs/credentials (use existing system Git auth). Never force-push (`git push --force`) or overwrite teammate commits.

## 5. Mandatory `AI-Notes.md` & `docs/ai_disclosure_log.md` Sync
Before closing ANY phase or pushing to GitHub, update BOTH files in the same commit:
1. `AI-Notes.md`: Operational working memory and state handoff so teammates (Muhammad Shabih Ul Hassan Raja & Hamza Saeed Butt) and any AI model can resume with zero context loss.
2. `docs/ai_disclosure_log.md`: Formal academic audit log (`Date`, `Phase`, `Tool/Model Used`, `Exact AI Assistance Scope`, `Human Verification Performed`), which directly populates the mandatory CCP Rubric B4 AI Disclosure Appendix.

## 6. No Silent Kernel, Quantization, or LoRA Failures
- **LoRA Save -> Reload Parity**: Whenever attaching or modifying `peft` LoRA adapters (especially on hybrid architectures such as `Qwen/Qwen3.5-0.8B` Gated DeltaNet + Gated Attention layers), programmatically verify save-to-disk -> fresh-reload logit parity (`max_abs_diff < 1e-4` for FP32/BF16 or `< 1e-2` for 4-bit NF4) before launching training runs.
- **Explicit Kernel & Precision Logging**: Every training or latency benchmark run MUST record exact precision (`bf16`, `fp16`, or `4bit-nf4`), device name, VRAM peak, and whether fast linear-attention kernels (`triton`, `flash-linear-attention`, `causal-conv1d`) were active or running PyTorch fallback. Never mix local fallback latency numbers with native-kernel GPU latency numbers without explicit labeling.

## 7. Mandatory Token-Efficiency Rules (Zero Quality Loss)
1. **Fresh Session Per Phase**: Start a new chat session for each phase; read ONLY `AI-Notes.md`, `docs/PROTOCOL.md`, and the target phase's files.
2. **No Verbose ML Stdout**: Always run training/evaluation commands with `TQDM_DISABLE=1` and `HF_HUB_DISABLE_PROGRESS_BARS=1`. Redirect full logs to `logs/` and inspect only compact JSON summaries or the last 40 lines (`Get-Content -Tail 40` / `tail -n 40`) on failure.
3. **Never Read Raw Data Into Context**: Inspect `data/*.jsonl`, large `.csv`, or `.npz` files exclusively through small Python scripts that emit `<2 KB` JSON summaries.
4. **Targeted Edits Only**: Read specific line ranges or symbols rather than dumping whole files repeatedly.
5. **No Lossy Prompt/Shell Compressors**: Do NOT install lossy output-compression hooks (`rtk`, `caveman`, etc.) that hide error lines and trigger extra re-read cycles.

## 8. Phase-Based MCP Hygiene & Toggle Rule
- **Lean Core Only**: Keep ONLY the 3 approved core MCPs (`context7`, `arxiv`, `huggingface`) configured in `.agents/mcp_config.json` and `.mcp.json` (zero hardcoded API keys/tokens; use native `git` CLI instead of GitHub MCP). Optional `serena` is restricted to Phases 3–4 only.
- **Toggle Unused MCPs Per Phase via `/mcp`**:
  - **Phases 1 & 6**: Enable `arxiv` + `huggingface` (+ `context7` when checking library APIs).
  - **Phases 2–4**: Disable `arxiv`; keep `context7` + `huggingface` (+ optionally enable `serena` in Phases 3–4).
  - **Phases 5 & 7**: Disable `arxiv` and `huggingface` (plots and slides read only local `results/master_metrics.json`).
