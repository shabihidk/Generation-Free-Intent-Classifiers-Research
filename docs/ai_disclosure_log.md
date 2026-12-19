# Academic AI Disclosure Audit Log (CS 493 CCP — Rubric B4)

This append-only log records all AI assistance used across Phases 1–7 of the GIKI FCSE CS 493 Complex Computing Problem (Group 35: Muhammad Shabih Ul Hassan Raja `2023506`, Hamza Saeed Butt `2023903`). Its contents feed directly into the **mandatory AI Disclosure Appendix** required by **Rubric B, Criterion 4 (20%)** and **Note-2** of the CS 493 CCP specification.

## Governance Principles
1. **No Unverified Claims or Citations**: Every literature reference suggested or formatted with AI assistance is verified live against official publisher/arXiv endpoints (`scripts/gate_1.py`).
2. **No Fabricated or Hand-Typed Results**: All empirical metrics are produced strictly by deterministic Python evaluation pipelines and injected programmatically into LaTeX macros.
3. **Explicit Human Verification**: No phase closes without human execution review and sign-off on the corresponding `scripts/gate_N.py` audit.

---

## Phase-by-Phase AI Assistance Ledger

| Date (YYYY-MM-DD) | Phase | Team Member(s) | AI Tool / Model Used | Exact AI Assistance Scope | Human Verification Performed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-19 | Phase 1 (Completed — Gate 1 PASS) | M. Shabih Ul Hassan Raja (2023506), Hamza Saeed Butt (2023903) | Google Antigravity (Gemini High-Reasoning Agent) | Scaffolded repository structure, strict `.gitignore`, `.agents/rules/ccp-research-workflow.md`, shared `AI-Notes.md`, dual hardware YAML configs (`configs/hw_local_6gb.yaml`, `configs/hw_t4_16gb.yaml`, `configs/experiment.yaml`), prior-draft errata audit (`docs/errata_log.md`), 20-entry BibTeX + CLO 1 synthesis matrix (`docs/references.bib`, `docs/literature_matrix.csv`), locked preregistered protocol (`docs/PROTOCOL.md`), and deterministic Phase 1 gate (`scripts/gate_1.py`). | Executed `.venv\Scripts\python.exe scripts/gate_1.py` -> **EXIT 0**: verified 14/14 directories, 11/11 required files, YAML batch invariants (`32`), 20/20 live HTTP 200 + arXiv API/HTML title-author matches, RTX 4050 6 GB VRAM smoke tests (`ModernBERT-base` `606.13 MiB`, `Qwen3.5-0.8B` `bf16_lora` `1903.57 MiB`), and cross-process non-zero LoRA save->reload logit parity (`max_abs_diff = 0.0`). Human researcher reviewed Gate 1 report and approved committing and pushing Phase 1 (including `reference_docs/`) to `origin/main`. |
