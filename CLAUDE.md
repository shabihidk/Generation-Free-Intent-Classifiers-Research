# CLAUDE.md — Group 35 CS 493 CCP

Before doing any work, read `AI-Notes.md` and `.agents/rules/ccp-research-workflow.md` and follow every rule strictly.

## Local Machine & Execution Rules
- OS / GPU: Windows 11, RTX 4050 6 GB (native BF16, no Triton/fla kernels; pass `use_kernels=False` when loading models offline).
- Python: Always run via `.\.venv\Scripts\python.exe` with `TQDM_DISABLE=1` and `HF_HUB_DISABLE_PROGRESS_BARS=1`. Never use global Python or WindowsApps stubs.
- Git / Gates: Never commit/push or advance phases until `scripts/gate_N.py` exits 0 and the user approves. Always update `AI-Notes.md` and `docs/ai_disclosure_log.md` before finishing a phase.
