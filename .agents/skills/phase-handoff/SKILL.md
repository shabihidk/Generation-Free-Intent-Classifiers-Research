---
name: phase-handoff
description: >-
  Standardizes the mandatory phase-closing checklist, dual handoff sync (AI-Notes.md
  and docs/ai_disclosure_log.md), git hygiene verification, and human sign-off gate.
  Trigger at the end of EVERY phase before committing, pushing, or advancing to Phase N+1.
---

# Phase-End Handoff & Verification Gate Procedure

Execute all 5 steps in strict order before closing any phase (`1`, `1B`, `2`–`7`).
Never advance to Phase `N+1` or push to GitHub without explicit human sign-off.

## Step 1: Fresh Deterministic Gate Run
- Execute the phase's gate script on a clean run (with `TQDM_DISABLE=1` and
  `HF_HUB_DISABLE_PROGRESS_BARS=1` for ML phases):
  ```powershell
  .\.venv\Scripts\python.exe scripts/gate_<phase>.py
  ```
- Confirm exit code is strictly `0` on the final state of the repository (re-run if
  any code, config, or doc file changed after the prior run).

## Step 2: Synchronize `AI-Notes.md` (Operational Teammate Memory)
Update `AI-Notes.md` so teammate Hamza Saeed Butt and any next AI session (Antigravity
or Claude Code) can resume with zero context loss:
1. Update the **Phase Status Table** (status, owner, gate pass date, commit placeholder).
2. Record any newly measured hardware/VRAM/kernel/dataset/model findings.
3. Update the **Active MCP Recommendation** for the upcoming phase per the Phase-Based
   MCP Toggle Table (`arxiv` / `huggingface` / `context7` / optional `serena`).
4. Rewrite **Next Action for Teammate / Next Agent Session** with the exact next phase
   command and scope.

## Step 3: Append to `docs/ai_disclosure_log.md` (Rubric B4 Audit)
Append a timestamped row to the markdown ledger containing:
- `Date (YYYY-MM-DD)`
- `Phase`
- `Team Member(s)`
- `AI Tool / Model Used`
- `Exact AI Assistance Scope` (files created/edited, scripts authored)
- `Human Verification Performed` (exact `gate_<phase>.py` exit code, key assertions)

## Step 4: Strict Git Hygiene Check
Run `git status --short --untracked-files=all` and verify ZERO prohibited files appear:
- No model checkpoints or weights (`*.safetensors`, `*.bin`, `*.pt`, `*.pth`).
- No credentials, API keys, tokens, or `.env` files.
- No verbose training logs (`logs/` ignored except `logs/.gitkeep`), `.venv/`,
  `.arxiv-cache/`, or `.claude/skills` junction/symlink.
- No LaTeX build artifacts (`*.aux`, `*.log`, `*.out`, `*.bbl`, `*.blg`, `*.synctex.gz`).

## Step 5: Concise Verification Report & Mandatory STOP
Present a concise Verification Report containing:
1. Exact key output summary from `scripts/gate_<phase>.py` (`EXIT 0`).
2. Any caveats, warnings, or deviations caught.
3. Summary of `git status` and a proposed commit message.
4. **STOP** and wait for explicit human approval before committing, pushing, or
   starting the next phase.
