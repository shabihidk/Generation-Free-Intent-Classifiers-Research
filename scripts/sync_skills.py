#!/usr/bin/env python3
"""
Cross-platform skill mirror helper (`scripts/sync_skills.py`).
Links `.claude/skills` -> `.agents/skills` so Google Antigravity and Claude Code
share `.agents/skills/` as the single Git-tracked source of truth.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENTS_SKILLS = REPO_ROOT / ".agents" / "skills"
CLAUDE_DIR = REPO_ROOT / ".claude"
CLAUDE_SKILLS = CLAUDE_DIR / "skills"


def main() -> int:
    if not AGENTS_SKILLS.is_dir():
        print(f"[ERROR] Source skills directory not found: {AGENTS_SKILLS}", file=sys.stderr)
        return 1

    CLAUDE_DIR.mkdir(parents=True, exist_ok=True)

    if CLAUDE_SKILLS.exists() or CLAUDE_SKILLS.is_symlink():
        if CLAUDE_SKILLS.resolve() == AGENTS_SKILLS.resolve():
            print(f"[OK] Mirror already active: {CLAUDE_SKILLS} -> {AGENTS_SKILLS}")
        else:
            print(
                f"[ERROR] {CLAUDE_SKILLS} already exists and points elsewhere ({CLAUDE_SKILLS.resolve()}). "
                "Remove it manually and re-run.",
                file=sys.stderr,
            )
            return 1
    else:
        if platform.system() == "Windows":
            # Windows directory junction requires no admin privileges
            cmd = [
                "cmd",
                "/c",
                "mklink",
                "/J",
                str(CLAUDE_SKILLS),
                str(AGENTS_SKILLS),
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"[ERROR] mklink /J failed: {proc.stdout} {proc.stderr}", file=sys.stderr)
                return 1
            print(f"[CREATED] Windows junction: {CLAUDE_SKILLS} -> {AGENTS_SKILLS}")
        else:
            rel_target = os.path.relpath(AGENTS_SKILLS, CLAUDE_DIR)
            os.symlink(rel_target, CLAUDE_SKILLS, target_is_directory=True)
            print(f"[CREATED] POSIX symlink: {CLAUDE_SKILLS} -> {rel_target}")

    agent_list = sorted(p.parent.name for p in AGENTS_SKILLS.glob("*/SKILL.md"))
    claude_list = sorted(p.parent.name for p in CLAUDE_SKILLS.glob("*/SKILL.md"))
    if agent_list != claude_list or not agent_list:
        print(
            f"[ERROR] Skill mirror mismatch: .agents={agent_list} vs .claude={claude_list}",
            file=sys.stderr,
        )
        return 1

    print(f"[VERIFIED] {len(claude_list)} skills readable via both .agents/skills and .claude/skills:")
    for name in claude_list:
        print(f"  - {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
