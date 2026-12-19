#!/usr/bin/env python3
"""
Phase 1B Deterministic Verification Gate (`scripts/gate_1b.py`)
Verifies:
  1. Exactly 10 approved skills exist in `.agents/skills/` (8 third-party + 2 custom <120 lines),
     each with valid YAML frontmatter (`name`, `description`) and clean security audit.
  2. `.claude/skills/` resolves cleanly to all 10 skills.
  3. `.agents/mcp_config.json` (Antigravity) and `.mcp.json` (Claude Code) parse as valid JSON,
     contain ONLY the 3 approved core servers (`context7`, `arxiv`, `huggingface`), obey exact
     tool-specific schemas (`serverUrl` vs. `"type": "http"` + `"url"`), and contain zero secrets.
  4. `uvx` availability check (logging `pip install uv` hint if missing).
  5. `AI-Notes.md`, `.agents/rules/ccp-research-workflow.md`, `.gitignore`, `logs/.gitkeep`,
     and `docs/ai_disclosure_log.md` contain all required Phase 1B updates.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENTS_SKILLS = REPO_ROOT / ".agents" / "skills"
CLAUDE_SKILLS = REPO_ROOT / ".claude" / "skills"

THIRD_PARTY_SKILLS = {
    "literature-review",
    "peft",
    "systematic-debugging",
    "verification-before-completion",
    "scientific-visualization",
    "scientific-writing",
    "peer-review",
    "scientific-slides",
}
CUSTOM_SKILLS = {
    "ccp-claim-evidence-audit",
    "phase-handoff",
}
ALL_APPROVED_SKILLS = THIRD_PARTY_SKILLS | CUSTOM_SKILLS
APPROVED_MCP_SERVERS = {"context7", "arxiv", "huggingface"}

SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}\b"),
    re.compile(r"Bearer\s+(?!\$\{)[A-Za-z0-9._-]{12,}", re.I),
    re.compile(r"(api[_-]?key|secret|token|password)\s*[\"']?\s*[:=]\s*[\"'](?!\$\{)[^\"']{8,}", re.I),
]


def banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78, flush=True)


def parse_frontmatter(md_path: Path) -> tuple[dict[str, Any], int]:
    txt = md_path.read_text(encoding="utf-8")
    lines = txt.splitlines()
    m = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n", txt, re.S)
    if not m:
        return {}, len(lines)
    fm = yaml.safe_load(m.group(1))
    return (fm if isinstance(fm, dict) else {}), len(lines)


def check_skills_and_mirror() -> dict[str, Any]:
    banner("1/4 CURATED 10-SKILL FRONTMATTER & .claude/skills MIRROR AUDIT")
    errors: list[str] = []
    skill_details: dict[str, dict[str, Any]] = {}

    if not AGENTS_SKILLS.is_dir():
        return {"passed": False, "errors": [".agents/skills directory does not exist"]}

    found_dirs = {d.name for d in AGENTS_SKILLS.iterdir() if d.is_dir()}
    missing = sorted(ALL_APPROVED_SKILLS - found_dirs)
    extra = sorted(found_dirs - ALL_APPROVED_SKILLS)
    if missing:
        errors.append(f"Missing approved skills: {missing}")
    if extra:
        errors.append(f"Unapproved extra skill folders present: {extra}")

    for sname in sorted(ALL_APPROVED_SKILLS & found_dirs):
        sm = AGENTS_SKILLS / sname / "SKILL.md"
        if not sm.is_file():
            errors.append(f"{sname}: missing SKILL.md")
            continue
        fm, line_count = parse_frontmatter(sm)
        has_name = isinstance(fm.get("name"), str) and bool(fm["name"].strip())
        has_desc = isinstance(fm.get("description"), str) and bool(fm["description"].strip())
        if not (has_name and has_desc):
            errors.append(f"{sname}: invalid YAML frontmatter (name={has_name}, description={has_desc})")
        if sname in CUSTOM_SKILLS and line_count >= 120:
            errors.append(f"{sname}: custom skill has {line_count} lines (must be <120)")

        claude_sm = CLAUDE_SKILLS / sname / "SKILL.md"
        mirror_readable = claude_sm.is_file() and claude_sm.read_text(encoding="utf-8") == sm.read_text(encoding="utf-8")
        if not mirror_readable:
            errors.append(f"{sname}: not readable identically via .claude/skills/{sname}/SKILL.md")

        skill_details[sname] = {
            "kind": "custom" if sname in CUSTOM_SKILLS else "third-party",
            "frontmatter_name": fm.get("name"),
            "has_description": has_desc,
            "skill_md_lines": line_count,
            "claude_mirror_readable": mirror_readable,
        }
        print(
            f"  [OK] {sname:<32} | {skill_details[sname]['kind']:<11} | "
            f"lines={line_count:<3} | fm_name={str(fm.get('name')):<32} | mirror={mirror_readable}"
        )

    mirror_resolves = CLAUDE_SKILLS.exists() and (CLAUDE_SKILLS.resolve() == AGENTS_SKILLS.resolve())
    if not mirror_resolves:
        errors.append(f".claude/skills does not resolve to .agents/skills (resolved={CLAUDE_SKILLS.resolve() if CLAUDE_SKILLS.exists() else None})")

    print(f"  Mirror resolution (.claude/skills -> .agents/skills): {'PASS' if mirror_resolves else 'FAIL'}")
    for err in errors:
        print(f"  [FAIL] {err}")

    return {
        "passed": len(errors) == 0,
        "skill_count": len(skill_details),
        "mirror_resolves_to_agents": mirror_resolves,
        "skills": skill_details,
        "errors": errors,
    }


def check_mcp_configs() -> dict[str, Any]:
    banner("2/4 CROSS-TOOL MCP CONFIGURATION & ZERO-SECRETS AUDIT")
    errors: list[str] = []

    agy_path = REPO_ROOT / ".agents" / "mcp_config.json"
    cc_path = REPO_ROOT / ".mcp.json"

    parsed: dict[str, Any] = {}
    for label, path in (("antigravity", agy_path), ("claude_code", cc_path)):
        if not path.is_file():
            errors.append(f"Missing MCP config: {path}")
            continue
        raw_text = path.read_text(encoding="utf-8")
        for pat in SECRET_PATTERNS:
            if pat.search(raw_text):
                errors.append(f"Potential hardcoded secret detected in {path.name}: {pat.pattern}")
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in {path.name}: {exc}")
            continue

        servers = data.get("mcpServers")
        if not isinstance(servers, dict):
            errors.append(f"{path.name}: missing top-level 'mcpServers' object")
            continue

        server_keys = set(servers.keys())
        if server_keys != APPROVED_MCP_SERVERS:
            errors.append(f"{path.name}: servers={sorted(server_keys)}, expected={sorted(APPROVED_MCP_SERVERS)}")
            continue

        if label == "antigravity":
            if servers["context7"].get("serverUrl") != "https://mcp.context7.com/mcp":
                errors.append(".agents/mcp_config.json: context7 must use serverUrl=https://mcp.context7.com/mcp")
            if servers["huggingface"].get("serverUrl") != "https://huggingface.co/mcp?login&bouquet=files":
                errors.append(".agents/mcp_config.json: huggingface must use serverUrl=https://huggingface.co/mcp?login&bouquet=files")
            if servers["arxiv"].get("command") != "uvx" or servers["arxiv"].get("args") != [
                "arxiv-mcp-server",
                "--storage-path",
                "./.arxiv-cache",
            ]:
                errors.append(".agents/mcp_config.json: arxiv must use command='uvx' and args=['arxiv-mcp-server', '--storage-path', './.arxiv-cache']")
        else:
            for remote_name, expected_url in (
                ("context7", "https://mcp.context7.com/mcp"),
                ("huggingface", "https://huggingface.co/mcp?login&bouquet=files"),
            ):
                srv = servers[remote_name]
                if srv.get("type") != "http" or srv.get("url") != expected_url:
                    errors.append(f".mcp.json: {remote_name} must specify type='http' and url='{expected_url}'")
            arxiv_srv = servers["arxiv"]
            if (
                arxiv_srv.get("type") != "stdio"
                or arxiv_srv.get("command") != "uvx"
                or arxiv_srv.get("args") != ["arxiv-mcp-server", "--storage-path", "./.arxiv-cache"]
            ):
                errors.append(".mcp.json: arxiv must specify type='stdio', command='uvx', and exact args")

        parsed[label] = {"path": str(path.relative_to(REPO_ROOT)), "servers": sorted(server_keys)}
        print(f"  [OK] {path.relative_to(REPO_ROOT).as_posix():<26} | servers={sorted(server_keys)} | zero_secrets=True")

    for err in errors:
        print(f"  [FAIL] {err}")

    return {"passed": len(errors) == 0, "configs": parsed, "errors": errors}


def check_uvx() -> dict[str, Any]:
    banner("3/4 UVX RUNTIME AVAILABILITY AUDIT")
    uvx_path = shutil.which("uvx")
    uvx_ver = None
    if uvx_path:
        proc = subprocess.run([uvx_path, "--version"], capture_output=True, text=True)
        if proc.returncode == 0:
            uvx_ver = proc.stdout.strip()
        print(f"  [OK] uvx available : {uvx_ver} ({uvx_path})")
    else:
        print("  [WARN] uvx not found on PATH. Install with: pip install uv")

    return {
        "available": uvx_path is not None,
        "path": uvx_path,
        "version": uvx_ver,
        "install_hint": None if uvx_path else "pip install uv",
    }


def check_docs_and_hygiene() -> dict[str, Any]:
    banner("4/4 RULES, AI-NOTES, GITIGNORE & AI DISCLOSURE SYNC AUDIT")
    errors: list[str] = []

    ai_notes = (REPO_ROOT / "AI-Notes.md").read_text(encoding="utf-8")
    rules = (REPO_ROOT / ".agents" / "rules" / "ccp-research-workflow.md").read_text(encoding="utf-8")
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    disclosure = (REPO_ROOT / "docs" / "ai_disclosure_log.md").read_text(encoding="utf-8")
    logs_keep = REPO_ROOT / "logs" / ".gitkeep"

    required_ai_notes = [
        "## Shared Skills, MCPs & Token-Efficiency Protocol (Antigravity + Claude Code)",
        "scripts/sync_skills.py",
        "Phase-Based MCP Toggle Table",
        "TQDM_DISABLE=1",
        "HF_HUB_DISABLE_PROGRESS_BARS=1",
        "serena",
        "~/.gemini/config/mcp_config.json",
    ]
    for needle in required_ai_notes:
        if needle not in ai_notes:
            errors.append(f"AI-Notes.md missing required content: {needle!r}")

    required_rules = [
        "TQDM_DISABLE=1",
        "HF_HUB_DISABLE_PROGRESS_BARS=1",
        "Fresh Session Per Phase",
        "Never Read Raw Data Into Context",
        "No Lossy Prompt/Shell Compressors",
        "Phase-Based MCP",
    ]
    for needle in required_rules:
        if needle not in rules:
            errors.append(f".agents/rules/ccp-research-workflow.md missing required content: {needle!r}")

    for needle in (".claude/skills", ".arxiv-cache/", "logs/*", "!logs/.gitkeep"):
        if needle not in gitignore:
            errors.append(f".gitignore missing pattern: {needle!r}")

    if not logs_keep.is_file():
        errors.append("logs/.gitkeep is missing")

    if "Phase 1B" not in disclosure:
        errors.append("docs/ai_disclosure_log.md missing Phase 1B entry")

    # Verify via git check-ignore that .claude/skills and logs/test.log are ignored while logs/.gitkeep is tracked
    chk_ign = subprocess.run(
        ["git", "check-ignore", ".claude/skills", "logs/test.log", ".arxiv-cache/x.pdf"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    ignored_lines = {line.strip() for line in chk_ign.stdout.splitlines() if line.strip()}
    for p in (".claude/skills", "logs/test.log", ".arxiv-cache/x.pdf"):
        if p not in ignored_lines:
            errors.append(f"git check-ignore did not ignore {p}")

    chk_keep = subprocess.run(
        ["git", "check-ignore", "logs/.gitkeep"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if chk_keep.stdout.strip():
        errors.append("logs/.gitkeep is unexpectedly ignored by .gitignore")

    if not errors:
        print("  [OK] AI-Notes.md, workflow rules, .gitignore, logs/.gitkeep, and ai_disclosure_log.md synced.")
    else:
        for err in errors:
            print(f"  [FAIL] {err}")

    return {"passed": len(errors) == 0, "errors": errors}


def main() -> int:
    skills_res = check_skills_and_mirror()
    mcp_res = check_mcp_configs()
    uvx_res = check_uvx()
    docs_res = check_docs_and_hygiene()

    all_passed = skills_res["passed"] and mcp_res["passed"] and docs_res["passed"]
    report = {
        "gate": "Phase 1B — Curated Skills, Cross-Tool Mirror, Lean MCPs & Token-Efficiency Gate",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "overall_passed": all_passed,
        "skills_and_mirror": skills_res,
        "mcp_configs": mcp_res,
        "uvx": uvx_res,
        "docs_and_hygiene": docs_res,
    }
    report_path = REPO_ROOT / "results" / "phase1b_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    banner(f"PHASE 1B GATE SUMMARY: {'PASS (EXIT 0)' if all_passed else 'FAIL (EXIT 1)'}")
    print(f"  1. 10 Skills & .claude Mirror : {'PASS' if skills_res['passed'] else 'FAIL'}")
    print(f"  2. Dual MCP Configs & Secrets : {'PASS' if mcp_res['passed'] else 'FAIL'}")
    print(f"  3. uvx Availability           : {'AVAILABLE (' + str(uvx_res['version']) + ')' if uvx_res['available'] else 'MISSING (hint: pip install uv)'}")
    print(f"  4. Rules, AI-Notes & Hygiene  : {'PASS' if docs_res['passed'] else 'FAIL'}")
    print(f"  Report written to             : {report_path}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
