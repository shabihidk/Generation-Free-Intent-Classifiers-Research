#!/usr/bin/env python3
"""
Phase 5 Deterministic Verification Gate (`scripts/gate_5.py`)
GIKI FCSE CS 493 CCP — Group 35

Exits 0 ONLY if every check passes (this file imports nothing from `src/`):
  1. `results/error_analysis.json` is strict JSON, matches the current master_metrics.json,
     its taxonomy shares sum to 1 +/- 1e-6 per split, and its counts are reproduced from the caches.
  2. Every generated macro name uses letters only and is unique, and EVERY macro value is
     re-derived from its JSON source path. Key headline macros are also checked by name.
  3. All 5 tables exist, have no placeholder tokens, balanced braces and consistent column
     counts. No LaTeX compiler is used, so this does not replace a real compile in Phase 6.
  4. All 6 PDFs exist in both figure folders with equal SHA-256, > 5 KB, fully vector, and
     have PNG previews of at least 300 DPI at 7.16 in width.
  5. Headline table cells match the JSON results; the latency table prints the hardware tag.
  6. Regenerating all .tex files from the locked JSON gives exactly the files on disk, so no
     table, caption or macro was edited by hand.
  7. Writes `results/phase5_summary.json` (< 2048 bytes).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterator

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ARMS = ["arm1_modernbert", "arm2_qwen_head", "arm3_qwen_typed", "arm4_qwen_ar"]
WORDS = dict(zip(ARMS, ["ArmOne", "ArmTwo", "ArmThree", "ArmFour"]))
SEEDS = [42, 1337, 2026]
CATEGORIES = ["exact_held_out_near_ood_intent", "abstention_like", "plausible_invented_intent", "other"]
TABLES = ["tab1_main_track_a", "tab2_ablation_scoring", "tab3_stat_tests", "tab4_latency_vram", "tab5_error_analysis"]
FIGURES = [
    "fig1_shift_reliability_collapse", "fig2_risk_coverage_near_ood", "fig3_ood_discrimination_ablation",
    "fig4_per_domain_near_ood_heatmap", "fig5_latency_safety_pareto", "fig6_arm4_invalid_taxonomy",
]
PLACEHOLDER = re.compile(r"\b(TBD|TODO|FIXME|NaN|nan|inf|Inf|None|XXX)\b")
MACRO = re.compile(r"^\\newcommand\{\\([^}]*)\}\{(.*)\}% src=(\S+?\.json):(\S+) op=(\w+) scale=(\S+) digits=(\d+) fmt=(\w+)$")
NEAR, FAR = "id_plus_near_ood", "id_plus_far_ood"

errors: list[str] = []


def check(ok: bool, msg: str) -> bool:
    if not ok:
        errors.append(msg)
        print(f"[FAIL] {msg}", file=sys.stderr)
    return bool(ok)


def strict_load(path: Path) -> Any:
    def reject(token: str) -> None:
        raise ValueError(f"non-finite constant {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def numbers(obj: Any) -> Iterator[float]:
    if isinstance(obj, dict):
        for v in obj.values():
            yield from numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from numbers(v)
    elif isinstance(obj, float):
        yield obj


def fan_out(doc: Any, path: str) -> list[Any]:
    nodes = [doc]
    for key in path.split("/"):
        step = []
        for n in nodes:
            if key == "*":
                step += list(n.values()) if isinstance(n, dict) else n
            else:
                step.append(n[int(key)] if isinstance(n, list) else n[key])
        nodes = step
    return nodes


def plain_number(body: str) -> float:
    """Numeric value of a generated LaTeX number such as 12{,}000 or \\ensuremath{1.4\\times 10^{-4}}."""
    text = body.replace("{,}", "").replace(r"\ensuremath", "").replace(r"\boldmath", "").replace(r"\textbf", "")
    text = re.sub(r"\\times 10\^\{(-?\d+)\}", r"e\1", text)
    return float(re.sub(r"[{}\s]", "", text))


# --------------------------------------------------------------------------- checks
def check_error_analysis(err: dict, master_path: Path) -> None:
    check(all(math.isfinite(x) for x in numbers(err)), "non-finite value in error_analysis.json")
    check(err["master_metrics_sha256"] == lf_sha256(master_path), "error_analysis.json was built from another master_metrics.json")
    labels = strict_load(REPO_ROOT / "data/processed/label_map.json")
    held, ids = set(labels["near_ood_intents"]), set(labels["id_intents"])
    for split in ("test_near_ood", "test_far_ood"):
        block = err["arm4_invalid_taxonomy"][split]
        cats = block["categories"]
        check(list(cats) == CATEGORIES, f"{split}: unexpected categories")
        check(abs(sum(c["share_of_invalid"]["mean"] for c in cats.values()) - 1) <= 1e-6, f"{split}: mean shares do not sum to 1")
        for s in SEEDS:
            check(abs(sum(c["share_of_invalid"]["per_seed"][str(s)] for c in cats.values()) - 1) <= 1e-6, f"{split}: seed {s} shares do not sum to 1")
        # Independent recount from the caches.
        with (REPO_ROOT / f"data/processed/{split}.jsonl").open(encoding="utf-8") as fh:
            intents = [json.loads(x)["original_intent"] for x in fh if x.strip()]
        total = exact = own = 0
        for s in SEEDS:
            with np.load(REPO_ROOT / f"results/predictions/arm4_qwen_ar_seed{s}.npz", allow_pickle=False) as z:
                pairs = [(str(t), i) for t, i, p in zip(z[f"{split}_generated_text"], intents, z[f"{split}_pred_id"]) if p < 0]
            check(not any(t in ids for t, _ in pairs), f"{split}: a valid ID label was marked invalid")
            total += len(pairs)
            exact += sum(t in held for t, _ in pairs)
            own += sum(t == i for t, i in pairs)
        check(total == block["n_invalid_total"] == sum(c["count_total"] for c in cats.values()), f"{split}: invalid count mismatch")
        check(exact == cats[CATEGORIES[0]]["count_total"], f"{split}: exact held-out count mismatch")
        check(own == block["exact_held_out_matching_own_row_intent"]["count_total"], f"{split}: own-row count mismatch")
    audit = err["arm4_max_new_tokens_audit"]
    check((audit["config_value"], audit["executed_value"], audit["impact"]) == (12, 16, "none") and audit["max_observed"] <= 12, "token-limit audit changed")
    case = err["no_intent_case"]
    below = [s for s, v in case["arms"]["arm2_qwen_head"]["raw"]["auroc"]["per_seed"].items() if v < 0.5]
    check(case["intent"] == "no" and below == ["42"] and case["seed_dependent"], "the 'no' case must be seed-dependent (seed 42 only)")


def check_macros(text: str, docs: dict[str, Any]) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in text.splitlines():
        if not line or line.startswith("%"):
            continue
        m = MACRO.match(line)
        if not check(m is not None, f"unparseable macro line: {line[:90]}"):
            continue
        name, body, file, path, op, scale, digits, fmt = m.groups()
        check(re.fullmatch(r"[A-Za-z]+", name) is not None, f"macro name has non-letters: \\{name}")
        check(name not in values, f"duplicate macro \\{name}")
        check(not PLACEHOLDER.search(body), f"placeholder in \\{name}")
        values[name] = body
        try:
            found = fan_out(docs[file], path)
            x = {"value": lambda v: v[0], "min": min, "max": max, "sum": sum}[op](found)
            if fmt == "text":
                check(body.replace(r"\allowbreak{}", "").replace(r"\_", "_") == x, f"\\{name} does not match {file}:{path}")
            elif fmt == "p":
                shown = plain_number(body)
                check(x > 0 and abs(shown - x) <= max(0.051 * x, 0.0) or abs(shown - x) <= 0.0051 and x >= 0.0995 or abs(shown - x) <= 0.00051 and x >= 0.00095, f"\\{name} = {shown} vs {x}")
            else:
                tol = 0.0 if fmt == "int" else 0.5 * 10 ** -int(digits) + 1e-9
                check(abs(plain_number(body) - x * float(scale)) <= tol, f"\\{name} = {body} vs {x * float(scale)} ({file}:{path})")
        except Exception as exc:
            check(False, f"\\{name}: {type(exc).__name__}: {exc}")
    return values


def headline_expectations(docs: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Macro name -> (expected value, tolerance), written out here independently of the source comments."""
    track, lat = docs["master_metrics.json"]["track_a_all_arms"], docs["latency_profile.json"]["arms"]
    exp = {"ResAuditRatePct": (100 * docs["master_metrics.json"]["human_lexical_audit"]["preservation_rate"], 0.051)}
    for a in ARMS:
        w, raw, cal = WORDS[a], track[a]["raw"], track[a]["cal"]
        exp[f"Res{w}IdAcc"] = (100 * raw["test_id"]["accuracy"]["mean"], 0.0051)
        exp[f"Res{w}LexAcc"] = (100 * raw["test_lexical_shift"]["accuracy"]["mean"], 0.0051)
        for v, vw in ((raw, "Raw"), (cal, "Cal")):
            exp[f"Res{w}IdEce{vw}"] = (v["test_id"]["adaptive_ece_15"]["mean"], 5.1e-5)
            exp[f"Res{w}NearAuroc{vw}"] = (v[NEAR]["auroc"]["mean"], 5.1e-5)
            exp[f"Res{w}NearAurc{vw}"] = (v[NEAR]["aurc"]["mean"], 5.1e-5)
            exp[f"Res{w}NearShiftEce{vw}"] = (v[NEAR]["shift_adaptive_ece_15"]["mean"], 5.1e-5)
            exp[f"Res{w}FarAuroc{vw}"] = (v[FAR]["auroc"]["mean"], 5.1e-5)
        exp[f"Res{w}PFifty"] = (lat[a]["p50_ms"], 0.051)
        exp[f"Res{w}PNinetyFive"] = (lat[a]["p95_ms"], 0.051)
        exp[f"Res{w}Vram"] = (lat[a]["peak_vram_gib"], 5.1e-4)
    boot = docs["stat_tests.json"]["paired_bootstrap"][NEAR]["cal"]["aurc"]["pooled_clustered"]
    exp["ResArmThreeVsArmTwoNearAurcCalPHolm"] = (boot["arm3_qwen_typed_vs_arm2_qwen_head"]["p_holm_matched3"], 5.1e-4)
    return exp


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.splitlines())


def lint_tex(name: str, tex: str) -> str:
    body = strip_comments(tex)
    check(len(body.strip()) > 0, f"{name}: empty")
    hit = PLACEHOLDER.search(body)
    check(hit is None, f"{name}: placeholder token {hit.group(0) if hit else ''}")
    depth = 0
    for ch in re.sub(r"\\[{}]", "", body):
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            break
    check(depth == 0, f"{name}: unbalanced braces")
    check(body.count("$") % 2 == 0, f"{name}: unbalanced math delimiters")
    outside = re.sub(r"\\(?:label|ref)\{[^}]*\}", "", re.sub(r"\$[^$]*\$", "", body))
    check(re.search(r"(?<!\\)[_#]", re.sub(r"\\ensuremath\{(?:[^{}]|\{[^{}]*\})*\}", "", outside)) is None, f"{name}: unescaped _ or # in text")
    begins, ends = (re.findall(rf"\\{w}\{{(\w+\*?)\}}", body) for w in ("begin", "end"))
    check(sorted(begins) == sorted(ends), f"{name}: unbalanced environments")
    return body


def check_columns(name: str, body: str) -> None:
    found = re.findall(r"\\begin\{tabular\}\{([a-z]+)\}(.*?)\\end\{tabular\}", body, flags=re.S)
    check(len(found) >= 1, f"{name}: no tabular found")
    for spec, inner in found:
        for raw in inner.split(r"\\"):
            line = re.sub(r"\\(toprule|midrule|bottomrule)|\\cmidrule\(lr\)\{[^}]*\}", "", raw).strip()
            if not line:
                continue
            spans = [int(x) for x in re.findall(r"\\multicolumn\{(\d+)\}", line)]
            cols = len(re.findall(r"(?<!\\)&", line)) + 1 + sum(x - 1 for x in spans)
            check(cols == len(spec), f"{name}: row has {cols} columns, expected {len(spec)}: {line[:60]}")


def check_main_table(body: str, track: dict) -> int:
    """Every mean +/- SD cell of table 1 against master_metrics.json."""
    spec = [
        ("raw", "test_id", "accuracy", 100, 2), ("raw", "test_lexical_shift", "accuracy", 100, 2), ("raw", "test_id", "schema_valid_rate", 100, 2),
    ]
    for regime, metric in [("test_id", "adaptive_ece_15"), (NEAR, "auroc"), (NEAR, "aurc"), (NEAR, "shift_adaptive_ece_15"), (FAR, "auroc")]:
        spec += [("raw", regime, metric, 1, 4), ("cal", regime, metric, 1, 4)]
    rows = [ln for ln in body.splitlines() if r"\pm" in ln and "&" in ln]
    if not check(len(rows) == len(spec), f"tab1: {len(rows)} data rows, expected {len(spec)}"):
        return 0
    n = 0
    for ln, (v, regime, metric, scale, digits) in zip(rows, spec):
        cells = [c.replace(r"\\", "") for c in ln.split("&")[2:]]
        for arm, cell in zip(ARMS, cells):
            leaf = track[arm][v][regime][metric]
            mean, sd = (plain_number(x) for x in cell.split(r"$\pm$"))
            tol = 0.5 * 10**-digits + 1e-9
            check(abs(mean - scale * leaf["mean"]) <= tol and abs(sd - scale * leaf["std"]) <= tol, f"tab1 {arm}/{v}/{regime}/{metric}: {cell.strip()}")
            n += 2
    return n


def check_latency_table(body: str, lat: dict) -> None:
    check(lat["hardware_tag"] == "local_rtx4050_6gb_windows_pytorch_fallback", "unexpected hardware_tag")
    check(lat["hardware_tag"] in body.replace(r"\_", "_"), "tab4 does not print the hardware tag")
    rows = [ln.split("&") for ln in body.splitlines() if ln.startswith("Arm ") and ": " in ln]
    check(len(rows) == 4, "tab4 must have 4 arm rows")
    for arm, cells in zip(ARMS, rows):
        e = lat["arms"][arm]
        got = [plain_number(cells[i].replace(r"\\", "")) for i in (1, 3, 4, 5, 6)]
        want = [e[k] for k in ("p50_ms", "p95_ms", "p99_ms", "throughput_qps", "peak_vram_gib")]
        check(all(abs(g - w) <= t for g, w, t in zip(got, want, (0.051, 0.051, 0.051, 0.051, 5.1e-4))), f"tab4 {arm}: {got} vs {want}")


def check_regenerated(gen: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, "-m", "src.viz.generate_latex_assets", "--output-dir", tmp]
        run = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        if not check(run.returncode == 0, f"LaTeX generator failed: {run.stderr[-300:]}"):
            return
        fresh = {p.relative_to(tmp).as_posix(): p.read_text(encoding="utf-8") for p in Path(tmp).rglob("*.tex")}
    check(len(fresh) == len(TABLES) + 2, f"generator wrote {len(fresh)} files")
    for rel, text in fresh.items():
        check((gen / rel).read_text(encoding="utf-8") == text, f"{rel} differs from a fresh regeneration (edited by hand or stale)")


def png_size(path: Path) -> tuple[int, int]:
    head = path.read_bytes()[:24]
    return (int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")) if head[:8] == b"\x89PNG\r\n\x1a\n" else (0, 0)


def check_figures(res_dir: Path, paper_dir: Path) -> int:
    total = 0
    for name in FIGURES:
        a, b, png = res_dir / f"{name}.pdf", paper_dir / f"{name}.pdf", res_dir / f"{name}.png"
        if not check(a.exists() and b.exists() and png.exists(), f"{name}: missing PDF or PNG"):
            continue
        data = a.read_bytes()
        check(hashlib.sha256(data).digest() == hashlib.sha256(b.read_bytes()).digest(), f"{name}: results and paper PDFs differ")
        check(data.startswith(b"%PDF") and len(data) > 5 * 1024, f"{name}: invalid or too small ({len(data)} bytes)")
        check(b"/Subtype /Image" not in data and b"/Subtype /Type3" not in data, f"{name}: contains a bitmap or Type 3 font")
        check(png_size(png)[0] >= int(7.16 * 300) - 1, f"{name}: PNG preview below 300 DPI")
        total += len(data)
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 5 verification gate")
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="folder holding results/ and paper/ (for tamper tests)")
    root = ap.parse_args().root.resolve()
    res, gen = root / "results", root / "paper/generated"
    summary_path = res / "phase5_summary.json"
    docs: dict[str, Any] = {}
    n_macros = n_cells = fig_bytes = 0
    for name in ("master_metrics.json", "stat_tests.json", "latency_profile.json", "error_analysis.json"):
        try:
            docs[name] = strict_load(res / name)
        except (OSError, ValueError) as exc:
            check(False, f"{name}: {exc}")
    if len(docs) == 4:
        try:
            check_error_analysis(docs["error_analysis.json"], res / "master_metrics.json")
            macros = check_macros((gen / "metrics_macros.tex").read_text(encoding="utf-8"), docs)
            n_macros = len(macros)
            for name, (want, tol) in headline_expectations(docs).items():
                if check(name in macros, f"missing headline macro \\{name}"):
                    check(abs(plain_number(macros[name]) - want) <= tol, f"headline macro \\{name} = {macros[name]} vs {want}")
            captions = lint_tex("figure_captions.tex", (gen / "figure_captions.tex").read_text(encoding="utf-8"))
            names = re.findall(r"^\\newcommand\{\\([^}]*)\}", captions, flags=re.M)
            check(len(names) == len(FIGURES) and all(n.isascii() and n.isalpha() for n in names), "expected 6 letter-only caption macros")
            check(not set(names) & set(macros), "caption macro clashes with a metric macro")
            for t in TABLES:
                body = lint_tex(t, (gen / f"tables/{t}.tex").read_text(encoding="utf-8"))
                check_columns(t, body)
                if t.startswith("tab1"):
                    n_cells = check_main_table(body, docs["master_metrics.json"]["track_a_all_arms"])
                elif t.startswith("tab3"):
                    check("pooled_clustered" in body.replace(r"\_", "_"), "tab3 must state the pooled_clustered scope")
                elif t.startswith("tab4"):
                    check_latency_table(body, docs["latency_profile.json"])
            check_regenerated(gen)
            fig_bytes = check_figures(res / "figures", root / "paper/figures")
        except Exception as exc:  # malformed or missing input must fail the gate, not crash it
            check(False, f"{type(exc).__name__}: {exc}")

    if not errors:
        err = docs["error_analysis.json"]
        tax, case = err["arm4_invalid_taxonomy"], err["no_intent_case"]
        pct = lambda x: round(100 * x, 1)
        payload = {
            "gate_5_status": "PASS",
            "assets": {"macros": n_macros, "tables": len(TABLES), "caption_macros": len(FIGURES), "pdf_figures": len(FIGURES), "png_previews": len(FIGURES)},
            "figures_pdf_total_kb": round(fig_bytes / 1024, 1),
            "macros_traced_to_json": n_macros,
            "tab1_values_checked": n_cells,
            "latex_compiled": False,
            "arm4_invalid": {
                sp: {
                    "invalid_pct": pct(tax[sp]["invalid_rate"]["mean"]),
                    "n_invalid": tax[sp]["n_invalid_total"],
                    "share_of_invalid_pct": {c: pct(tax[sp]["categories"][c]["share_of_invalid"]["mean"]) for c in CATEGORIES},
                    "matches_own_row_intent": tax[sp]["exact_held_out_matching_own_row_intent"]["count_total"],
                }
                for sp in ("test_near_ood", "test_far_ood")
            },
            "truncated_outputs": err["arm4_truncation"]["n_truncated_invalid"],
            "no_to_yes_pct_by_arm": {a: pct(case["arms"][a]["yes_share"]["mean"]) for a in ARMS},
            "arm2_no_auroc_raw_by_seed": {s: round(v, 3) for s, v in case["arms"]["arm2_qwen_head"]["raw"]["auroc"]["per_seed"].items()},
            "hardware_tag": docs["latency_profile.json"]["hardware_tag"],
        }
        text = json.dumps(payload, indent=1) + "\n"
        if check(len(text.encode()) < 2048, f"summary is {len(text.encode())} bytes"):
            summary_path.write_text(text, encoding="utf-8", newline="\n")
    if errors:
        summary_path.unlink(missing_ok=True)  # never leave a stale PASS behind
        print(f"GATE 5: FAIL ({len(errors)} error(s))")
        return 1
    print(f"GATE 5: PASS | {n_macros} macros traced | {n_cells} tab1 values | 5 tables | 6 vector PDFs ({fig_bytes / 1024:.0f} KB) | summary {summary_path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
