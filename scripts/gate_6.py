#!/usr/bin/env python3
"""
Phase 6 Deterministic Verification Gate (`scripts/gate_6.py`)
GIKI FCSE CS 493 CCP — Group 35

Exits 0 ONLY if every check passes:
  1. IEEE contract: class options, double spacing, packages, inputs, 5 tables, 6 figures,
     bibliography and Annexures A-C in the right order.
  2. No broken citation, reference, label, macro, file path, environment, brace or math
     delimiter; every control sequence is known; no placeholder strings.
  3. Claim-evidence audit -> `results/claim_evidence_audit.json`. Each claim needs BOTH a
     recomputed fact from the results JSON AND matching text in the rendered manuscript.
     Every typed number must be registered with a source that confirms it.
  4. Generated tables, captions and macros equal a fresh regeneration from the locked JSON.
  5. If a LaTeX compiler is installed, the paper compiles without undefined references.
     Otherwise `latex_compiled` is false and `paper/OVERLEAF_BUILD.md` must exist.
  6. Writes `results/phase6_summary.json` (< 2048 bytes).

The text checks find missing or contradicted statements. They do not replace human reading.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
ARMS = ["arm1_modernbert", "arm2_qwen_head", "arm3_qwen_typed", "arm4_qwen_ar"]
A1, A2, A3, A4 = ARMS
SEEDS = ["42", "1337", "2026"]
NEAR, FAR = "id_plus_near_ood", "id_plus_far_ood"
TABLES = ["tab1_main_track_a", "tab2_ablation_scoring", "tab3_stat_tests", "tab4_latency_vram", "tab5_error_analysis"]
ANNEX_TABLE = "tab6_annex_per_domain"
FIGURES = [
    "fig1_shift_reliability_collapse", "fig2_risk_coverage_near_ood", "fig3_ood_discrimination_ablation",
    "fig4_per_domain_near_ood_heatmap", "fig5_latency_safety_pareto", "fig6_arm4_invalid_taxonomy",
]
PACKAGES = ["setspace", "cite", "amsmath", "amssymb", "graphicx", "booktabs", "adjustbox", "xcolor", "microtype", "hyperref"]
# Case-sensitive: "todo" is part of real CLINC150 intent names.
PLACEHOLDER = re.compile(r"\b(TBD|TODO|FIXME|XXX|NaN|[Ll]orem ipsum)\b|\?\?\?|\[CITE\]|\[REF\]")
HARDWARE_TAG = "local_rtx4050_6gb_windows_pytorch_fallback"
DERIVED = {"DerivedRatio", "DerivedProduct", "NearShare"}
KNOWN = set(
    r"""documentclass IEEEoverridecommandlockouts usepackage doublespacing singlespacing input newcommand renewcommand
    providecommand fpeval setlength emergencystretch dbltopfraction dblfloatpagefraction textfraction setcounter begin end title
    thanks author IEEEauthorblockN IEEEauthorblockA and maketitle emph textbf texttt section subsection label ref eqref cite item
    frac exp bigl bigr Bigl Bigr sum log hat mathrm tfrac textstyle mid max pi bar mathbb alpha times centering includegraphics
    caption linewidth textwidth mathbf texorpdfstring begingroup endgroup bibliographystyle bibliography par clearpage appendixname
    appendices theHsection Alph url footnotesize tabcolsep toprule midrule bottomrule cmidrule multicolumn addlinespace vspace
    parbox allowbreak""".split()
)

errors: list[str] = []


def check(ok: Any, msg: str) -> bool:
    if not ok:
        errors.append(msg)
        print(f"[FAIL] {msg}", file=sys.stderr)
    return bool(ok)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.splitlines())


def matched(text: str, start: int) -> int:
    """Index just after the brace group that opens at `start`."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] in "{}" and text[i - 1] != "\\":
            depth += 1 if text[i] == "{" else -1
            if depth == 0:
                return i + 1
    raise ValueError("unbalanced group")


# --------------------------------------------------------------------------- rendering
def calc(expr: str) -> str:
    """Evaluate the only \\fpeval form used in the paper: round(a*b, n) or round(a/b, n)."""
    m = re.fullmatch(r"round\(([\d.]+)([*/])([\d.]+),(\d)\)", expr.replace(" ", ""))
    if not check(m, f"unsupported \\fpeval expression: {expr}"):
        return "0"
    a, b, n = float(m[1]), float(m[3]), int(m[4])
    return f"{round(a * b if m[2] == '*' else a / b, n):g}"


def expand(tex: str, macros: dict[str, str]) -> str:
    """Replace generated and derived macros by their values."""
    tex = re.sub(r"\\((?:Res|FigCaption)[A-Za-z]+)(?:\{\})?", lambda m: macros.get(m[1], ""), tex)
    tex = re.sub(r"\\ensuremath\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", tex)
    tex = re.sub(r"\\NearShare\b", macros["NearShare"], tex)
    tex = re.sub(r"\\DerivedRatio\{([^{}]*)\}\{([^{}]*)\}", lambda m: calc(f"round({m[1]}/{m[2]},1)"), tex)
    tex = re.sub(r"\\DerivedProduct\{([^{}]*)\}\{([^{}]*)\}", lambda m: calc(f"round({m[1]}*{m[2]},3)"), tex)
    return re.sub(r"\\fpeval\{([^{}]*)\}", lambda m: calc(m[1]), tex)


def render(tex: str, macros: dict[str, str], floats: bool = False) -> str:
    """Approximate plain text of a manuscript part (comments already stripped)."""
    if not floats:
        tex = re.sub(r"\\begin\{(table|figure)\*?\}.*?\\end\{\1\*?\}", " ", tex, flags=re.S)
    tex = re.sub(r"\\input\{[^}]*\}|\\(?:label|bibliographystyle|bibliography)\{[^}]*\}", " ", tex)
    tex = re.sub(r"\\begin\{(equation|align)\}.*?\\end\{\1\}", " [equation] ", tex, flags=re.S)
    tex = expand(tex, macros)
    tex = re.sub(r"\\texorpdfstring\{\\texttt\{(\w+)\}\}\{\w+\}", r"\1", tex)
    tex = re.sub(r"\\cite\{[^}]*\}", "[ref]", tex)
    tex = re.sub(r"\\(?:eq)?ref\{[^}]*\}", "#", tex)
    tex = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?(?:\{[^}]*\})*|\\allowbreak(?:\{\})?|\\(?:bigl|bigr|Bigl|Bigr)\b", " " if floats else "", tex)
    for _ in range(4):
        tex = re.sub(r"\\(?:textbf|emph|texttt|section|subsection|mathrm|url|mathbb|hat|bar)\{([^{}]*)\}", r"\1", tex)
    tex = tex.replace(r"\times", "x").replace(r"\%", "%").replace(r"\_", "_").replace(r"\ ", " ").replace("~", " ").replace("--", "-").replace("{,}", ",")
    tex = re.sub(r"\\item\b", "\n- ", tex)
    tex = re.sub(r"\\[A-Za-z]+\*?|[{}$]|\\[\\,;!]", " ", tex)
    tex = re.sub(r"[ \t]+", " ", tex)
    return re.sub(r" +([.,;:)%])", r"\1", re.sub(r"\n\s*\n+", "\n\n", tex)).strip()


# --------------------------------------------------------------------------- static LaTeX checks
def check_structure(tex: str, root: Path) -> None:
    paper = root / "paper"
    check(tex.lstrip().startswith(r"\documentclass[12pt,conference]{IEEEtran}"), "wrong document class line")
    pre, _, body = tex.partition(r"\begin{document}")
    check(r"\doublespacing" in pre and pre.index("{setspace}") < pre.index(r"\doublespacing"), "\\doublespacing must follow setspace in the preamble")
    group = re.findall(r"\\begingroup(.*?)\\endgroup", body, flags=re.S)
    check(body.count(r"\singlespacing") == 1 and any(r"\singlespacing" in g and r"\bibliography{" in g for g in group), "single spacing is allowed only for the references")
    loaded = re.findall(r"\\usepackage(?:\[[^\]]*\])?\{([^}]*)\}", pre)
    for p in PACKAGES:
        check(p in loaded, f"package {p} is not loaded")
    check(loaded and loaded[-1] == "hyperref", "hyperref must be loaded last")
    for f in ("metrics_macros", "figure_captions"):
        check(rf"\input{{generated/{f}.tex}}" in pre, f"{f}.tex is not input in the preamble")
    for t in [*TABLES, ANNEX_TABLE]:
        check(body.count(rf"\input{{generated/tables/{t}.tex}}") == 1, f"{t} must be input exactly once")
    for f in FIGURES:
        check(body.count(rf"\includegraphics[width=\linewidth]{{figures/{f}.pdf}}") == 1, f"{f} must be included exactly once")
    check(r"\bibliographystyle{IEEEtran}" in body and r"\bibliography{references}" in body, "bibliography commands missing")

    # Exact-case file check: Overleaf runs on Linux.
    for rel in re.findall(r"\\(?:input|includegraphics)(?:\[[^\]]*\])?\{([^}]*)\}", tex) + ["references.bib"]:
        check(not re.search(r"\\|^/|:|\.\.", rel), f"path is not relative to paper/: {rel}")
        parent = paper
        for part in rel.split("/"):
            names = [p.name for p in parent.iterdir()] if parent.is_dir() else []
            if not check(part in names, f"missing file (or wrong case): paper/{rel}"):
                break
            parent = parent / part

    order = [r"\begin{abstract}", r"\section{Introduction}", r"\section{Related Work}", r"\section{Benchmark and Experimental Protocol}", r"\section{Experimental Results}",
             r"\section{Error Analysis and Failure Modes}", r"\section{Discussion and Threats to Validity}", r"\section{Conclusion}", r"\bibliography{references}",
             r"\renewcommand{\appendixname}{Annexure}", r"\appendices", r"\label{annex:repro}", r"\label{annex:domains}", r"\label{annex:ai}", r"\end{document}"]
    pos = [body.find(s) for s in order]
    check(-1 not in pos and pos == sorted(pos), f"sections missing or out of order: {[s for s, p in zip(order, pos) if p < 0]}")
    check(body.partition(r"\appendices")[2].count(r"\section{") == 3, "expected exactly Annexures A, B and C")


def check_syntax(tex: str, macros: dict[str, str]) -> None:
    check(tex.isascii(), "non-ASCII character in main.tex")
    hit = PLACEHOLDER.search(tex)
    check(hit is None, f"placeholder string {hit.group(0) if hit else ''}")
    stack: list[str] = []
    for kind, env in re.findall(r"\\(begin|end)\{([^}]*)\}", tex):
        if kind == "begin":
            stack.append(env)
        elif not check(stack and stack.pop() == env, f"environment nesting broken at \\end{{{env}}}"):
            break
    check(not stack, f"unclosed environments {stack}")
    bare = re.sub(r"\\[{}]", "", tex)
    depth = 0
    for ch in bare:
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            break
    check(depth == 0, "unbalanced braces")
    for para in re.split(r"\n\s*\n", tex):
        n = len(re.findall(r"(?<!\\)\$", para))
        check(n % 2 == 0 and r"$$" not in para, f"unbalanced $ in: {para.strip()[:60]}")
        check(depth != 0 or sum((c == "{") - (c == "}") for c in re.sub(r"\\[{}]", "", para)) == 0 or r"\author" in para or r"\begin{document}" in para or "IEEE" in para,
              f"brace group spans a paragraph: {para.strip()[:60]}")
    used = set(re.findall(r"\\([A-Za-z]+)", tex))
    unknown = {u for u in used if not (u in KNOWN or u in DERIVED or u in macros)}
    check(not unknown, f"undefined or unexpected control sequences: {sorted(unknown)}")
    text = re.sub(r"\\(?:label|ref|eqref|cite|input|url|begin|end|includegraphics(?:\[[^\]]*\])?)\{[^}]*\}", "", tex)
    text = re.sub(r"\\begin\{(equation|align)\}.*?\\end\{\1\}", "", re.sub(r"(?<!\\)\$[^$]*\$", "", tex), flags=re.S)
    text = re.sub(r"\\(?:label|ref|eqref|cite|input|url|includegraphics(?:\[[^\]]*\])?)\{[^}]*\}|#\d", "", text)
    bad = re.search(r".{0,30}(?<!\\)[_^#].{0,20}", text)
    check(bad is None, f"unescaped special character outside math: {bad.group(0) if bad else ''}")
    for tab in re.finditer(r"\\begin\{tabular\}\{", tex):
        stop = matched(tex, tab.end() - 1)
        spec = re.sub(r"p\{(?:[^{}]|\{[^{}]*\})*\}", "p", tex[tab.end(): stop - 1])
        inner = tex[stop: tex.index(r"\end{tabular}", stop)]
        for raw in inner.split(r"\\"):
            line = re.sub(r"\\(?:toprule|midrule|bottomrule|addlinespace)|\\cmidrule\(lr\)\{[^}]*\}", "", raw).strip()
            if line:
                cols = len(re.findall(r"(?<!\\)&", line)) + 1 + sum(int(x) - 1 for x in re.findall(r"\\multicolumn\{(\d+)\}", line))
                check(cols == len(spec), f"table row has {cols} columns, expected {len(spec)}: {line[:50]}")
    amp = re.sub(r"\\begin\{(tabular|align)\}.*?\\end\{\1\}", "", tex, flags=re.S)
    check(re.search(r"(?<!\\)&", amp) is None, "stray & outside a table or align")


def check_references(tex: str, root: Path, tables: str) -> dict[str, int]:
    bib = (root / "paper/references.bib").read_text(encoding="utf-8")
    check(bib == (root / "docs/references.bib").read_text(encoding="utf-8"), "paper/references.bib differs from the verified docs/references.bib")
    keys = re.findall(r"^@\w+\{([^,\s]+),", bib, flags=re.M)
    check(len(keys) == len(set(keys)), "duplicate BibTeX keys")
    cited = [k.strip() for c in re.findall(r"\\cite\{([^}]*)\}", tex) for k in c.split(",")]
    check(not set(cited) - set(keys), f"undefined citations: {sorted(set(cited) - set(keys))}")
    both = tex + strip_comments(tables)
    labels = re.findall(r"\\label\{([^}]*)\}", both)
    refs = re.findall(r"\\(?:eq)?ref\{([^}]*)\}", both)
    check(len(labels) == len(set(labels)), "duplicate labels")
    check(not set(refs) - set(labels), f"undefined references: {sorted(set(refs) - set(labels))}")
    in_text = set(re.findall(r"\\(?:eq)?ref\{([^}]*)\}", tex))
    unref = [x for x in labels if x.startswith(("tab:", "fig:", "annex:")) and x not in in_text]
    check(not unref, f"floats or annexures never mentioned in the text: {unref}")
    return {"citations_total": len(cited), "references_cited": len(set(cited)), "references_in_bib": len(keys)}


def check_regenerated(root: Path) -> None:
    """Both generators must reproduce the files on disk, so nothing was edited by hand."""
    def run(module: str) -> tuple[str, dict[str, str]]:
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([sys.executable, "-m", module, "--output-dir", tmp], cwd=REPO_ROOT, capture_output=True, text=True)
            return (r.stderr[-300:] if r.returncode else ""), {p.relative_to(tmp).as_posix(): p.read_text(encoding="utf-8") for p in Path(tmp).rglob("*.tex")}

    jobs = {"src.viz.generate_latex_assets": root / "paper/generated", "src.viz.generate_annex_table": root / "paper/generated/tables"}
    with ThreadPoolExecutor(2) as pool:
        for (module, base), (err, fresh) in zip(jobs.items(), pool.map(run, jobs)):
            check(not err and fresh, f"{module} failed: {err}")
            for rel, text in fresh.items():
                check((base / rel).read_text(encoding="utf-8") == text, f"{rel} differs from a fresh regeneration")


# --------------------------------------------------------------------------- claim-evidence audit
class Facts:
    def __init__(self, root: Path) -> None:
        res = root / "results"
        self.m, self.s = load(res / "master_metrics.json"), load(res / "stat_tests.json")
        self.lat, self.err = load(res / "latency_profile.json"), load(res / "error_analysis.json")
        self.p3 = load(res / "phase3_summary.json")
        self.t = self.m["track_a_all_arms"]
        self.cfg = yaml.safe_load((root / "configs/experiment.yaml").read_text(encoding="utf-8"))
        self.labels = load(root / "data/processed/label_map.json")
        self.errata = (root / "docs/errata_log.md").read_text(encoding="utf-8")

    def mean(self, arm: str, variant: str, regime: str, metric: str) -> float:
        return self.t[arm][variant][regime][metric]["mean"]

    def test(self, metric: str, a: str, b: str, variant: str = "cal", regime: str = NEAR, family: str = "auto") -> tuple[float, float]:
        block = self.s["delong_auroc"][regime][variant] if metric == "auroc" else self.s["paired_bootstrap"][regime][variant][metric]
        c = block["pooled_clustered"][f"{a}_vs_{b}"]
        key = family if family != "auto" else ("p_holm_family6" if A1 in (a, b) else "p_holm_matched3")
        return c["delta"], c[key]

    def score(self, arm: str, regime: str, variant: str = "cal") -> dict[str, float]:
        return {k: v["auroc"]["mean"] for k, v in self.m["track_b_full_distribution"]["scoring_functions"][arm][variant][regime].items()}

    def domain(self, arm: str, metric: str, variant: str = "cal") -> dict[str, float]:
        return {d: v[metric]["mean"] for d, v in self.m["per_domain_near_ood"]["arms"][arm][variant]["domains"].items()}

    def identity_gap(self) -> float:
        sp, worst = self.m["dataset_audit"]["splits"], 0.0
        for a in ARMS:
            for v in ("raw", "cal"):
                for regime, split in ((NEAR, "test_near_ood"), (FAR, "test_far_ood")):
                    share = sp[split] / (sp[split] + sp["test_id"])
                    est = (1 - share) * self.mean(a, v, "test_id", "overconfidence_gap") + share * self.mean(a, v, regime, "mean_conf_ood")
                    worst = max(worst, abs(est - self.mean(a, v, regime, "shift_adaptive_ece_15")))
        return worst


def build_claims(f: Facts) -> list[tuple[str, str, bool, dict[str, Any], str, list[str]]]:
    """(id, statement, evidence holds, evidence, manuscript part, required text patterns)."""
    mean, test = f.mean, f.test
    p50 = {a: f.lat["arms"][a]["p50_ms"] for a in ARMS}
    vram = {a: f.lat["arms"][a]["peak_vram_gib"] for a in ARMS}
    span = {a: (min(x), max(x)) for a in ARMS for x in [[r["p50_ms"] for r in f.lat["arms"][a]["replicates"]]]}
    case = f.err["no_intent_case"]["arms"]
    yes = {a: case[a]["yes_share"]["mean"] for a in ARMS}
    no_auc = {a: case[a]["raw"]["auroc"]["per_seed"] for a in ARMS}
    below = [(a, s) for a in ARMS for s in SEEDS if no_auc[a][s] < 0.5]
    tax = f.err["arm4_invalid_taxonomy"]
    nt, ft = tax["test_near_ood"], tax["test_far_ood"]
    exact = nt["categories"]["exact_held_out_near_ood_intent"]
    own = nt["exact_held_out_matching_own_row_intent"]["count_total"]
    worst = {a: max(f.domain(a, "fpr_at_95tpr"), key=f.domain(a, "fpr_at_95tpr").get) for a in ARMS}
    held = set(f.labels["near_ood_intents"])
    sp = f.m["dataset_audit"]["splits"]
    share = sp["test_near_ood"] / (sp["test_near_ood"] + sp["test_id"])
    g4, d4 = lambda x: f"{x:.4f}", lambda x: f"{x:+.4f}"
    far32, far31, far34 = (test("auroc", A3, b, regime=FAR) for b in (A2, A1, A4))
    near32, raw32, aurc32, ece32 = test("auroc", A3, A2), test("auroc", A3, A2, "raw"), test("aurc", A3, A2), test("shift_adaptive_ece_15", A3, A2)
    near34, aurc34, ece34 = test("auroc", A3, A4), test("aurc", A3, A4), test("shift_adaptive_ece_15", A3, A4)
    ece31r, ece31, auc31, aurc31 = test("shift_adaptive_ece_15", A3, A1, "raw"), test("shift_adaptive_ece_15", A3, A1), test("auroc", A3, A1), test("aurc", A3, A1)
    acc_p = [c["p_holm_family6_exact"] for s in ("test_id", "test_lexical_shift") for c in f.s["mcnemar"][s]["pooled_clustered"].values()] if "pooled_clustered" in f.s["mcnemar"]["test_id"] and "p_holm_family6_exact" in next(iter(f.s["mcnemar"]["test_id"]["pooled_clustered"].values())) else [
        v for s in ("test_id", "test_lexical_shift") for c in f.s["mcnemar"][s]["pooled_clustered"].values() for k, v in c.items() if k.startswith("p_holm_family6")]
    near, far = {a: f.score(a, NEAR) for a in ARMS[:3]}, {a: f.score(a, FAR) for a in ARMS[:3]}
    best = lambda d: max(d, key=d.get)
    val_gap = {a: float(f.p3["arms"][a]["val_acc"].split("+")[0]) - mean(a, "raw", "test_id", "accuracy") for a in ARMS}
    lex_gap = {a: mean(a, "raw", "test_id", "accuracy") - mean(a, "raw", "test_lexical_shift", "accuracy") for a in ARMS}
    conf = {a: mean(a, "cal", NEAR, "mean_conf_ood") for a in ARMS}
    rng = lambda v, r, m: (min(mean(a, v, r, m) for a in ARMS), max(mean(a, v, r, m) for a in ARMS))
    cov = {a: 100 * mean(a, "cal", NEAR, "coverage_at_5_risk") for a in ARMS}
    audit = f.m["human_lexical_audit"]
    top_todo = all(any(r["original_intent"] == "todo_list_update" and r["most_frequent_prediction"] == "todo_list" for r in f.err["top5_high_confidence_near_ood_failures"][a]["cal"]) for a in ARMS)
    proper = f.m["track_b_full_distribution"]["closed_set"]

    return [
        # ---- caveats required by the Phase 6 specification
        ("caveat_far_ood_reversal", "Arm 3 is significantly worse than Arm 2 on calibrated Far-OOD AUROC", far32[0] < 0 and far32[1] < 0.05,
         {"delta": far32[0], "p_holm": far32[1]}, "results", [r"reverses on Far-OOD", r"significantly worse than Arm 2 in AUROC \(" + re.escape(d4(far32[0]))]),
        ("caveat_arm2_arm3_latency_overlap", "No latency difference is claimed between Arms 2 and 3", span[A2][0] <= span[A3][1] and span[A3][0] <= span[A2][1],
         {"p50_range_ms_arm2": span[A2], "p50_range_ms_arm3": span[A3]}, "results", [r"no latency difference to report between Arms 2 and 3", r"ranges over passes overlap"]),
        ("caveat_no_to_yes_universal", "All four arms mostly map 'no' to 'yes'; only Arm 2 seed 42 is below 0.50 AUROC", min(yes.values()) > 0.5 and below == [(A2, "42")],
         {"yes_share": yes, "below_half": below, "arm2_raw_auroc": no_auc[A2]}, "errors",
         [r"All four arms predict yes", r"Only Arm 2 with seed 42", r"seed-dependent", *[re.escape(f"{no_auc[A2][s]:.3f}") for s in SEEDS], rf"{min(no_auc[A1].values()):.3f}-{max(no_auc[A1].values()):.3f}", *[re.escape(f"{100 * v:.1f}%") for v in yes.values()]]),
        ("caveat_worst_domain", "'meta' is the worst Near-OOD domain only for Arm 1; 'home' for all Qwen arms (calibrated FPR@95TPR)", worst == {A1: "meta", A2: "home", A3: "home", A4: "home"},
         {"worst_domain": worst}, "errors", [r"meta domain, which contains no, is the worst only for Arm 1", r"three Qwen3\.5 arms the worst domain is home", r"margin is small for Arms 3 and 4"]),
        ("caveat_pretraining_exposure", "Exact held-out names do not prove zero-shot generalization, because CLINC150 is public", exact["count_total"] > 0 and own <= exact["count_total"],
         {"exact_names": exact["count_total"], "match_own_intent": own, "mean_seed_share": exact["share_of_invalid"]["mean"], "pooled_share": exact["count_total"] / nt["n_invalid_total"]}, "errors",
         [r"our data cannot show that it is", r"CLINC150 is public", r"cannot rule out this exposure", rf"{exact['count_total']} of the {nt['n_invalid_total']}", rf"{100 * exact['share_of_invalid']['mean']:.1f}% as a mean over seeds", rf"{own} of these"]),
        ("caveat_shift_ece_prevalence", "Shift ECE magnitude depends on the 20% OOD share", abs(share - 0.2) < 1e-12,
         {"ood_share": share}, "all", [r"which is 20% in our Near-OOD pool", r"should not be read as a universal constant", r"depend on the 20% OOD share"]),
        ("caveat_hardware_tag", "Every latency statement is tied to the Windows PyTorch-fallback tag", f.lat["hardware_tag"] == HARDWARE_TAG and not any(f.lat["fast_kernels"].values()),
         {"hardware_tag": f.lat["hardware_tag"]}, "all", [HARDWARE_TAG + r"[\s\S]*" + HARDWARE_TAG, r"No fused linear-attention kernel was active", r"has not been run on a T4"]),
        # ---- headline claims
        ("claim_accuracy_tied", "No pair of arms differs significantly in accuracy; test tracks validation", bool(acc_p) and min(acc_p) > 0.05 and max(val_gap.values()) < 0.01 and max(lex_gap.values()) < 0.01,
         {"min_holm_p": min(acc_p, default=None), "max_val_minus_test": max(val_gap.values()), "max_id_minus_lexical": max(lex_gap.values())}, "results",
         [r"No pair of arms differs significantly in accuracy", r"within one percentage point of ID validation accuracy"]),
        ("claim_id_calibration_not_transferred", "T* repairs ID and lexical-shift ECE but not Near-OOD Shift ECE", rng("cal", "test_id", "adaptive_ece_15")[1] < 0.02 and rng("cal", "test_lexical_shift", "adaptive_ece_15")[1] < 0.02 and rng("cal", NEAR, "shift_adaptive_ece_15")[0] > 0.13,
         {"id_ece_cal": rng("cal", "test_id", "adaptive_ece_15"), "near_shift_ece_cal": rng("cal", NEAR, "shift_adaptive_ece_15")}, "results",
         [r"does not carry over to Near-OOD", "{:.3f}-{:.3f}".format(*rng("cal", "test_id", "adaptive_ece_15")), "{:.3f}-{:.3f}".format(*rng("cal", NEAR, "shift_adaptive_ece_15"))]),
        ("claim_prevalence_identity", "Shift ECE equals the prevalence-weighted confidence gap to within 0.0005 (3-seed means)", f.identity_gap() < 5e-4,
         {"max_abs_difference": f.identity_gap()}, "results", [r"three-seed mean Shift ECE of every arm, on both OOD pools, to within 0\.0005"]),
        ("claim_min_near_ood_confidence", "Mean Near-OOD confidence after scaling is at least the Arm 2 value", min(conf, key=conf.get) == A2, {"mean_conf": conf}, "conclusion", [rf"remained at {conf[A2]:.4f} or higher"]),
        ("claim_scoring_no_winner", "No score is best on both pools; energy is worst on Near-OOD for Arms 2 and 3",
         all(best(near[a]) != best(far[a]) for a in near) and best(far[A1]) == best(far[A3]) == "neg_free_energy" and best(far[A2]) == "neg_entropy" and all(near[a]["msp"] - near[a]["neg_free_energy"] > 0.02 for a in (A2, A3)) and abs(near[A1]["msp"] - near[A1]["neg_free_energy"]) < 0.001 and near[A3]["neg_entropy"] > near[A3]["msp"] and far[A3]["neg_entropy"] > far[A3]["msp"],
         {"near_auroc": near, "far_auroc": far}, "results", [r"we did not test differences between scores", r"Negative free energy is clearly worse than MSP for both Qwen classifiers", r"entropy is best for Arm 2"]),
        ("claim_arm3_vs_arm2_near", "Arm 3 beats Arm 2 on calibrated Near-OOD AUROC and AURC, not on raw AUROC, and ties on Shift ECE", near32[0] > 0 and near32[1] < 0.05 and aurc32[0] < 0 and aurc32[1] < 0.05 and raw32[1] > 0.05 and ece32[1] > 0.05,
         {"auroc": near32, "auroc_raw": raw32, "aurc": aurc32, "shift_ece": ece32}, "results", [r"AUROC changes by " + re.escape(d4(near32[0])), r"On raw scores the AUROC gain is smaller \(" + re.escape(d4(raw32[0])) + r"\) and not significant", r"Shift ECE shows no significant difference"]),
        ("claim_arm3_far_ood_other_arms", "Arm 3 also trails Arm 1 on Far-OOD; its deficit to Arm 4 is borderline", far31[0] < 0 and far31[1] < 0.05 and far34[0] < 0 and 0.01 < far34[1] < 0.05 < test("auroc", A3, A4, regime=FAR, family="p_holm_family6")[1],
         {"vs_arm1": far31, "vs_arm4": far34, "vs_arm4_family6_p": test("auroc", A3, A4, regime=FAR, family="p_holm_family6")[1]}, "results", [r"deficit to Arm 4 is borderline"]),
        ("claim_arm3_vs_arm4", "Arm 3 and Arm 4 show no significant Near-OOD ranking difference; Arm 3 has lower Shift ECE", near34[1] > 0.05 and aurc34[1] > 0.05 and ece34[0] < 0 and ece34[1] < 0.05 and max(ARMS, key=lambda a: mean(a, "cal", NEAR, "auroc")) == A4 and min(ARMS, key=lambda a: mean(a, "cal", NEAR, "fpr_at_95tpr")) == A4,
         {"auroc": near34, "aurc": aurc34, "shift_ece": ece34}, "results", [r"no significant difference in AUROC", r"Arm 4 has the best point estimates", re.escape(d4(ece34[0]))]),
        ("claim_latency_ratios", "Latency and memory ratios printed by \\fpeval match the JSON", True,
         {"arm4_over_arm3": p50[A4] / p50[A3], "arm2_over_arm1": p50[A2] / p50[A1], "arm3_over_arm1": p50[A3] / p50[A1], "vram_arm3_over_arm1": vram[A3] / vram[A1]}, "results",
         [rf"factor of about {round(p50[A4] / p50[A3], 1):g} on this hardware", rf"about {round(p50[A2] / p50[A1], 1):g} times faster than Arm 2 and {round(p50[A3] / p50[A1], 1):g} times faster than Arm 3", rf"about {round(vram[A3] / vram[A1], 1):g} times less peak memory"]),
        ("claim_schema_validity", "Arm 4 schema validity collapses under OOD shift", mean(A4, "raw", "test_id", "schema_valid_rate") > 0.99 > 0.9 > mean(A4, "raw", NEAR, "schema_valid_rate_ood") > mean(A4, "raw", FAR, "schema_valid_rate_ood"),
         {"id": mean(A4, "raw", "test_id", "schema_valid_rate"), "near": mean(A4, "raw", NEAR, "schema_valid_rate_ood"), "far": mean(A4, "raw", FAR, "schema_valid_rate_ood")}, "results",
         [rf"{100 * mean(A4, 'raw', NEAR, 'schema_valid_rate_ood'):.1f}% of Near-OOD and {100 * mean(A4, 'raw', FAR, 'schema_valid_rate_ood'):.1f}% of Far-OOD"]),
        ("claim_arm1", "Arm 1 has better raw but not better calibrated Shift ECE than Arm 3, and trails on calibrated ranking", ece31r[0] > 0 and ece31r[1] < 0.05 and ece31[1] > 0.05 and auc31[0] > 0 and auc31[1] < 0.05 and aurc31[0] < 0 and aurc31[1] < 0.05 and min(ARMS, key=lambda a: mean(a, "raw", NEAR, "shift_adaptive_ece_15")) == A1
         and not any(d < 0 and p < 0.05 for d, p in [(-test("auroc", b, A1, regime=FAR)[0], test("auroc", b, A1, regime=FAR)[1]) for b in (A2, A3, A4)]),
         {"shift_ece_raw": ece31r, "shift_ece_cal": ece31, "auroc_cal": auc31, "aurc_cal": aurc31}, "results", [r"After scaling this advantage is no longer significant", r"It trails Arm 3 on calibrated Near-OOD AUROC"]),
        ("claim_near_harder_than_far", "Near-OOD is harder than Far-OOD for every arm by AUROC and FPR@95TPR", all(mean(a, v, NEAR, "auroc") < mean(a, v, FAR, "auroc") and mean(a, v, NEAR, "fpr_at_95tpr") > mean(a, v, FAR, "fpr_at_95tpr") for a in ARMS for v in ("raw", "cal")),
         {}, "results", [r"Near-OOD is harder than Far-OOD for every arm"]),
        ("claim_coverage", "Coverage at 5% risk spans Arm 1 to Arm 4", min(cov, key=cov.get) == A1 and max(cov, key=cov.get) == A4, {"coverage_pct": cov}, "results", [rf"between {round(cov[A1]):d}% and {round(cov[A4]):d}% of the mixed Near-OOD pool"]),
        ("claim_zero_abstention", "No invalid Arm 4 output resembles an abstention", nt["categories"]["abstention_like"]["count_total"] == ft["categories"]["abstention_like"]["count_total"] == 0,
         {"n_invalid_near": nt["n_invalid_total"], "n_invalid_far": ft["n_invalid_total"], "n_invalid_total": nt["n_invalid_total"] + ft["n_invalid_total"]}, "errors", [rf"None of the {nt['n_invalid_total']} Near-OOD and {ft['n_invalid_total']:,} Far-OOD invalid outputs", r"never trained to abstain"]),
        ("claim_siblings", "Every held-out 'home' intent has a supported sibling; todo_list_update is a top-5 failure of every arm", {"reminder", "todo_list_update", "shopping_list"} <= held and not held & {"reminder_update", "todo_list", "shopping_list_update", "yes"} and {"no", "maybe"} <= held and top_todo,
         {"held_out": ["reminder", "todo_list_update", "shopping_list"], "supported": ["reminder_update", "todo_list", "shopping_list_update"]}, "errors", [r"each of its held-out intents has a supported sibling", r"five most confident failures of every arm"]),
        ("claim_human_audit", "49 of 50 rewritten utterances kept their intent", (audit["n_rows"], audit["n_preserved"]) == (50, 49), {"n_rows": audit["n_rows"], "n_preserved": audit["n_preserved"]}, "method", [r"sample of 50 rewritten utterances judged 49 of them \(98\.0%\)"]),
        ("claim_token_limit", "The 12 vs 16 token-limit mismatch affected no output", f.err["arm4_max_new_tokens_audit"]["max_observed"] <= 12 and f.err["arm4_truncation"]["n_truncated_invalid"] == 0, dict(f.err["arm4_max_new_tokens_audit"]), "method", [r"limit of 12 new tokens for Arm 4, and the runs used 16", r"longest output on any split has 8 tokens and none was truncated"]),
        ("claim_clustered_tests", "The primary test clusters by utterance", "pooled_clustered" in f.s["conventions"], {"scope": "pooled_clustered"}, "method", [r"pooled_clustered", r"Holm-Bonferroni", r"not registered externally"]),
        ("claim_annex_domains", "Annexure B statements about domain order", min(f.domain(A3, "auroc"), key=f.domain(A3, "auroc").get) == "banking" and max(f.domain(A3, "fpr_at_95tpr", "raw"), key=f.domain(A3, "fpr_at_95tpr", "raw").get) == "meta" and f.domain(A4, "fpr_at_95tpr")["home"] - f.domain(A4, "fpr_at_95tpr")["credit_cards"] < 0.01,
         {"arm4_home_minus_credit_cards": f.domain(A4, "fpr_at_95tpr")["home"] - f.domain(A4, "fpr_at_95tpr")["credit_cards"]}, "annex", [r"banking has the lowest AUROC", r"credit_cards is nearly as weak as home"]),
        ("claim_annex_proper_scores", "T* lowers NLL and Brier for Arms 1-3 on ID and lexical shift; both are higher under lexical shift", all(proper[a]["cal"][s][k]["mean"] < proper[a]["raw"][s][k]["mean"] for a in ARMS[:3] for s in ("test_id", "test_lexical_shift") for k in ("multiclass_nll", "multiclass_brier")) and all(proper[a]["cal"]["test_lexical_shift"][k]["mean"] > proper[a]["cal"]["test_id"][k]["mean"] for a in ARMS[:3] for k in ("multiclass_nll", "multiclass_brier")),
         {}, "annex", [r"Temperature scaling lowers NLL, Brier score and adaptive ECE for Arms 1-3"]),
        ("claim_annex_no_intent", "Arm 4 has the highest 'no' AUROC for every seed and variant and the lowest 'yes' share", all(max(ARMS, key=lambda a: case[a][v]["auroc"]["per_seed"][s]) == A4 for v in ("raw", "cal") for s in SEEDS) and min(yes, key=yes.get) == A4 and yes[A4] > 2 / 3, {"arm4_yes_share": yes[A4]}, "annex", [r"Arm 4 has the highest AUROC in every column"]),
    ]


OVERCLAIMS = [
    r"\bArm 3 (?:is|was) (?:faster|slower) than Arm 2", r"\bArm 2 (?:is|was) (?:faster|slower) than Arm 3", r"\bproves?\b", r"state[- ]of[- ]the[- ]art", r"\bguarantees?\b", r"\bunprecedented\b",
    r"\bgroundbreaking\b", r"\bfor the first time\b", r"\bstatistically equivalent\b", r"\bsignificantly (?:faster|slower)\b", r"\bdramatically\b", r"\bclearly demonstrates?\b",
]


def literal_registry(f: Facts) -> dict[str, tuple[str, bool]]:
    """Numbers that may be typed in main.tex, each confirmed against its source file."""
    c, inv, d, sw = f.cfg, f.cfg["training_invariants"], f.m["dataset_audit"], f.lat["software"]
    lr = {k: v["learning_rate"] for k, v in c["models"].items()}
    qwen_lr = {v for k, v in lr.items() if not k.startswith("arm1")}
    tests = {"1{,}000": ("configs/experiment.yaml:bootstrap_resamples", c["reproducibility"]["bootstrap_resamples"] == 1000)}
    ds, leak = c["dataset"], d["leakage"]
    tests |= {
        "120": ("configs/experiment.yaml:num_id_classes", ds["num_id_classes"] == 120), "30": ("configs/experiment.yaml:num_near_ood_classes; hw_t4_16gb.yaml:warmup", ds["num_near_ood_classes"] == 30),
        "150": ("configs/experiment.yaml:num_domains x intents_per_domain_total", ds["num_domains"] * ds["intents_per_domain_total"] == 150),
        "38": ("data/dataset_audit.json:leakage", leak["upstream_raw_cross_split_unique"] == 38), "51": ("data/dataset_audit.json:leakage", leak["eval_rows_swapped_with_unique_train"] == 51),
        "42": ("configs/experiment.yaml:all_seeds, split_seed", c["reproducibility"]["all_seeds"][0] == ds["split_seed"] == 42), "1337": ("configs/experiment.yaml:all_seeds", c["reproducibility"]["all_seeds"][1] == 1337), "2026": ("configs/experiment.yaml:all_seeds; year", c["reproducibility"]["all_seeds"][2] == 2026),
        "20": ("OOD share of the Near-OOD pool (%); 20 bibliography entries; 20 December", d["splits"]["test_near_ood"] * 5 == d["splits"]["test_near_ood"] + d["splits"]["test_id"]), "19": ("date, docs/ai_disclosure_log.md", True),
        "15": ("configs/experiment.yaml:adaptive_ece_15bin", "adaptive_ece_15bin" in c["metrics"]["closed_set_metrics"]), "32": ("configs/experiment.yaml:effective_batch_size, lora_alpha", inv["effective_batch_size"] == inv["lora"]["lora_alpha"] == 32),
        "16": ("configs/experiment.yaml:lora.r; run metadata:micro_batch_size", inv["lora"]["r"] == 16), "12": ("cached runs = 4 arms x 3 seeds", 4 * len(c["reproducibility"]["all_seeds"]) == 12), "10": ("power of ten in learning rates", True),
        "95": ("FPR@95TPR definition", True), "100": ("percentage conversion", True), "300": ("configs/hw_t4_16gb.yaml:timed_iters", "300" in (REPO_ROOT / "configs/hw_t4_16gb.yaml").read_text(encoding="utf-8")),
        "493": ("course code", True), "35": ("group number", True), "2023506": ("registration number", True), "2023903": ("registration number", True),
        "96.9": ("docs/errata_log.md:E1 (Larson et al., Table 2)", "96.9%`** in-scope accuracy / **`40.3%" in f.errata), "40.3": ("docs/errata_log.md:E1 (Larson et al., Table 2)", "40.3%" in f.errata),
        "0.05": ("configs/experiment.yaml:lora_dropout; docs/PROTOCOL.md:alpha", inv["lora"]["lora_dropout"] == 0.05), "0.01": ("configs/experiment.yaml:weight_decay", inv["weight_decay"] == 0.01), "0.06": ("configs/experiment.yaml:warmup_ratio", inv["warmup_ratio"] == 0.06),
        "1.0": ("configs/experiment.yaml:max_grad_norm", inv["max_grad_norm"] == 1.0), "0.20": ("data/dataset_audit.json:splits", d["splits"]["test_near_ood"] / (d["splits"]["test_near_ood"] + d["splits"]["test_id"]) == 0.2),
        "0.0005": ("recomputed: largest Shift ECE identity error", f.identity_gap() < 5e-4), "0.5": ("chance-level AUROC", True),
        "3.12.11": ("results/latency_profile.json:software", sw["python"] == "3.12.11"), "2.14.1": ("results/latency_profile.json:software", sw["torch"].startswith("2.14.1")), "13.0": ("results/latency_profile.json:software", sw["cuda"] == "13.0"),
        "5.27.1": ("results/latency_profile.json:software", sw["transformers"] == "5.27.1"), "0.22.0": ("results/latency_profile.json:software", sw["peft"] == "0.22.0"), "5.5": ("AI model name, docs/ai_disclosure_log.md", True),
    }
    check(set(lr.values()) == {5e-5, 2e-4} and qwen_lr == {2e-4} and inv["epochs"] == 5, "Table of settings disagrees with configs/experiment.yaml")
    return tests


def typed_numbers(tex: str) -> list[tuple[str, str]]:
    """Numbers of two or more digits or with a decimal point that are typed in main.tex."""
    body = tex.partition(r"\begin{document}")[2] + "\n" + "\n".join(re.findall(r"\\newcommand\{\\NearShare\}.*", tex))
    body = re.sub(r"\\begin\{tabular\}\{", "{", body)
    body = re.sub(r"p\{0\.\d+\\textwidth\}|\\(?:label|ref|eqref|cite|input|url|includegraphics|vspace|setlength)(?:\[[^\]]*\])?\{[^}]*\}(?:\{\d+pt\})?|Qwen3\.5(?:-0\.8B)?|CLINC150|round\([^)]*\)", lambda m: " " * len(m[0]), body)
    return [(m[0], body[max(0, m.start() - 35): m.end() + 25].replace("\n", " ")) for m in re.finditer(r"(?<![\w.])\d+(?:\{,\}\d+)?(?:\.\d+)*(?![\w])", body) if len(m[0]) > 1]


def audit_claims(tex: str, macros: dict[str, str], root: Path) -> dict[str, Any]:
    f = Facts(root)
    between = lambda a, b: tex[tex.index(a): tex.index(b)]
    flat = lambda x: re.sub(r"\s+", " ", render(x, macros))
    parts = {
        "method": flat(between(r"\label{sec:method}", r"\label{sec:results}")), "results": flat(between(r"\label{sec:results}", r"\label{sec:errors}")),
        "errors": flat(between(r"\label{sec:errors}", r"\label{sec:discussion}")), "conclusion": flat(between(r"\label{sec:conclusion}", r"\bibliographystyle")),
        "annex": flat(between(r"\label{annex:repro}", r"\end{document}")), "all": flat(between(r"\begin{abstract}", r"\end{document}")),
    }
    rows = []
    for cid, statement, holds, evidence, part, patterns in build_claims(f):
        missing = [p for p in patterns if not re.search(p, parts[part])]
        check(holds, f"claim {cid}: the results no longer support it")
        check(not missing, f"claim {cid}: text not found in {part}: {missing}")
        rows.append({"id": cid, "statement": statement, "manuscript_part": part, "evidence": evidence, "evidence_holds": bool(holds), "text_found": not missing})

    over = [m.group(0) for p in OVERCLAIMS for m in re.finditer(p, parts["all"], flags=re.I)]
    check(not over, f"overclaiming phrases: {over}")

    registry = literal_registry(f)
    found = typed_numbers(tex)
    unknown = [(n, ctx) for n, ctx in found if n not in registry]
    check(not unknown, f"typed numbers without a registered source: {unknown[:6]}")
    wrong = [n for n, (_, ok) in registry.items() if not ok]
    check(not wrong, f"registered numbers that no longer match their source: {wrong}")
    values = {v for k, v in macros.items() if k.startswith("Res") and re.fullmatch(r"\d\.\d{3,}|\d{2,3}\.\d+", v)}
    typed_results = sorted({n for n, _ in found} & values - set(registry))
    check(not typed_results, f"result values typed by hand: {typed_results}")
    used = sorted({n for n, _ in found})
    return {
        "claim_evidence_audit": "PASS", "generated_by": "scripts/gate_6.py", "method": "evidence recomputed from results/*.json; text matched in the rendered manuscript",
        "n_claims": len(rows), "claims": rows, "overclaiming_phrases_found": over,
        "typed_numbers": {"n_occurrences": len(found), "unregistered": [n for n, _ in unknown], "registry": {n: registry[n][0] for n in used if n in registry}},
    }


# --------------------------------------------------------------------------- compile
def compile_paper(root: Path) -> dict[str, Any]:
    tool = next((t for t in ("latexmk", "pdflatex") if shutil.which(t)), None)
    if tool is None:
        guide = root / "paper/OVERLEAF_BUILD.md"
        text = guide.read_text(encoding="utf-8") if guide.exists() else ""
        check(all(s in text for s in ("pdfLaTeX", "main.tex", "references.bib")), "no LaTeX compiler found and paper/OVERLEAF_BUILD.md is missing or incomplete")
        return {"latex_compiled": False, "page_count": None}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "paper"
        shutil.copytree(root / "paper", work)
        flags = ["-interaction=nonstopmode", "-halt-on-error"]
        steps = [["latexmk", "-pdf", *flags, "main.tex"]] if tool == "latexmk" else [["pdflatex", *flags, "main.tex"], ["bibtex", "main"], ["pdflatex", *flags, "main.tex"], ["pdflatex", *flags, "main.tex"]]
        for cmd in steps:
            r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, errors="replace")
            if not check(r.returncode == 0, f"{cmd[0]} failed: {r.stdout[-600:]}"):
                return {"latex_compiled": False, "page_count": None}
        log = (work / "main.log").read_text(encoding="utf-8", errors="replace")
        check(not re.search(r"(?:Citation|Reference) .{1,80} undefined|There were undefined", log), "undefined citations or references in main.log")
        pages = re.search(r"Output written on main\.pdf \((\d+) page", log)
        return {"latex_compiled": True, "page_count": int(pages[1]) if pages else None}


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 6 verification gate")
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="repository copy to check (for tamper tests)")
    ap.add_argument("--print-text", action="store_true", help="print the rendered manuscript text and exit")
    args = ap.parse_args()
    root = args.root.resolve()
    audit_path, summary_path = root / "results/claim_evidence_audit.json", root / "results/phase6_summary.json"
    audit: dict[str, Any] = {}
    info: dict[str, Any] = {}
    try:
        gen = root / "paper/generated"
        raw = "".join((gen / f).read_text(encoding="utf-8") for f in ("metrics_macros.tex", "figure_captions.tex"))
        macros = dict(re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}(?:% src=.*)?$", raw, flags=re.M))
        tex = strip_comments((root / "paper/main.tex").read_text(encoding="utf-8"))
        macros["NearShare"] = re.search(r"\\newcommand\{\\NearShare\}\{([\d.]+)\}", tex)[1]
        if args.print_text:
            print(render(tex.partition(r"\maketitle")[2], macros))
            return 0
        tables = "".join((gen / f"tables/{t}.tex").read_text(encoding="utf-8") for t in [*TABLES, ANNEX_TABLE])
        check_structure(tex, root)
        check_syntax(tex, macros)
        cites = check_references(tex, root, tables)
        check_regenerated(root)
        audit = audit_claims(tex, macros, root)
        build = compile_paper(root)
        words = lambda a, b: len(re.findall(r"[A-Za-z0-9][\w.%'/+-]*", render(tex[tex.index(a): tex.index(b)], macros)))
        calls = re.findall(r"\\(Res[A-Za-z]+|FigCaption[A-Za-z]+)", tex)
        info = {
            "gate_6_status": "PASS",
            "words": {"abstract": words(r"\begin{abstract}", r"\end{abstract}"), "main_body": words(r"\section{Introduction}", r"\begingroup"), "annexures": words(r"\appendices", r"\end{document}")},
            **cites,
            "macro_invocations": {"total": len(calls), "distinct": len(set(calls))},
            "tables": {"generated": len(TABLES) + 1, "in_main_tex": tex.count(r"\begin{table*}")},
            "figures": len(FIGURES),
            **build,
            "claims_checked": audit["n_claims"],
            "typed_numbers_unregistered": len(audit["typed_numbers"]["unregistered"]),
            "claim_evidence_audit": "PASS",
        }
    except Exception as exc:  # malformed or missing input must fail the gate, not crash it
        check(False, f"{type(exc).__name__}: {exc}")

    if not errors:
        audit_path.write_text(json.dumps(audit, indent=1) + "\n", encoding="utf-8", newline="\n")
        text = json.dumps(info, indent=1) + "\n"
        if check(len(text.encode()) < 2048, f"summary is {len(text.encode())} bytes"):
            summary_path.write_text(text, encoding="utf-8", newline="\n")
    if errors:
        for p in (audit_path, summary_path):
            p.unlink(missing_ok=True)  # never leave a stale PASS behind
        print(f"GATE 6: FAIL ({len(errors)} error(s))")
        return 1
    print(f"GATE 6: PASS | {info['claims_checked']} claims | {info['macro_invocations']['total']} macro calls | {info['references_cited']} references cited | compiled: {info['latex_compiled']} | summary {summary_path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
