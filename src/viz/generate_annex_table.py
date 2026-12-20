#!/usr/bin/env python3
"""Phase 6 annexure table: results/master_metrics.json -> paper/generated/tables/tab6_annex_per_domain.tex.

Kept apart from `generate_latex_assets.py` so that the locked Phase 5 outputs stay byte-identical.

Usage: .venv/Scripts/python.exe -m src.viz.generate_annex_table
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.viz.common import ARM_SHORT, ARMS, GENERATED_DIR, load_inputs
from src.viz.generate_latex_assets import bold, float_env, num, row, tabular, tt

NAME = "tab6_annex_per_domain.tex"


def table_per_domain(master: dict[str, Any]) -> str:
    cells = {a: master["per_domain_near_ood"]["arms"][a]["cal"]["domains"] for a in ARMS}
    domains = sorted(master["per_domain_near_ood"]["n_per_domain"])
    worst_fpr = {a: max(domains, key=lambda d: cells[a][d]["fpr_at_95tpr"]["mean"]) for a in ARMS}
    worst_auroc = {a: min(domains, key=lambda d: cells[a][d]["auroc"]["mean"]) for a in ARMS}

    def cell(leaf: dict[str, float], mark: bool) -> str:
        mean = num(leaf["mean"], 3)
        return f"{bold(mean) if mark else mean} $\\pm$ {num(leaf['std'], 3)}"

    rows = [
        row("", r"\multicolumn{4}{c}{FPR@95TPR $\downarrow$}", r"\multicolumn{4}{c}{AUROC $\uparrow$}"),
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        row("Domain", *[ARM_SHORT[a] for a in ARMS], *[ARM_SHORT[a] for a in ARMS]),
        r"\midrule",
    ]
    for d in domains:
        fpr = [cell(cells[a][d]["fpr_at_95tpr"], worst_fpr[a] == d) for a in ARMS]
        auroc = [cell(cells[a][d]["auroc"], worst_auroc[a] == d) for a in ARMS]
        rows.append(row(tt(d), *fpr, *auroc))
    n = set(master["per_domain_near_ood"]["n_per_domain"].values())
    assert n == {90}, f"unexpected rows per domain: {n}"
    note = (
        "Temperature-scaled confidence, mean $\\pm$ sample SD over 3 seeds. Each domain has 3 held-out intents with "
        "30 test queries each, scored against the full ID test set. Bold marks the \\emph{worst} domain of each arm. "
        "Differences between domains were not tested for significance."
    )
    text = float_env("tab:domains", "Near-OOD Detection per Domain", tabular("lcccccccc", rows), note)
    return text.replace("src/viz/generate_latex_assets.py", "src/viz/generate_annex_table.py")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, default=GENERATED_DIR / "tables")
    out = ap.parse_args().output_dir / NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table_per_domain(load_inputs()["master"]), encoding="utf-8", newline="\n")
    print(f"{out.name}: {out.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
