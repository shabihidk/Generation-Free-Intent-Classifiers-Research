#!/usr/bin/env python3
"""Phase 5 vector figures from the locked JSON results and prediction caches.

Writes `results/figures/fig*.pdf` + 300-DPI `.png` previews and copies each PDF to
`paper/figures/`. Every printed number comes from JSON. Reliability and risk-coverage
curves are recomputed from the caches and must reproduce the stored metrics exactly.
PDF dates are omitted, so a rerun gives identical files.

Usage: .venv/Scripts/python.exe -m src.viz.generate_figures
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration import metrics as M
from src.eval.cache import SEEDS, CachedRun, load_tie_keys
from src.eval.error_analysis import CATEGORIES
from src.viz.common import (
    ARM_COLOR,
    ARM_LINE,
    ARM_MARKER,
    ARM_NAME,
    ARM_SHORT,
    ARMS,
    FAR,
    MATCHED_PAIRS,
    NEAR,
    PAPER_FIG_DIR,
    RESULT_FIG_DIR,
    load_inputs,
    test_cell,
)

WIDTH = 7.16  # IEEE two-column text width in inches
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "axes.axisbelow": True,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.5,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
}
# Colours for conditions and categories avoid the four arm colours.
COND_STYLE = {
    "ID (raw)": {"color": "#FFFFFF", "hatch": "////", "marker": "o"},
    "ID (T*)": {"color": "#999999", "hatch": None, "marker": "s"},
    "Lexical shift (T*)": {"color": "#56B4E9", "hatch": None, "marker": "^"},
    "Near-OOD shift (T*)": {"color": "#E69F00", "hatch": None, "marker": "D"},
}
CATEGORY_STYLE = dict(
    zip(
        CATEGORIES,
        [("Exact held-out intent name", "#56B4E9", None), ("Abstention-like text", "#FFFFFF", "xxx"), ("Plausible invented intent", "#E69F00", None), ("Other", "#000000", None)],
    )
)


def pval(p: float) -> str:
    if p >= 0.00095:
        return f"{p:.3f}"
    mant, exp = f"{p:.1e}".split("e")
    return rf"{mant}$\times$10$^{{{int(exp)}}}$"


def short_name(arm: str) -> str:
    return ARM_NAME[arm].replace(": ", " (").replace("Qwen ", "") + ")"


def two_line_name(arm: str) -> str:
    return ARM_NAME[arm].replace(": ", "\n").replace("Qwen ", "")


def contrast_text(rgba: tuple[float, ...]) -> str:
    """Black or white, whichever has the higher WCAG contrast on this background."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    return "black" if 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] > 0.179 else "white"


class Curves:
    """Reliability and risk-coverage curves from the caches, checked against master_metrics.json."""

    def __init__(self, master: dict[str, Any]) -> None:
        self.track = master["track_a_all_arms"]
        self.ties = load_tie_keys()
        self.runs = {(a, s): CachedRun(a, s) for a in ARMS for s in SEEDS}

    def pool(self, arm: str, seed: int, splits: list[str], variant: str) -> tuple[np.ndarray, ...]:
        views = [self.runs[arm, seed].view(sp, variant) for sp in splits]
        return (*[np.concatenate([getattr(v, k) for v in views]) for k in ("conf", "rank", "correct")], np.concatenate([self.ties[sp] for sp in splits]))

    def reliability(self, arm: str, splits: list[str], variant: str, regime: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
        """Mean confidence and correctness per equal-mass bin, averaged over the 3 seeds."""
        confs, accs = [], []
        for seed in SEEDS:
            conf, rank, correct, tie = self.pool(arm, seed, splits, variant)
            bins = np.array_split(M.descending_order(rank, tie)[::-1], M.N_BINS)
            c, a, w = (np.array(x) for x in zip(*[(conf[b].mean(), correct[b].mean(), len(b)) for b in bins]))
            stored = self.track[arm][variant][regime][metric]["per_seed"][str(seed)]
            assert abs(np.sum(w * np.abs(a - c)) / w.sum() - stored) < 1e-9, (arm, variant, regime)
            confs.append(c)
            accs.append(a)
        return np.mean(confs, axis=0), np.mean(accs, axis=0)

    def risk(self, arm: str, variant: str) -> np.ndarray:
        """Selective risk at k = 1..N on ID + Near-OOD, one row per seed."""
        out = []
        for seed in SEEDS:
            _, rank, correct, tie = self.pool(arm, seed, ["test_id", "test_near_ood"], variant)
            err = 1.0 - correct[M.descending_order(rank, tie)]
            curve = np.cumsum(err) / np.arange(1, len(err) + 1)
            assert abs(curve.mean() - self.track[arm][variant][NEAR]["aurc"]["per_seed"][str(seed)]) < 1e-9
            out.append(curve)
        return np.array(out)

    def oracle(self) -> np.ndarray:
        """Mean oracle risk curve over arms and seeds (all correct ID predictions ranked first)."""
        out = []
        for arm in ARMS:
            for seed in SEEDS:
                correct = self.pool(arm, seed, ["test_id", "test_near_ood"], "raw")[2]
                k = np.arange(1, len(correct) + 1)
                out.append(np.maximum(0.0, k - correct.sum()) / k)
        return np.mean(out, axis=0)


# ------------------------------------------------------------------ figures
def fig1_shift_reliability_collapse(d: dict[str, Any], curves: Curves) -> plt.Figure:
    track = d["master"]["track_a_all_arms"]
    conds = {
        "ID (raw)": (["test_id"], "raw", "test_id", "adaptive_ece_15"),
        "ID (T*)": (["test_id"], "cal", "test_id", "adaptive_ece_15"),
        "Lexical shift (T*)": (["test_lexical_shift"], "cal", "test_lexical_shift", "adaptive_ece_15"),
        "Near-OOD shift (T*)": (["test_id", "test_near_ood"], "cal", NEAR, "shift_adaptive_ece_15"),
    }
    fig = plt.figure(figsize=(WIDTH, 5.3), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[1.15, 1])
    ax = fig.add_subplot(grid[0, :])
    width = 0.2
    for j, (name, (_, v, regime, metric)) in enumerate(conds.items()):
        st = COND_STYLE[name]
        leaves = [track[a][v][regime][metric] for a in ARMS]
        x = np.arange(len(ARMS)) + (j - 1.5) * width
        means = [le["mean"] for le in leaves]
        sds = [le["std"] for le in leaves]
        ax.bar(x, means, width * 0.92, yerr=sds, color=st["color"], hatch=st["hatch"], edgecolor="black", linewidth=0.7, error_kw={"lw": 0.8, "capsize": 2}, label=name)
        for xi, m, s in zip(x, means, sds):
            ax.text(xi, m + s + 0.003, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(ARMS)), [ARM_NAME[a] for a in ARMS])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("15-bin Adaptive ECE")
    ax.set_ylim(0, 0.195)
    ax.grid(axis="y")
    ax.legend(ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.6, handlelength=1.6)
    for i, arm in enumerate(ARMS):
        axr = fig.add_subplot(grid[1, i])
        axr.plot([0, 1], [0, 1], color="#666666", lw=0.8, ls=(0, (4, 3)))
        for name, (splits, v, regime, metric) in conds.items():
            st = COND_STYLE[name]
            c, a = curves.reliability(arm, splits, v, regime, metric)
            axr.plot(c, a, color="#000000" if st["color"] == "#FFFFFF" else st["color"], lw=1.0, ls="--" if st["hatch"] else "-", marker=st["marker"], ms=4, mfc=st["color"], mec="black", mew=0.5)
        axr.set(xlim=(0, 1.04), ylim=(0, 1.04), xlabel="Stated confidence", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], aspect="equal")
        axr.set_title(ARM_NAME[arm], fontsize=8.5)
        axr.grid(True)
        if i == 0:
            axr.set_ylabel("Observed correctness")
            axr.text(0.06, 0.9, "underconfident", fontsize=7.5, color="#444444")
            axr.text(0.98, 0.05, "overconfident", fontsize=7.5, color="#444444", ha="right")
        else:
            axr.set_yticklabels([])
    return fig


def fig2_risk_coverage_near_ood(d: dict[str, Any], curves: Curves) -> plt.Figure:
    track = d["master"]["track_a_all_arms"]
    oracle = curves.oracle()
    cov = np.arange(1, len(oracle) + 1) / len(oracle)
    show = np.unique(np.concatenate([np.arange(0, len(cov), 5), [len(cov) - 1]]))  # drawing only; metrics use every point
    cov, oracle = cov[show], oracle[show]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.6), sharey=True, layout="constrained")
    for ax, v, title in zip(axes, ("raw", "cal"), ("Raw confidence", "Temperature-scaled (T*)")):
        for arm in ARMS:
            risk = curves.risk(arm, v)
            m, s = risk.mean(axis=0)[show], risk.std(axis=0, ddof=1)[show]
            leaf = track[arm][v][NEAR]
            label = f"{short_name(arm)}: {leaf['aurc']['mean']:.4f} / {leaf['e_aurc']['mean']:.4f}"
            ax.fill_between(cov, m - s, m + s, color=ARM_COLOR[arm], alpha=0.13, lw=0)
            ax.plot(cov, m, color=ARM_COLOR[arm], ls=ARM_LINE[arm], marker=ARM_MARKER[arm], markevery=(60 + 22 * ARMS.index(arm), 140), ms=4.5, mec="white", mew=0.4, label=label)
        ax.plot(cov, oracle, color="black", lw=1.1, ls=(0, (1, 1)), label="Oracle (mean over arms)")
        ax.set(title=title, xlabel="Coverage (share of queries answered)", xlim=(0, 1), ylim=(0, 0.24))
        ax.grid(True)
        ax.legend(loc="upper left", title="AURC / E-AURC", title_fontsize=8, alignment="left", handlelength=3.2)
    axes[0].set_ylabel("Selective risk (error rate on answered)")
    return fig


def fig3_ood_discrimination_ablation(d: dict[str, Any], _: Curves) -> plt.Figure:
    master = d["master"]
    scoring, track = master["ablations"]["scoring_function"], master["track_a_all_arms"]["arm4_qwen_ar"]
    shapes = {"msp": ("o", "MSP / Arm 4 sequence confidence"), "neg_entropy": ("s", "Negative entropy"), "neg_free_energy": ("^", "Negative free energy")}
    aux = {"neg_entropy": "neg_first_tok_entropy", "neg_free_energy": "neg_first_tok_energy"}
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.0), sharex=True, sharey="row", layout="constrained")
    for row, (metric, ylabel) in enumerate([("auroc", "AUROC (higher is better)"), ("fpr_at_95tpr", "FPR@95TPR (lower is better)")]):
        for ax, rg, title in zip(axes[row], (NEAR, FAR), ("ID + Near-OOD", "ID + Far-OOD")):
            for i, arm in enumerate(ARMS):
                for j, (key, (mk, _label)) in enumerate(shapes.items()):
                    hollow = arm == "arm4_qwen_ar" and key != "msp"
                    if arm != "arm4_qwen_ar":
                        leaf = scoring[arm]["cal"][rg][key][metric]
                    elif hollow:
                        leaf = scoring["arm4_auxiliary_first_token"][rg][aux[key]][metric]
                    else:
                        leaf = track["cal"][rg][metric]
                    ax.errorbar(i + (j - 1) * 0.24, leaf["mean"], yerr=leaf["std"], fmt=mk, ms=6.5, color=ARM_COLOR[arm], mfc="white" if hollow else ARM_COLOR[arm], mew=1.3, capsize=2.5, elinewidth=1.0)
            ax.grid(axis="y")
            ax.set_xlim(-0.55, 3.55)
            if row == 0:
                ax.set_title(title)
                c = test_cell(d["stats"], "auroc", rg, "cal", MATCHED_PAIRS[0])
                word = "gain" if c["delta"] > 0 else "dip"
                y = 0.9925
                ax.plot([0.76, 0.76, 1.76, 1.76], [y - 0.002, y, y, y - 0.002], color="black", lw=0.8)
                ax.text(1.26, y + 0.001, f"Arm 3 {word}: {c['delta']:+.4f} (Holm p = {pval(c['p_holm'])})".replace("-0", "\u22120"), ha="center", va="bottom", fontsize=8)
    axes[0, 0].set_ylim(0.893, 1.001)
    axes[1, 0].set_ylim(0, None)
    axes[0, 0].set_ylabel("AUROC (higher is better)")
    axes[1, 0].set_ylabel("FPR@95TPR (lower is better)")
    for ax in axes[1]:
        ax.set_xticks(range(len(ARMS)), [two_line_name(a) for a in ARMS])
    handles = [Line2D([], [], marker=mk, ls="", color="#444444", ms=6, label=lb) for mk, lb in shapes.values()]
    handles.append(Line2D([], [], marker="s", ls="", color="#444444", mfc="white", mew=1.3, ms=6, label="Hollow: Arm 4 first token (auxiliary, raw)"))
    fig.legend(handles=handles, loc="outside lower center", ncols=2, columnspacing=2.0)
    return fig


def fig4_per_domain_near_ood_heatmap(d: dict[str, Any], _: Curves) -> plt.Figure:
    per, case = d["master"]["per_domain_near_ood"]["arms"], d["errors"]["no_intent_case"]
    domains = list(per[ARMS[0]]["cal"]["domains"])
    fpr, conf = (np.array([[per[a]["cal"]["domains"][dom][k]["mean"] for a in ARMS] for dom in domains]) for k in ("fpr_at_95tpr", "mean_near_ood_conf"))
    order = np.argsort(-fpr.mean(axis=1))
    domains, fpr, conf = [domains[i] for i in order], fpr[order], conf[order]
    fig, ax = plt.subplots(figsize=(WIDTH, 4.9), layout="constrained")
    mesh = ax.pcolormesh(fpr, cmap="Blues", vmin=0, vmax=np.ceil(fpr.max() * 10) / 10, edgecolors="white", linewidth=1.2)
    for i in range(len(domains)):
        for j in range(len(ARMS)):
            ax.text(j + 0.5, i + 0.5, f"{fpr[i, j]:.2f}  ({conf[i, j]:.2f})", ha="center", va="center", fontsize=9, color=contrast_text(mesh.cmap(mesh.norm(fpr[i, j]))))
    k = domains.index(case["domain"])
    ax.add_patch(Rectangle((0.02, k + 0.03), len(ARMS) - 0.04, 0.94, fill=False, ec="#D55E00", lw=2.2))
    labels = [x.replace("_", " ") for x in domains]
    labels[k] += f"\n(held-out \"{case['intent']}\" \u2192 \"yes\")"
    ax.set_yticks(np.arange(len(domains)) + 0.5, labels)
    ax.set_xticks(np.arange(len(ARMS)) + 0.5, [two_line_name(a) for a in ARMS])
    ax.get_yticklabels()[k].set(color="#A84300", fontweight="bold")
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    bar = fig.colorbar(mesh, ax=ax, shrink=0.85, pad=0.02, label="Near-OOD FPR@95TPR (T*)")
    bar.solids.set(rasterized=False, edgecolor="face")  # keep the PDF fully vector
    ax.set_xlabel("Cell: FPR@95TPR (mean confidence on held-out queries)")
    return fig


def fig5_latency_safety_pareto(d: dict[str, Any], _: Curves) -> plt.Figure:
    lat, track = d["latency"], d["master"]["track_a_all_arms"]
    fig, ax = plt.subplots(figsize=(WIDTH, 4.0), layout="constrained")
    pts = {a: (lat["arms"][a]["p50_ms"], track[a]["cal"][NEAR]["auroc"]["mean"]) for a in ARMS}
    front = sorted(p for p in pts.values() if not any(q[0] <= p[0] and q[1] >= p[1] and q != p for q in pts.values()))
    ax.plot(*zip(*front), color="#999999", lw=1.0, ls=(0, (4, 3)), zorder=1, label="Pareto front of the means")
    place = {"arm1_modernbert": (14, -16, "left"), "arm2_qwen_head": (18, -12, "left"), "arm3_qwen_typed": (-14, 27, "right"), "arm4_qwen_ar": (0, 47, "center")}
    for arm in ARMS:
        e, leaf = lat["arms"][arm], track[arm]["cal"][NEAR]["auroc"]
        reps = [r["p50_ms"] for r in e["replicates"]]
        x, y = pts[arm]
        ax.errorbar(x, y, xerr=[[x - min(reps)], [max(reps) - x]], yerr=leaf["std"], fmt="none", ecolor=ARM_COLOR[arm], elinewidth=1.4, capsize=3, zorder=2)
        ax.scatter(x, y, s=190 * e["peak_vram_gib"], color=ARM_COLOR[arm], marker=ARM_MARKER[arm], edgecolor="black", linewidth=0.7, zorder=3)
        dx, dy, ha = place[arm]
        text = f"{ARM_NAME[arm]}\n{x:.1f} ms, AUROC {y:.4f}, {e['peak_vram_gib']:.2f} GiB"
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=8.5)
    ax.set_xscale("log")
    ticks = [20, 50, 100, 200, 400]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set(xlim=(17, 560), ylim=(0.912, 0.960), xlabel=f"Median latency p50 (ms, log scale, batch size {lat['batch_size']})", ylabel="Near-OOD AUROC (T*)")
    ax.grid(True)
    ax.legend(loc="upper left")
    stamp = f"{lat['hardware_tag']}\nbars: p50 range over {lat['n_replicates']} passes; AUROC SD over {len(SEEDS)} seeds; marker area proportional to peak VRAM"
    ax.text(0.99, 0.02, stamp, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#333333")
    return fig


def fig6_arm4_invalid_taxonomy(d: dict[str, Any], _: Curves) -> plt.Figure:
    tax = d["errors"]["arm4_invalid_taxonomy"]
    splits = {"test_near_ood": "Near-OOD", "test_far_ood": "Far-OOD"}
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7), layout="constrained")
    for i, sp in enumerate(splits):
        left = 0.0
        for c in CATEGORIES:
            _, color, hatch = CATEGORY_STYLE[c]
            cell = tax[sp]["categories"][c]
            share = 100 * cell["share_of_all_rows"]["mean"]
            ax.barh(i, share, 0.56, left=left, color=color, hatch=hatch, edgecolor="black", linewidth=0.7)
            if share > 4:
                ax.text(left + share / 2, i, f"{100 * cell['share_of_invalid']['mean']:.1f}%\nof invalid", ha="center", va="center", fontsize=8)
            left += share
        rate = tax[sp]["invalid_rate"]
        ax.text(left + 0.8, i, f"{100 * rate['mean']:.1f}% \u00b1 {100 * rate['std']:.1f}", va="center", fontweight="bold", bbox={"fc": "white", "ec": "none", "pad": 1.0})
    ax.set_yticks(range(2), [f"{name}\n({tax[sp]['n_rows_per_seed']:,} queries/seed)" for sp, name in splits.items()])
    ax.invert_yaxis()
    ax.set(xlim=(0, 62), xlabel="Schema-invalid Arm 4 outputs (% of all queries; 3-seed mean \u00b1 SD)")
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)
    near, far = (tax[sp]["categories"] for sp in splits)
    handles = [Patch(fc=col, hatch=h, ec="black", lw=0.7, label=f"{name} ({near[c]['count_total']:,} | {far[c]['count_total']:,})") for c, (name, col, h) in CATEGORY_STYLE.items()]
    fig.legend(handles=handles, loc="outside upper center", ncols=2, title="Category (count over 3 seeds: Near-OOD | Far-OOD)", title_fontsize=8.5)
    return fig


FIGURES = [
    fig1_shift_reliability_collapse,
    fig2_risk_coverage_near_ood,
    fig3_ood_discrimination_ablation,
    fig4_per_domain_near_ood_heatmap,
    fig5_latency_safety_pareto,
    fig6_arm4_invalid_taxonomy,
]


def main() -> int:
    d = load_inputs()
    curves = Curves(d["master"])
    RESULT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    sizes = {}
    with plt.rc_context(STYLE):
        for make in FIGURES:
            fig = make(d, curves)
            pdf = RESULT_FIG_DIR / f"{make.__name__}.pdf"
            fig.savefig(pdf, metadata={"CreationDate": None, "Title": make.__name__})
            fig.savefig(pdf.with_suffix(".png"), dpi=300)
            plt.close(fig)
            shutil.copyfile(pdf, PAPER_FIG_DIR / pdf.name)
            sizes[make.__name__] = pdf.stat().st_size
    print(json.dumps(sizes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
