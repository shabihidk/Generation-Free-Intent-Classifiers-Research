#!/usr/bin/env python3
"""Phase 4 significance tests: cached predictions -> `results/stat_tests.json`.

For 6 arm pairs (3 preregistered matched-backbone + 3 encoder): paired bootstrap
(1,000 resamples, seed 42), fast DeLong (Sun & Xu, 2014), McNemar (exact and
continuity-corrected) and Holm-Bonferroni over the 3-pair and 6-pair families.

Scopes: each seed; `pooled_3N` treats all 3 x N rows as independent; and
`pooled_clustered` uses the same 3 x N rows but resamples / sums by utterance,
because the 3 seeds score the same utterances and are therefore correlated.

Usage: .venv/Scripts/python.exe -m src.eval.stat_tests
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, chi2, norm, rankdata

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration import metrics as M
from src.eval.cache import (
    ALL_ARMS,
    CLOSED_SPLITS,
    MASTER_PATH,
    OOD_REGIMES,
    SEEDS,
    STATS_PATH,
    VARIANTS,
    load_all_runs,
    load_tie_keys,
    write_json,
)

B, BOOT_SEED, ALPHA, CHUNK = 1000, 42, 0.05, 100
MATCHED = [("arm3_qwen_typed", "arm2_qwen_head"), ("arm3_qwen_typed", "arm4_qwen_ar"), ("arm2_qwen_head", "arm4_qwen_ar")]
ENCODER = [("arm3_qwen_typed", "arm1_modernbert"), ("arm2_qwen_head", "arm1_modernbert"), ("arm4_qwen_ar", "arm1_modernbert")]
PAIRS = MATCHED + ENCODER
SCOPES = [str(s) for s in SEEDS] + ["pooled_3N", "pooled_clustered"]


def pair_name(a: str, b: str) -> str:
    return f"{a}_vs_{b}"


class RankedPool:
    """One arm's rows in ascending ranking order, for fast weighted bootstrap replicates."""

    def __init__(self, conf: np.ndarray, rank: np.ndarray, r: np.ndarray, is_ood: np.ndarray, tie: np.ndarray) -> None:
        asc = M.descending_order(rank, tie)[::-1]
        self.n = len(asc)
        self.pos = np.empty(self.n, dtype=np.int64)
        self.pos[asc] = np.arange(self.n)
        self.r = r[asc]
        self.gap = self.r - conf[asc]
        self.ood = is_ood[asc].astype(np.float64)
        s = rank[asc]
        self.groups = np.flatnonzero(np.concatenate(([True], s[1:] != s[:-1])))
        self.starts = M.equal_mass_bin_starts(self.n)
        self.k = np.arange(1, self.n + 1, dtype=np.float64)

    def replicate(self, idx: np.ndarray, open_set: bool) -> dict[str, np.ndarray]:
        """Metrics for each row of `idx` (resamples x N original-row indices)."""
        rows = idx.shape[0]
        flat = self.pos[idx] + np.arange(rows)[:, None] * self.n
        w = np.bincount(flat.ravel(), minlength=rows * self.n).reshape(rows, self.n)
        srt = np.repeat(np.tile(np.arange(self.n), rows), w.ravel()).reshape(rows, self.n)
        ece = np.abs(np.add.reduceat(self.gap[srt], self.starts, axis=1)).sum(axis=1) / self.n
        if not open_set:
            return {"accuracy": w @ self.r / self.n, "adaptive_ece_15": ece}
        g_ood = np.add.reduceat(w * self.ood, self.groups, axis=1)
        g_id = np.add.reduceat(w * (1.0 - self.ood), self.groups, axis=1)
        below = np.cumsum(g_ood, axis=1) - 0.5 * g_ood
        auroc = (g_id * below).sum(axis=1) / (g_id.sum(axis=1) * g_ood.sum(axis=1))
        err = 1.0 - self.r[srt][:, ::-1]
        aurc = (np.cumsum(err, axis=1) / self.k).mean(axis=1)
        return {"shift_adaptive_ece_15": ece, "auroc": auroc, "aurc": aurc}


def boot_summary(point: float, reps: np.ndarray) -> dict[str, float]:
    lo, hi = np.percentile(reps, [2.5, 97.5])
    tail = min(np.sum(reps <= 0.0), np.sum(reps >= 0.0))
    return {
        "delta": float(point),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "boot_mean": float(reps.mean()),
        "p": float(min(1.0, 2.0 * (tail + 1) / (len(reps) + 1))),
    }


def placements(s_id: np.ndarray, s_ood: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Fast DeLong structural components via mid-ranks (Sun & Xu, 2014)."""
    m, n = len(s_id), len(s_ood)
    tz = rankdata(np.concatenate([s_id, s_ood]))
    v_id = (tz[:m] - rankdata(s_id)) / n
    v_ood = 1.0 - (tz[m:] - rankdata(s_ood)) / m
    return float(v_id.mean()), v_id, v_ood


def delong(a: tuple, b: tuple, n_seeds_clustered: int = 1) -> dict[str, float]:
    """Paired two-sided DeLong test; clustering averages components per utterance (Obuchowski, 1997)."""
    d_id, d_ood = a[1] - b[1], a[2] - b[2]
    if n_seeds_clustered > 1:
        d_id = d_id.reshape(n_seeds_clustered, -1).mean(axis=0)
        d_ood = d_ood.reshape(n_seeds_clustered, -1).mean(axis=0)
    var = d_id.var(ddof=1) / len(d_id) + d_ood.var(ddof=1) / len(d_ood)
    delta = a[0] - b[0]
    z = float(delta / np.sqrt(var)) if var > 0 else 0.0
    return {
        "auroc_a": a[0],
        "auroc_b": b[0],
        "delta": float(delta),
        "se": float(np.sqrt(var)),
        "z": z,
        "p": float(min(1.0, 2.0 * norm.sf(abs(z)))),
        "log10_p": float(min(0.0, (np.log(2.0) + norm.logsf(abs(z))) / np.log(10.0))),
    }


def mcnemar(ca: np.ndarray, cb: np.ndarray) -> dict[str, float]:
    """n10 = a correct, b wrong; n01 = a wrong, b correct."""
    n10, n01 = int(np.sum((ca == 1) & (cb == 0))), int(np.sum((ca == 0) & (cb == 1)))
    nd = n10 + n01
    stat = max(0.0, abs(n10 - n01) - 1.0) ** 2 / nd if nd else 0.0
    return {
        "n10": n10,
        "n01": n01,
        "p_exact": float(binomtest(n10, nd, 0.5).pvalue) if nd else 1.0,
        "chi2_cc": float(stat),
        "p_cc": float(chi2.sf(stat, 1)) if nd else 1.0,
    }


def mcnemar_clustered(ca: np.ndarray, cb: np.ndarray, n_seeds: int) -> dict[str, float]:
    """Utterance-clustered McNemar: (sum_k d_k)^2 / sum_k d_k^2 with d_k = n10_k - n01_k."""
    d = (ca - cb).reshape(n_seeds, -1).sum(axis=0)
    denom = float(np.sum(d**2))
    stat = float(d.sum() ** 2 / denom) if denom > 0 else 0.0
    return {"sum_diff": float(d.sum()), "chi2_clustered": stat, "p_clustered": float(chi2.sf(stat, 1)) if denom > 0 else 1.0}


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals, kind="stable")
    out, running = [0.0] * len(pvals), 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - i) * pvals[j]))
        out[j] = running
    return out


def add_holm(by_pair: dict[str, dict[str, Any]], p_key: str) -> None:
    """Attach Holm-adjusted p-values and alpha = 0.05 flags for both families, in place."""
    suffix = p_key[1:]  # "" | "_exact" | "_cc" | "_clustered"
    for tag, family in (("matched3", MATCHED), ("family6", PAIRS)):
        names = [pair_name(*p) for p in family]
        for name, adj in zip(names, holm([by_pair[n][p_key] for n in names])):
            by_pair[name][f"p_holm_{tag}{suffix}"] = adj
            by_pair[name][f"sig_{tag}{suffix}"] = bool(adj < ALPHA)


def build_pools(runs: dict, ties: dict[str, np.ndarray], ood: str | None, split: str, variant: str) -> dict[str, list[dict[str, np.ndarray]]]:
    """Per arm, a list over seeds of aligned row arrays (ID rows first, then OOD)."""
    splits = [split] + ([ood] if ood else [])
    tie = np.concatenate([ties[s] for s in splits])
    is_ood = np.concatenate([np.full(len(ties[s]), s == ood) for s in splits])
    pools: dict[str, list[dict[str, np.ndarray]]] = {}
    for arm in ALL_ARMS:
        pools[arm] = []
        for seed in SEEDS:
            views = [runs[arm, seed].view(s, variant) for s in splits]
            row = {k: np.concatenate([getattr(v, k) for v in views]) for k in ("conf", "rank", "correct")}
            pools[arm].append({**row, "tie": tie, "is_ood": is_ood})
    return pools


def stack(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def stratified_indices(rng: np.random.Generator, is_ood: np.ndarray) -> np.ndarray:
    """B resamples drawn with replacement within the ID and OOD strata (fixed regime prevalence)."""
    cols = [rng.choice(rows, size=(B, len(rows))) for rows in (np.flatnonzero(~is_ood), np.flatnonzero(is_ood)) if len(rows)]
    return np.concatenate(cols, axis=1).astype(np.int32)


def bootstrap_regime(pools: dict, open_set: bool, idx: dict[str, np.ndarray]) -> dict[str, dict[str, tuple[dict[str, float], dict[str, np.ndarray]]]]:
    """scope -> arm -> (point metrics, bootstrap replicates); identical resamples for every arm."""
    n_item = len(pools[ALL_ARMS[0]][0]["tie"])

    def one(arm: str) -> tuple[str, dict]:
        res = {}
        for scope in SCOPES:
            rows = stack(pools[arm]) if scope.startswith("pooled") else pools[arm][SCOPES.index(scope)]
            pool = RankedPool(rows["conf"], rows["rank"], rows["correct"], rows["is_ood"], rows["tie"])
            point = {k: float(v[0]) for k, v in pool.replicate(np.arange(pool.n)[None, :], open_set).items()}
            chunks = []
            for s in range(0, B, CHUNK):
                if scope == "pooled_3N":
                    ix = idx["pooled"][s : s + CHUNK]
                else:
                    ix = idx["item"][s : s + CHUNK]
                    if scope == "pooled_clustered":
                        ix = np.concatenate([ix + k * n_item for k in range(len(SEEDS))], axis=1)
                chunks.append(pool.replicate(ix, open_set))
            res[scope] = (point, {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]})
        return arm, res

    with ThreadPoolExecutor(max_workers=len(ALL_ARMS)) as ex:
        by_arm = dict(ex.map(one, ALL_ARMS))
    return {scope: {arm: by_arm[arm][scope] for arm in ALL_ARMS} for scope in SCOPES}


def build_headline(boot: dict, dl: dict) -> dict[str, Any]:
    """Near-OOD raw and calibrated AUROC / AURC / Shift-ECE for all 6 pairs at both pooled scopes."""
    regime, out = "id_plus_near_ood", {}
    for variant in VARIANTS:
        out[variant] = {}
        for a, b in PAIRS:
            n = pair_name(a, b)
            out[variant][n] = {
                scope: {
                    "auroc_delong": dl[regime][variant][scope][n],
                    "aurc_bootstrap": boot[regime][variant]["aurc"][scope][n],
                    "shift_adaptive_ece_15_bootstrap": boot[regime][variant]["shift_adaptive_ece_15"][scope][n],
                }
                for scope in ("pooled_3N", "pooled_clustered")
            }
    return {"regime": regime, "delta_direction": "metric(first arm) - metric(second arm)", **out}


def main() -> int:
    runs, ties = load_all_runs(), load_tie_keys()
    regimes = [(sp, sp, None) for sp in CLOSED_SPLITS] + [(rg, "test_id", ood) for rg, ood in OOD_REGIMES.items()]
    boot: dict[str, Any] = {}
    dl: dict[str, Any] = {}
    mc: dict[str, Any] = {}

    for r_i, (regime, split, ood) in enumerate(regimes):
        boot[regime] = {}
        first = build_pools(runs, ties, ood, split, "raw")
        is_ood = first[ALL_ARMS[0]][0]["is_ood"]
        rng = np.random.default_rng([BOOT_SEED, r_i])
        idx = {"item": stratified_indices(rng, is_ood), "pooled": stratified_indices(rng, np.tile(is_ood, len(SEEDS)))}

        for variant in VARIANTS:
            pools = first if variant == "raw" else build_pools(runs, ties, ood, split, variant)
            res = bootstrap_regime(pools, ood is not None, idx)
            names = [m for m in res["42"][ALL_ARMS[0]][0] if not (m == "accuracy" and variant == "cal")]
            boot[regime][variant] = {}
            for metric in names:
                boot[regime][variant][metric] = {}
                for scope in SCOPES:
                    cell = {}
                    for a, b in PAIRS:
                        (pa, ra), (pb, rb) = res[scope][a], res[scope][b]
                        cell[pair_name(a, b)] = boot_summary(pa[metric] - pb[metric], ra[metric] - rb[metric])
                    add_holm(cell, "p")
                    boot[regime][variant][metric][scope] = cell

            if ood is not None:
                dl.setdefault(regime, {})[variant] = {}
                for scope in SCOPES:
                    comp = {}
                    for arm in ALL_ARMS:
                        rows = stack(pools[arm]) if scope.startswith("pooled") else pools[arm][SCOPES.index(scope)]
                        comp[arm] = placements(rows["rank"][~rows["is_ood"]], rows["rank"][rows["is_ood"]])
                    k = len(SEEDS) if scope == "pooled_clustered" else 1
                    cell = {pair_name(a, b): delong(comp[a], comp[b], k) for a, b in PAIRS}
                    add_holm(cell, "p")
                    dl[regime][variant][scope] = cell

        if ood is None:
            mc[regime] = {}
            for scope in SCOPES:
                cell = {}
                for a, b in PAIRS:
                    sel = slice(None) if scope.startswith("pooled") else slice(SCOPES.index(scope), SCOPES.index(scope) + 1)
                    ca, cb = (np.concatenate([p["correct"] for p in first[x][sel]]) for x in (a, b))
                    cell[pair_name(a, b)] = mcnemar_clustered(ca, cb, len(SEEDS)) if scope == "pooled_clustered" else mcnemar(ca, cb)
                for key in ["p_clustered"] if scope == "pooled_clustered" else ["p_exact", "p_cc"]:
                    add_holm(cell, key)
                mc[regime][scope] = cell

    out = {
        "schema_version": "phase4-1.0",
        "generated_by": "src/eval/stat_tests.py",
        "conventions": {
            "alpha": ALPHA,
            "delta_direction": "metric(first arm) - metric(second arm) for '<first>_vs_<second>'",
            "bootstrap": f"{B} paired resamples, seed {BOOT_SEED}, identical rows for every arm, stratified by ID / OOD to keep regime prevalence; percentile 95% CI; two-sided p = 2 (min tail + 1) / (B + 1), so the smallest attainable p is {2 / (B + 1):.6f}",
            "bootstrap_ece_note": "Resampled ECE is biased upward in every arm; boot_mean is reported so any residual bias in the delta is visible",
            "delong": "fast mid-rank DeLong (Sun & Xu, 2014), paired two-sided; AUROC oriented so higher S(x) = ID",
            "mcnemar": "exact binomial and continuity-corrected chi-square max(0, |n10 - n01| - 1)^2 / nd",
            "pooled_3N": "all 3 x N rows treated as independent observations; the 3 seeds share the same utterances, so these p-values are anti-conservative",
            "pooled_clustered": "same 3 x N rows; resampling / variance clustered by utterance (DeLong: components averaged per utterance, Obuchowski 1997)",
            "holm": "matched3 = 3 preregistered matched-backbone pairs (PROTOCOL 3.2); family6 = all 6 pairs; corrected within each metric x regime x variant x scope cell",
            "accuracy": "invariant to temperature, so reported under raw only",
        },
        "pairs": {
            "matched_backbone_preregistered": [pair_name(*p) for p in MATCHED],
            "encoder_comparisons": [pair_name(*p) for p in ENCODER],
        },
        "headline": build_headline(boot, dl),
        "paired_bootstrap": boot,
        "delong_auroc": dl,
        "mcnemar": mc,
    }
    write_json(STATS_PATH, out)
    if MASTER_PATH.exists():
        from src.eval.run_phase4_eval import refresh_links

        refresh_links()
    print(json.dumps({"written": str(STATS_PATH.relative_to(REPO_ROOT)), "bytes": STATS_PATH.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
