"""Phase 4 metric definitions (float64), following `docs/PROTOCOL.md` Section 2.

Conventions shared by every function:
  - Scores `S(x)` are oriented so that HIGHER = more in-distribution. The OOD
    uncertainty score is `u(x) = -S(x)` and OOD is the positive class `d_i = 1`.
  - `order_score` is the ranking score of an arm. It is monotone in the stated
    confidence, so it only resolves float32 rounding ties (Arm 4).
  - Remaining ties are broken by a fixed SHA-256 key of `example_id`.
"""

from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np
from scipy.special import log_softmax, logsumexp
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, f1_score

EPS_PROB = 1e-7
N_BINS = 15
NUM_CLASSES = 120
COVERAGE_POINT = 0.80
RISK_POINT = 0.05
ID_TPR = 0.95


def fixed_hash_keys(example_ids: Iterable[str]) -> np.ndarray:
    """First 8 bytes (big-endian) of SHA-256(example_id): a data-independent tie-break key."""
    return np.array(
        [int.from_bytes(hashlib.sha256(str(e).encode("utf-8")).digest()[:8], "big") for e in example_ids],
        dtype=np.uint64,
    )


def descending_order(score: np.ndarray, tie_key: np.ndarray) -> np.ndarray:
    """Indices sorting by score descending, ties by ascending fixed hash key."""
    return np.lexsort((tie_key, -np.asarray(score, dtype=np.float64)))


# ---------------------------------------------------------------------------
# Top-1 correctness calibration (all 4 arms; closed-set or mixed pool)
# ---------------------------------------------------------------------------
def top1_bce(conf: np.ndarray, correct: np.ndarray) -> float:
    p = np.clip(np.asarray(conf, dtype=np.float64), EPS_PROB, 1.0 - EPS_PROB)
    r = np.asarray(correct, dtype=np.float64)
    return float(-np.mean(r * np.log(p) + (1.0 - r) * np.log1p(-p)))


def top1_brier(conf: np.ndarray, correct: np.ndarray) -> float:
    return float(np.mean((np.asarray(conf, dtype=np.float64) - np.asarray(correct, dtype=np.float64)) ** 2))


def equal_mass_bin_starts(n: int, n_bins: int = N_BINS) -> np.ndarray:
    """Start offsets of `np.array_split(range(n), n_bins)` (bin sizes differ by at most 1)."""
    base, extra = divmod(n, n_bins)
    sizes = np.full(n_bins, base, dtype=np.int64)
    sizes[:extra] += 1
    return np.concatenate(([0], np.cumsum(sizes)[:-1]))


def adaptive_ece(
    conf: np.ndarray,
    correct: np.ndarray,
    order_score: np.ndarray,
    tie_key: np.ndarray,
    n_bins: int = N_BINS,
) -> float:
    """Equal-mass Adaptive ECE: sum_m |B_m|/N * |acc(B_m) - conf(B_m)|."""
    order = descending_order(order_score, tie_key)[::-1]
    gap = np.asarray(correct, dtype=np.float64)[order] - np.asarray(conf, dtype=np.float64)[order]
    return float(np.abs(np.add.reduceat(gap, equal_mass_bin_starts(len(gap), n_bins))).sum() / len(gap))


def macro_f1(pred: np.ndarray, labels: np.ndarray) -> float:
    """Macro-F1 over classes 0..119; malformed predictions (-1) count only as misses."""
    return float(f1_score(labels, pred, labels=np.arange(NUM_CLASSES), average="macro", zero_division=0))


# ---------------------------------------------------------------------------
# Full 120-class simplex metrics (Arms 1-3)
# ---------------------------------------------------------------------------
def log_probs(logits: np.ndarray, temperature: float) -> np.ndarray:
    return log_softmax(np.asarray(logits, dtype=np.float64) / float(temperature), axis=1)


def multiclass_nll(log_p: np.ndarray, labels: np.ndarray) -> float:
    return float(-np.mean(log_p[np.arange(len(labels)), labels]))


def multiclass_brier(log_p: np.ndarray, labels: np.ndarray) -> float:
    diff = np.exp(log_p)
    diff[np.arange(len(labels)), labels] -= 1.0
    return float(np.mean(np.sum(diff**2, axis=1)))


def topk_accuracy(log_p: np.ndarray, labels: np.ndarray, k: int = 5) -> float:
    top = np.argpartition(-log_p, k - 1, axis=1)[:, :k]
    return float(np.mean(np.any(top == np.asarray(labels)[:, None], axis=1)))


def neg_entropy(log_p: np.ndarray) -> np.ndarray:
    return np.sum(np.exp(log_p) * log_p, axis=1)


def neg_free_energy(logits: np.ndarray, temperature: float) -> np.ndarray:
    t = float(temperature)
    return t * logsumexp(np.asarray(logits, dtype=np.float64) / t, axis=1)


# ---------------------------------------------------------------------------
# OOD discrimination
# ---------------------------------------------------------------------------
def ood_auroc(s_id: np.ndarray, s_ood: np.ndarray) -> float:
    """P[S(ID) > S(OOD)] + 0.5 P[S(ID) = S(OOD)] (equals AUROC of u = -S for d = OOD)."""
    m, n = len(s_id), len(s_ood)
    ranks = rankdata(np.concatenate([s_id, s_ood]))
    return float((ranks[:m].sum() - m * (m + 1) / 2.0) / (m * n))


def aupr_ood(s_id: np.ndarray, s_ood: np.ndarray) -> float:
    """Average precision with OOD as the positive class and u = -S as the score."""
    d = np.concatenate([np.zeros(len(s_id)), np.ones(len(s_ood))])
    return float(average_precision_score(d, -np.concatenate([s_id, s_ood])))


def tau_at_95tpr(s_id: np.ndarray) -> float:
    """0.05 quantile (linear interpolation) of the ID-Test scores."""
    return float(np.quantile(np.asarray(s_id, dtype=np.float64), 1.0 - ID_TPR))


def fpr_at_95tpr(s_id: np.ndarray, s_ood: np.ndarray) -> float:
    return float(np.mean(np.asarray(s_ood, dtype=np.float64) >= tau_at_95tpr(s_id)))


# ---------------------------------------------------------------------------
# Selective risk-coverage
# ---------------------------------------------------------------------------
def oracle_aurc(n: int, n_correct: int) -> float:
    """Exact finite-sample AURC* = (1/N) sum_{k=C+1}^{N} (k - C) / k."""
    k = np.arange(n_correct + 1, n + 1, dtype=np.float64)
    return float(np.sum((k - n_correct) / k) / n)


def risk_coverage(score: np.ndarray, correct: np.ndarray, tie_key: np.ndarray) -> dict[str, float]:
    """AURC, E-AURC, Risk@80%Coverage (k = ceil(0.8 N)) and Coverage@5%Risk (max k/N with R_k <= 5%)."""
    r = np.asarray(correct, dtype=np.float64)[descending_order(score, tie_key)]
    n = len(r)
    risk = np.cumsum(1.0 - r) / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.mean(risk))
    ok = np.flatnonzero(risk <= RISK_POINT)
    return {
        "aurc": aurc,
        "e_aurc": aurc - oracle_aurc(n, int(r.sum())),
        "risk_at_80_coverage": float(risk[int(np.ceil(COVERAGE_POINT * n)) - 1]),
        "coverage_at_5_risk": float((ok[-1] + 1) / n) if len(ok) else 0.0,
    }


def ood_ranking_metrics(
    s_id: np.ndarray, s_ood: np.ndarray, correct_mix: np.ndarray, tie_key_mix: np.ndarray
) -> dict[str, float]:
    """All score-only open-set metrics for one scoring rule on an ID + OOD pool (ID rows first)."""
    out = {
        "auroc": ood_auroc(s_id, s_ood),
        "aupr_ood": aupr_ood(s_id, s_ood),
        "fpr_at_95tpr": fpr_at_95tpr(s_id, s_ood),
    }
    out.update(risk_coverage(np.concatenate([s_id, s_ood]), correct_mix, tie_key_mix))
    return out
