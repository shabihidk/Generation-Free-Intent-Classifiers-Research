"""ID-Validation Post-Hoc Temperature Scaling for Arms 1-4 (Phase 3).

Fits a single scalar temperature T* > 0 strictly on `val_id` predictions
(zero test or OOD leakage) following `docs/PROTOCOL.md` Sections 2.1 and 2.3:
  - Arms 1-3 (120-class logit simplex): minimizes multiclass NLL of
    softmax(logits / T) over log(T) via bounded Brent optimization.
  - Arm 4 (autoregressive sequence confidence): scales log-odds
    logit(clip(c_raw, eps, 1-eps)) / T minimizing binary cross-entropy
    against top-1 exact-match correctness I[pred_id == y] on `val_id`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_softmax

EPS_PROB = 1e-7
LOG_T_BOUNDS = (math.log(0.05), math.log(20.0))


def multiclass_nll_from_logits(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Exact float64 multiclass negative log-likelihood for logits / T."""
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    log_probs = log_softmax(scaled, axis=1)
    idx = np.arange(len(labels))
    return float(-np.mean(log_probs[idx, labels]))


def fit_temperature_multiclass(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Fit scalar T* > 0 minimizing multiclass NLL strictly on val_id logits."""
    logits64 = np.asarray(logits, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    nll_raw = multiclass_nll_from_logits(logits64, labels_arr, temperature=1.0)

    def _objective(log_t: float) -> float:
        t = math.exp(log_t)
        return multiclass_nll_from_logits(logits64, labels_arr, temperature=t)

    res = minimize_scalar(_objective, bounds=LOG_T_BOUNDS, method="bounded", options={"xatol": 1e-6})
    t_star = float(math.exp(float(res.x)))
    nll_cal = multiclass_nll_from_logits(logits64, labels_arr, temperature=t_star)

    # Guard against degenerate numerical bounce
    if nll_cal > nll_raw:
        t_star = 1.0
        nll_cal = nll_raw

    return {
        "temperature_star": round(t_star, 6),
        "val_id_nll_raw": round(nll_raw, 6),
        "val_id_nll_cal": round(nll_cal, 6),
    }


def apply_temperature_binary_ar(seq_conf_raw: np.ndarray, temperature: float) -> np.ndarray:
    """Apply scalar log-odds temperature scaling: sigmoid(logit(clip(c_raw)) / T)."""
    c = np.clip(np.asarray(seq_conf_raw, dtype=np.float64), EPS_PROB, 1.0 - EPS_PROB)
    log_odds = np.log(c / (1.0 - c))
    return expit(log_odds / float(temperature)).astype(np.float32)


def binary_bce(probs: np.ndarray, targets: np.ndarray) -> float:
    """Binary cross-entropy in float64 with safe clipping."""
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS_PROB, 1.0 - EPS_PROB)
    y = np.asarray(targets, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def fit_temperature_binary_ar(seq_conf_raw: np.ndarray, is_correct: np.ndarray) -> dict[str, Any]:
    """Fit scalar T_AR* > 0 scaling log-odds logit(c_AR) / T_AR* via BCE on val_id correctness."""
    c = np.clip(np.asarray(seq_conf_raw, dtype=np.float64), EPS_PROB, 1.0 - EPS_PROB)
    log_odds = np.log(c / (1.0 - c))
    y = np.asarray(is_correct, dtype=np.float64)

    nll_raw = binary_bce(expit(log_odds), y)

    def _objective(log_t: float) -> float:
        t = math.exp(log_t)
        return binary_bce(expit(log_odds / t), y)

    res = minimize_scalar(_objective, bounds=LOG_T_BOUNDS, method="bounded", options={"xatol": 1e-6})
    t_star = float(math.exp(float(res.x)))
    nll_cal = binary_bce(expit(log_odds / t_star), y)

    if nll_cal > nll_raw:
        t_star = 1.0
        nll_cal = nll_raw

    return {
        "temperature_star": round(t_star, 6),
        "val_id_nll_raw": round(nll_raw, 6),
        "val_id_nll_cal": round(nll_cal, 6),
        "calibration_formula": (
            "c_cal = sigmoid(logit(clip(seq_conf_raw, 1e-7, 1-1e-7)) / T_star), "
            "where T_star minimizes binary cross-entropy against I[pred_id == y] strictly on val_id."
        ),
    }
