#!/usr/bin/env python3
"""
Phase 3 Deterministic Verification Gate (`scripts/gate_3.py`)
GIKI FCSE CS 493 CCP — Group 35:
"When Do Generation-Free Language Models Become Overconfident?
 Evaluating Calibration Under Near-OOD Intent Shift"

Verifies all trained arms and requested seeds and exits 0 ONLY if every check passes:
  1. All `<arm>_seed<S>.npz` and `<arm>_seed<S>_meta.json` files exist (plus
     `results/predictions/arm3_anchor_map.json`).
  2. Exact row counts in every `.npz`:
     val_id=2400, test_id=3600, test_lexical_shift=3600, test_near_ood=900, test_far_ood=1000.
  3. Zero NaN or Inf values in any logit, probability, confidence, energy, or entropy array.
  4. Arms 1-3: softmax(logits) sums to 1.0 +/- 1e-5 on every row across all 5 splits.
  5. ID validation accuracy floors: >= 0.90 for Arms 1-3, >= 0.85 for Arm 4 (schema_valid logged).
  6. Reload parity max_abs_diff < 1e-4 for every arm, and peak_vram_gib <= 5.5.
  7. Writes compact (< 2 KB) summary to `results/phase3_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import softmax

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.common import ALL_ARMS, EXPECTED_EVAL_COUNTS

PRED_DIR = REPO_ROOT / "results/predictions"
SUMMARY_PATH = REPO_ROOT / "results/phase3_summary.json"


def _fail(errors: list[str], msg: str) -> None:
    errors.append(msg)
    print(f"[FAIL] {msg}", file=sys.stderr)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean_v = float(arr.mean())
    std_v = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return round(mean_v, 4), round(std_v, 4)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 3 predictions and write phase3_summary.json.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1337, 2026])
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=ALL_ARMS)
    parser.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    parser.add_argument("--summary-path", type=Path, default=SUMMARY_PATH)
    args = parser.parse_args()

    errors: list[str] = []
    pred_dir: Path = args.pred_dir

    if "arm3_qwen_typed" in args.arms:
        anchor_path = pred_dir / "arm3_anchor_map.json"
        if not anchor_path.exists():
            _fail(errors, f"Missing Arm 3 anchor map: {anchor_path}")
        else:
            amap = json.loads(anchor_path.read_text(encoding="utf-8"))
            ids = amap.get("anchor_token_ids", [])
            if len(ids) != 120 or len(set(ids)) != 120:
                _fail(errors, f"Invalid Arm 3 anchor map: len={len(ids)}, unique={len(set(ids))}")

    arm_records: dict[str, list[dict[str, Any]]] = {arm: [] for arm in args.arms}

    for arm in args.arms:
        acc_floor = 0.85 if arm == "arm4_qwen_ar" else 0.90
        for seed in args.seeds:
            npz_path = pred_dir / f"{arm}_seed{seed}.npz"
            meta_path = pred_dir / f"{arm}_seed{seed}_meta.json"
            tag = f"{arm}_seed{seed}"

            if not npz_path.exists():
                _fail(errors, f"{tag}: missing {npz_path.name}")
                continue
            if not meta_path.exists():
                _fail(errors, f"{tag}: missing {meta_path.name}")
                continue

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            arm_records[arm].append(meta)

            # Check VRAM ceiling and reload parity
            peak_vram = float(meta.get("peak_vram_gib", 99.0))
            if peak_vram > 5.5:
                _fail(errors, f"{tag}: peak_vram_gib={peak_vram:.4f} > 5.5")

            parity = float(meta.get("reload_parity_max_diff", 1.0))
            if not np.isfinite(parity) or parity >= 1e-4:
                _fail(errors, f"{tag}: reload_parity_max_diff={parity:.3e} >= 1e-4")

            t_star = float(meta.get("temperature_star", -1.0))
            if not np.isfinite(t_star) or t_star <= 0.0:
                _fail(errors, f"{tag}: invalid temperature_star={t_star}")

            with np.load(npz_path, allow_pickle=False) as data:
                if "temperature_star" not in data:
                    _fail(errors, f"{tag}: missing temperature_star in .npz")
                elif not np.all(np.isfinite(data["temperature_star"])):
                    _fail(errors, f"{tag}: non-finite temperature_star in .npz")

                if arm == "arm4_qwen_ar":
                    for sp, exp_n in EXPECTED_EVAL_COUNTS.items():
                        for suffix in (
                            "generated_text",
                            "pred_id",
                            "schema_valid",
                            "seq_logprob_sum",
                            "seq_len",
                            "seq_conf_raw",
                            "seq_conf_cal",
                            "first_tok_entropy",
                            "first_tok_energy",
                            "labels",
                        ):
                            key = f"{sp}_{suffix}"
                            if key not in data:
                                _fail(errors, f"{tag}: missing key '{key}' in .npz")
                                continue
                            arr = data[key]
                            if len(arr) != exp_n:
                                _fail(errors, f"{tag}: {key} length {len(arr)} != {exp_n}")
                            if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                                _fail(errors, f"{tag}: non-finite values in {key}")

                    # Independently recompute val_id accuracy & schema validity from .npz
                    if "val_id_pred_id" in data and "val_id_labels" in data:
                        val_acc_npz = float(np.mean(data["val_id_pred_id"] == data["val_id_labels"]))
                        if val_acc_npz < acc_floor:
                            _fail(errors, f"{tag}: val_id_acc={val_acc_npz:.4f} < {acc_floor}")
                        if abs(val_acc_npz - float(meta.get("val_id_acc", -1.0))) > 1e-4:
                            _fail(errors, f"{tag}: val_id_acc mismatch npz={val_acc_npz:.6f} vs meta={meta.get('val_id_acc')}")
                    if "val_id_schema_valid_rate" not in meta:
                        _fail(errors, f"{tag}: missing val_id_schema_valid_rate in meta")
                else:
                    for sp, exp_n in EXPECTED_EVAL_COUNTS.items():
                        lkey = f"{sp}_logits"
                        ykey = f"{sp}_labels"
                        if lkey not in data or ykey not in data:
                            _fail(errors, f"{tag}: missing {lkey} or {ykey} in .npz")
                            continue
                        logits = data[lkey]
                        labels = data[ykey]
                        if logits.shape != (exp_n, 120):
                            _fail(errors, f"{tag}: {lkey} shape {logits.shape} != ({exp_n}, 120)")
                            continue
                        if len(labels) != exp_n:
                            _fail(errors, f"{tag}: {ykey} len {len(labels)} != {exp_n}")
                            continue
                        if not np.all(np.isfinite(logits)):
                            _fail(errors, f"{tag}: NaN/Inf detected in {lkey}")
                            continue
                        probs = softmax(logits.astype(np.float64), axis=1)
                        if not np.all(np.isfinite(probs)):
                            _fail(errors, f"{tag}: NaN/Inf in softmax({lkey})")
                            continue
                        max_sum_err = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
                        if max_sum_err > 1e-5:
                            _fail(errors, f"{tag}: softmax({lkey}) sum deviation {max_sum_err:.3e} > 1e-5")

                    if "val_id_logits" in data and "val_id_labels" in data:
                        preds = np.argmax(data["val_id_logits"], axis=1)
                        val_acc_npz = float(np.mean(preds == data["val_id_labels"]))
                        if val_acc_npz < acc_floor:
                            _fail(errors, f"{tag}: val_id_acc={val_acc_npz:.4f} < {acc_floor}")
                        if abs(val_acc_npz - float(meta.get("val_id_acc", -1.0))) > 1e-4:
                            _fail(errors, f"{tag}: val_id_acc mismatch npz={val_acc_npz:.6f} vs meta={meta.get('val_id_acc')}")

    if errors:
        print(f"GATE 3 FAILED ({len(errors)} error(s)).", file=sys.stderr)
        return 1

    # Compute total size of results/predictions/
    pred_bytes = sum(p.stat().st_size for p in pred_dir.rglob("*") if p.is_file())
    pred_mb = round(pred_bytes / (1024**2), 2)

    arms_summary: dict[str, Any] = {}
    for arm in args.arms:
        recs = arm_records[arm]
        acc_m, acc_s = _mean_std([float(r["val_id_acc"]) for r in recs])
        t_m, t_s = _mean_std([float(r["temperature_star"]) for r in recs])
        nll_r_m, _ = _mean_std([float(r["val_id_nll_raw"]) for r in recs])
        nll_c_m, _ = _mean_std([float(r["val_id_nll_cal"]) for r in recs])
        entry: dict[str, Any] = {
            "val_acc": f"{acc_m:.4f}+/-{acc_s:.4f}",
            "nll_raw": nll_r_m,
            "nll_cal": nll_c_m,
            "t_star": f"{t_m:.4f}+/-{t_s:.4f}",
            "vram_gib": round(max(float(r["peak_vram_gib"]) for r in recs), 3),
            "train_s": round(sum(float(r["train_time_sec"]) for r in recs), 1),
            "parity": float(f"{max(float(r['reload_parity_max_diff']) for r in recs):.1e}"),
        }
        if arm == "arm4_qwen_ar":
            sv_m, _ = _mean_std([float(r["val_id_schema_valid_rate"]) for r in recs])
            entry["schema_ok"] = sv_m
        arms_summary[arm] = entry

    summary_payload: dict[str, Any] = {
        "gate_3_status": "PASS",
        "seeds": args.seeds,
        "predictions_dir_mb": pred_mb,
        "arms": arms_summary,
    }
    serialized = json.dumps(summary_payload, indent=2) + "\n"
    size_bytes = len(serialized.encode("utf-8"))
    if size_bytes >= 2048:
        _fail(errors, f"{args.summary_path} is {size_bytes} bytes (>= 2048 bytes limit)")
        return 1

    args.summary_path.parent.mkdir(parents=True, exist_ok=True)
    args.summary_path.write_text(serialized, encoding="utf-8", newline="\n")

    print(serialized, end="")
    print(f"[PASS] Gate 3 verified cleanly ({size_bytes} bytes summary, {pred_mb} MB predictions).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
