#!/usr/bin/env python3
"""Phase 4 evaluator: cached predictions -> `results/master_metrics.json`.

Track A: identical top-1 math on all 4 arms. Track B: full 120-class logit metrics
on Arms 1-3 plus Arm 4 auxiliary first-token scores. Also assembles the 3 locked
ablations, the per-domain Near-OOD breakdown and dataset / human-audit metadata.
No model is loaded; every number derives from `results/predictions/*.npz`.

Usage: .venv/Scripts/python.exe -m src.eval.run_phase4_eval
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration import metrics as M
from src.calibration.temp_scaling import apply_temperature_binary_ar
from src.eval.cache import (
    ALL_ARMS,
    AR_ARM,
    CLOSED_SPLITS,
    DATA_DIR,
    LATENCY_PATH,
    LOGIT_ARMS,
    MASTER_PATH,
    MATCHED_BACKBONE_ARMS,
    OOD_REGIMES,
    SEEDS,
    STATS_PATH,
    VARIANTS,
    CachedRun,
    load_all_runs,
    load_rows,
    load_tie_keys,
    read_json,
    sha256_file,
    write_json,
)

SCORING_METRICS = ["auroc", "aupr_ood", "fpr_at_95tpr", "aurc", "e_aurc", "risk_at_80_coverage", "coverage_at_5_risk"]

CONVENTIONS = {
    "dtype": "float64",
    "seeds": SEEDS,
    "aggregation": "mean and sample std (ddof=1) across the 3 seeds; per_seed holds exact values",
    "score_orientation": "higher S(x) = more ID; uncertainty u(x) = -S(x), higher = more OOD; OOD is the positive class",
    "variants": "raw: T = 1.0; cal: T = T* fitted strictly on val_id",
    "arm4_ranking_score": "seq_logprob_sum_over_seq_len_f64",
    "arm4_confidence": "cached seq_conf_raw / seq_conf_cal (float32 cast to float64)",
    "arm4_temperature_note": "Arm 4 temperature scaling is strictly monotone in one scalar, so raw and cal rankings (AUROC, AUPR, FPR@95TPR, AURC) are identical by construction",
    "arm4_auxiliary_sign": "S_Ent_AR = -first_tok_entropy; S_Energy_AR = -first_tok_energy = +logsumexp(first-step logits)",
    "malformed_arm4": "pred_id == -1 is scored as incorrect and never filtered out",
    "shift_correctness": "r_i = I[pred_i == y_i] for ID rows and r_i = 0 for every OOD row",
    "tie_breaking": "descending S(x), then ascending uint64 of the first 8 bytes (big-endian) of SHA-256(example_id)",
    "adaptive_ece_15": "15 equal-mass bins = numpy.array_split of the ascending ranking order (bin sizes differ by at most 1)",
    "bce_clip": M.EPS_PROB,
    "aupr_ood": "step-wise average precision (sklearn average_precision_score), OOD positive",
    "fpr_at_95tpr": "share of OOD with S(x) >= tau_95; tau_95 = 0.05 quantile (linear interpolation) of test_id scores",
    "risk_at_80_coverage": "selective risk at k = ceil(0.8 N)",
    "coverage_at_5_risk": "largest k/N whose selective risk is <= 0.05",
    "e_aurc": "AURC minus the exact finite-sample oracle (1/N) sum_{k=C+1}^{N} (k-C)/k",
    "per_domain_auroc": "Near-OOD rows of one domain against all 3,600 test_id rows",
}


def aggregate(per_seed: list[dict[str, float]]) -> dict[str, dict[str, Any]]:
    """[{metric: value} per seed] -> {metric: {mean, std, per_seed}}."""
    out: dict[str, dict[str, Any]] = {}
    for key in per_seed[0]:
        vals = np.array([d[key] for d in per_seed], dtype=np.float64)
        out[key] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)),
            "per_seed": {str(s): float(v) for s, v in zip(SEEDS, vals)},
        }
    return out


def closed_set_metrics(run: CachedRun, split: str, variant: str, ties: dict[str, np.ndarray]) -> dict[str, float]:
    v = run.view(split, variant)
    acc, mean_conf = float(v.correct.mean()), float(v.conf.mean())
    return {
        "accuracy": acc,
        "macro_f1": M.macro_f1(v.pred, v.labels),
        "schema_valid_rate": float(v.valid.mean()),
        "top1_bce": M.top1_bce(v.conf, v.correct),
        "top1_brier": M.top1_brier(v.conf, v.correct),
        "adaptive_ece_15": M.adaptive_ece(v.conf, v.correct, v.rank, ties[split]),
        "mean_conf": mean_conf,
        "overconfidence_gap": mean_conf - acc,
    }


def open_set_metrics(run: CachedRun, ood_split: str, variant: str, ties: dict[str, np.ndarray]) -> dict[str, float]:
    vi, vo = run.view("test_id", variant), run.view(ood_split, variant)
    conf = np.concatenate([vi.conf, vo.conf])
    r = np.concatenate([vi.correct, vo.correct])
    key = np.concatenate([ties["test_id"], ties[ood_split]])
    out = M.ood_ranking_metrics(vi.rank, vo.rank, r, key)
    out.update(
        {
            "shift_top1_bce": M.top1_bce(conf, r),
            "shift_top1_brier": M.top1_brier(conf, r),
            "shift_adaptive_ece_15": M.adaptive_ece(conf, r, np.concatenate([vi.rank, vo.rank]), key),
            "mean_conf_ood": float(vo.conf.mean()),
            "mean_msp_gap": float(vi.conf.mean() - vo.conf.mean()),
            "schema_valid_rate_ood": float(vo.valid.mean()),
        }
    )
    return out


def full_distribution_metrics(run: CachedRun, split: str, variant: str) -> dict[str, float]:
    log_p = M.log_probs(run.logits(split), run.temperature(variant))
    y = run.view(split, variant).labels
    return {
        "multiclass_nll": M.multiclass_nll(log_p, y),
        "multiclass_brier": M.multiclass_brier(log_p, y),
        "top5_acc": M.topk_accuracy(log_p, y, 5),
        "mean_predictive_entropy": float(-M.neg_entropy(log_p).mean()),
    }


def per_domain_near_ood(runs: dict, near_rows: list[dict[str, Any]], id2label: dict[str, str]) -> dict[str, Any]:
    domains = np.array([r["domain"] for r in near_rows])
    intents = np.array([r["original_intent"] for r in near_rows])
    out: dict[str, Any] = {"n_per_domain": dict(sorted(Counter(domains.tolist()).items())), "arms": {}}

    def group_stats(mask: np.ndarray, views: list) -> dict[str, dict[str, Any]]:
        return aggregate(
            [
                {
                    "mean_near_ood_conf": float(vo.conf[mask].mean()),
                    "fpr_at_95tpr": float(np.mean(vo.rank[mask] >= M.tau_at_95tpr(vi.rank))),
                    "auroc": M.ood_auroc(vi.rank, vo.rank[mask]),
                }
                for vi, vo in views
            ]
        )

    for arm in ALL_ARMS:
        out["arms"][arm] = {}
        for variant in VARIANTS:
            views = [(runs[arm, s].view("test_id", variant), runs[arm, s].view("test_near_ood", variant)) for s in SEEDS]
            by_domain = {d: group_stats(domains == d, views) for d in sorted(set(domains))}
            failures = []
            for intent in sorted(set(intents)):
                mask = intents == intent
                votes = Counter(int(p) for _, vo in views for p in vo.pred[mask])
                top_id, top_n = min(votes.items(), key=lambda kv: (-kv[1], kv[0]))
                failures.append(
                    {
                        "original_intent": intent,
                        "domain": str(domains[mask][0]),
                        "n_rows": int(mask.sum()),
                        **group_stats(mask, views),
                        "most_frequent_prediction": id2label[str(top_id)] if top_id >= 0 else "MALFORMED_LABEL",
                        "most_frequent_prediction_share": top_n / float(mask.sum() * len(SEEDS)),
                    }
                )
            failures.sort(key=lambda f: (-f["mean_near_ood_conf"]["mean"], f["original_intent"]))
            out["arms"][arm][variant] = {"domains": by_domain, "top5_failure_intents": failures[:5]}
    return out


def raw_vs_temp_scaled(track_a: dict[str, Any], track_b: dict[str, Any]) -> dict[str, Any]:
    """Ablation 1: raw, cal and paired per-seed delta (cal - raw) for every metric."""

    def compare(block: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for regime, raw in block["raw"].items():
            out[regime] = {}
            for metric, leaf in raw.items():
                cal = block["cal"][regime][metric]
                delta = aggregate([{"d": cal["per_seed"][str(s)] - leaf["per_seed"][str(s)]} for s in SEEDS])["d"]
                out[regime][metric] = {"raw": leaf, "cal": cal, "delta_cal_minus_raw": delta}
        return out

    return {
        "track_a_all_arms": {arm: compare(track_a[arm]) for arm in ALL_ARMS},
        "track_b_logit_arms": {
            arm: compare({v: track_b["closed_set"][arm][v] for v in VARIANTS}) for arm in LOGIT_ARMS
        },
    }


def readout_paradigm_isolation(track_a: dict[str, Any]) -> dict[str, Any]:
    def pick(arm: str, regime: str, variant: str, keys: list[str]) -> dict[str, Any]:
        return {k: track_a[arm][variant][regime][k] for k in keys}

    arms = {}
    for arm in MATCHED_BACKBONE_ARMS:
        arms[arm] = {
            "accuracy": {sp: pick(arm, sp, "raw", ["accuracy", "macro_f1"]) for sp in CLOSED_SPLITS},
            "schema_valid_rate": {
                **{sp: track_a[arm]["raw"][sp]["schema_valid_rate"] for sp in CLOSED_SPLITS},
                **{ood: track_a[arm]["raw"][rg]["schema_valid_rate_ood"] for rg, ood in OOD_REGIMES.items()},
            },
            "calibration": {
                v: {sp: pick(arm, sp, v, ["adaptive_ece_15", "top1_bce", "top1_brier", "overconfidence_gap"]) for sp in CLOSED_SPLITS}
                for v in VARIANTS
            },
            "near_ood_safety": {
                v: pick(
                    arm,
                    "id_plus_near_ood",
                    v,
                    ["auroc", "fpr_at_95tpr", "aurc", "e_aurc", "shift_adaptive_ece_15", "mean_msp_gap", "risk_at_80_coverage", "coverage_at_5_risk"],
                )
                for v in VARIANTS
            },
        }
    return {"backbone": "Qwen/Qwen3.5-0.8B", "arms": arms}


def training_metadata(runs: dict) -> dict[str, Any]:
    out = {}
    for arm in ALL_ARMS:
        metas = [runs[arm, s].meta for s in SEEDS]
        out[arm] = {
            "model_id": metas[0]["model_id"],
            "precision": metas[0]["precision"],
            "trainable_params": metas[0]["trainable_params"],
            "total_params": metas[0]["total_params"],
            **aggregate(
                [
                    {
                        "temperature_star": runs[arm, s].t_star,
                        "peak_train_vram_gib": float(runs[arm, s].meta["peak_vram_gib"]),
                        "train_time_sec": float(runs[arm, s].meta["train_time_sec"]),
                    }
                    for s in SEEDS
                ]
            ),
        }
    return out


def dataset_metadata() -> dict[str, Any]:
    with (REPO_ROOT / "data/lexical_audit_50.csv").open(encoding="utf-8-sig", newline="") as fh:
        marks = [r["human_label_preserved_ok"].strip() for r in csv.DictReader(fh)]
    assert all(m in {"0", "1"} for m in marks), "unmarked rows in data/lexical_audit_50.csv"
    n_ok = marks.count("1")
    return {
        "human_lexical_audit": {
            "source": "data/lexical_audit_50.csv",
            "n_rows": len(marks),
            "n_preserved": n_ok,
            "preservation_rate": n_ok / len(marks),
        },
        "dataset_audit": read_json(REPO_ROOT / "data/dataset_audit.json"),
    }


def protocol_deviations() -> list[dict[str, str]]:
    """Places where the locked YAML and the executed code or Phase 4 instructions differ."""
    exp = yaml.safe_load((REPO_ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    t4 = yaml.safe_load((REPO_ROOT / "configs/hw_t4_16gb.yaml").read_text(encoding="utf-8"))["latency_benchmark"]
    yaml_tokens = exp["models"]["arm4_matched_autoregressive"]["decoding"]["max_new_tokens"]
    return [
        {
            "item": "arm4 max_new_tokens",
            "detail": f"configs/experiment.yaml lists {yaml_tokens}; Phase 3 and Phase 4 executed 16. See arm4_max_generated_tokens_all_splits for the practical effect.",
        },
        {
            "item": "T4 latency iterations",
            "detail": f"configs/hw_t4_16gb.yaml lists warmup={t4['warmup_iters']}, timed={t4['timed_iters']}; the T4 runner uses 20/200 to match the local RTX 4050 protocol.",
        },
        {
            "item": "pooled inference",
            "detail": "The 3 x N pooled tests reuse the same utterances across seeds, so stat_tests.json reports utterance-clustered versions next to the i.i.d. pooled versions.",
        },
    ]


def attach_linked_results(master: dict[str, Any]) -> dict[str, Any]:
    """Merge latency_profile.json and headline stat_tests.json entries when those files exist."""
    for key in ("efficiency", "statistical_tests"):  # fixed block order, whichever output was refreshed last
        master.pop(key, None)
    if LATENCY_PATH.exists():
        lat = read_json(LATENCY_PATH)
        keys = ["p50_ms", "p95_ms", "p99_ms", "mean_ms", "throughput_qps", "peak_vram_gib", "mean_generated_tokens"]
        arms = {a: {k: lat["arms"][a][k] for k in keys if k in lat["arms"][a]} for a in ALL_ARMS}
        shared = {k: lat[k] for k in ["hardware_tag", "gpu_name", "batch_size", "n_warmup", "n_measured", "precision", "fast_kernels"]}
        master["efficiency"] = {"source": "results/latency_profile.json", "source_sha256": sha256_file(LATENCY_PATH), **shared, "arms": arms}
        iso = master["ablations"]["readout_paradigm_isolation"]
        iso["efficiency_hardware_tag"] = lat["hardware_tag"]
        for arm in MATCHED_BACKBONE_ARMS:
            iso["arms"][arm]["efficiency"] = arms[arm]
    if STATS_PATH.exists():
        stats = read_json(STATS_PATH)
        master["statistical_tests"] = {
            "source": "results/stat_tests.json",
            "source_sha256": sha256_file(STATS_PATH),
            "headline": stats["headline"],
        }
    return master


def refresh_links() -> None:
    """Re-link an existing master file after latency or statistics outputs change."""
    write_json(MASTER_PATH, attach_linked_results(read_json(MASTER_PATH)))


def main() -> int:
    runs, ties = load_all_runs(), load_tie_keys()
    label_map = read_json(DATA_DIR / "label_map.json")

    for sp, key in ties.items():  # caches must align 1-to-1 with the processed splits
        rows = load_rows(sp)
        for (arm, seed), run in runs.items():
            labels = run.view(sp, "raw").labels
            assert len(labels) == len(rows) == len(key) and labels.tolist() == [int(r["label"]) for r in rows], (arm, seed, sp)
    for seed in SEEDS:  # cached Arm 4 calibrated confidence must follow the documented formula
        run = runs[AR_ARM, seed]
        raw, cal = run.view("test_id", "raw").conf, run.view("test_id", "cal").conf
        assert np.abs(apply_temperature_binary_ar(raw, run.t_star) - cal).max() < 1e-6

    def over_seeds(fn: Callable[[CachedRun], dict[str, float]], arm: str) -> dict[str, Any]:
        return aggregate([fn(runs[arm, s]) for s in SEEDS])

    track_a = {
        arm: {
            v: {
                **{sp: over_seeds(lambda r: closed_set_metrics(r, sp, v, ties), arm) for sp in CLOSED_SPLITS},
                **{rg: over_seeds(lambda r: open_set_metrics(r, ood, v, ties), arm) for rg, ood in OOD_REGIMES.items()},
            }
            for v in VARIANTS
        }
        for arm in ALL_ARMS
    }

    def score_metrics(run: CachedRun, ood: str, scores_id: np.ndarray, scores_ood: np.ndarray) -> dict[str, float]:
        r = np.concatenate([run.view("test_id", "raw").correct, np.zeros(len(scores_ood))])
        full = M.ood_ranking_metrics(scores_id, scores_ood, r, np.concatenate([ties["test_id"], ties[ood]]))
        return {k: full[k] for k in SCORING_METRICS}

    def logit_scoring(arm: str, v: str, ood: str) -> dict[str, Any]:
        names = ["msp", "neg_entropy", "neg_free_energy"]
        return {
            n: over_seeds(
                lambda r: score_metrics(r, ood, r.scoring_functions("test_id", v)[n], r.scoring_functions(ood, v)[n]), arm
            )
            for n in names
        }

    track_b: dict[str, Any] = {
        "closed_set": {
            arm: {
                v: {sp: over_seeds(lambda r: full_distribution_metrics(r, sp, v), arm) for sp in CLOSED_SPLITS}
                for v in VARIANTS
            }
            for arm in LOGIT_ARMS
        },
        "scoring_functions": {
            arm: {v: {rg: logit_scoring(arm, v, ood) for rg, ood in OOD_REGIMES.items()} for v in VARIANTS}
            for arm in LOGIT_ARMS
        },
    }
    aux = {
        "note": "Arm 4 only: first generated-token vocabulary distribution, not a 120-class simplex; not comparable to Arms 1-3 free energy in absolute value.",
        **{
            rg: {
                n: over_seeds(lambda r: score_metrics(r, ood, r.first_token_scores("test_id")[n], r.first_token_scores(ood)[n]), AR_ARM)
                for n in ["neg_first_tok_entropy", "neg_first_tok_energy"]
            }
            for rg, ood in OOD_REGIMES.items()
        },
    }
    track_b["arm4_auxiliary_first_token"] = aux

    max_len = 0  # includes EOS; val_id is covered because T* is fitted there
    for s in SEEDS:
        with np.load(runs[AR_ARM, s].path, allow_pickle=False) as z:
            max_len = max([max_len] + [int(z[k].max()) for k in z.files if k.endswith("_seq_len")])
    master = {
        "schema_version": "phase4-1.0",
        "generated_by": "src/eval/run_phase4_eval.py",
        "conventions": CONVENTIONS,
        "protocol_deviations": protocol_deviations(),
        "arm4_max_generated_tokens_all_splits": max_len,
        "inputs_sha256": {runs[k].path.name: sha256_file(runs[k].path) for k in runs},
        **dataset_metadata(),
        "training": training_metadata(runs),
        "track_a_all_arms": track_a,
        "track_b_full_distribution": track_b,
        "per_domain_near_ood": per_domain_near_ood(runs, load_rows("test_near_ood"), label_map["id2label"]),
        "ablations": {
            "raw_vs_temp_scaled": raw_vs_temp_scaled(track_a, track_b),
            "scoring_function": {**track_b["scoring_functions"], "arm4_auxiliary_first_token": aux},
            "readout_paradigm_isolation": readout_paradigm_isolation(track_a),
        },
    }
    write_json(MASTER_PATH, attach_linked_results(master))
    print(json.dumps({"written": str(MASTER_PATH.relative_to(REPO_ROOT)), "bytes": MASTER_PATH.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
