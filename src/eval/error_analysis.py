#!/usr/bin/env python3
"""Phase 5 error analysis (no GPU) -> `results/error_analysis.json`.

1. Taxonomy of Arm 4 schema-invalid generations on Near-OOD and Far-OOD.
2. The held-out intent `no`, which Arm 2 maps to `yes` (AUROC < 0.50 for one seed only).
3. Top-5 high-confidence Near-OOD failure intents per arm, copied from master_metrics.json.
4. Audit of the configured versus executed Arm 4 token limit.

Usage: .venv/Scripts/python.exe -m src.eval.error_analysis
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration import metrics as M
from src.eval.cache import (
    ALL_ARMS,
    AR_ARM,
    DATA_DIR,
    MASTER_PATH,
    PRED_DIR,
    SEEDS,
    VARIANTS,
    CachedRun,
    load_rows,
    read_json,
    sha256_file,
    write_json,
)

OUT_PATH = REPO_ROOT / "results/error_analysis.json"
CATEGORIES = ["exact_held_out_near_ood_intent", "abstention_like", "plausible_invented_intent", "other"]
# Matched as whole words: as substrings, "oos" would hit "choose" and "other" would hit "mother".
ABSTENTION_WORDS = {"oos", "unknown", "none", "other", "unsure", "invalid", "cannot"}
ABSTENTION_PHRASE = "out of scope"
INTENT_LIKE = re.compile(r"[a-z0-9]+(?:[_ ][a-z0-9]+)*")
CASE_INTENT, CASE_ARM = "no", "arm2_qwen_head"


def classify(text: str, held_out: set[str]) -> str:
    """First matching category wins, so the categories are mutually exclusive."""
    if text in held_out:
        return "exact_held_out_near_ood_intent"
    words = re.findall(r"[a-z]+", text.lower())
    if ABSTENTION_WORDS & set(words) or ABSTENTION_PHRASE in " ".join(words):
        return "abstention_like"
    if INTENT_LIKE.fullmatch(text):
        return "plausible_invented_intent"
    return "other"


def mean_std(vals: list[float]) -> dict[str, Any]:
    arr = np.array(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)), "per_seed": {str(s): float(v) for s, v in zip(SEEDS, arr)}}


def invalid_taxonomy(split: str, held_out: set[str], token_limit: int) -> dict[str, Any]:
    rows = load_rows(split)
    counts: dict[str, list[int]] = {c: [] for c in CATEGORIES}
    n_invalid, own_row, truncated, max_tokens = [], [], 0, 0
    strings: Counter[str] = Counter()
    for seed in SEEDS:
        with np.load(PRED_DIR / f"{AR_ARM}_seed{seed}.npz", allow_pickle=False) as z:
            texts = [str(t) for t in z[f"{split}_generated_text"]]
            invalid = ~z[f"{split}_schema_valid"].astype(bool)
            lengths = z[f"{split}_seq_len"]
        assert len(texts) == len(rows)
        picked = [(t, r) for t, r, bad in zip(texts, rows, invalid) if bad]
        tally = Counter(classify(t, held_out) for t, _ in picked)
        for c in CATEGORIES:
            counts[c].append(tally[c])
        n_invalid.append(len(picked))
        own_row.append(sum(t == r["original_intent"] for t, r in picked))
        truncated += int((lengths[invalid] >= token_limit).sum())
        max_tokens = max(max_tokens, int(lengths.max()))
        strings.update(t for t, _ in picked)

    total = sum(n_invalid)
    return {
        "n_rows_per_seed": len(rows),
        "n_invalid_per_seed": {str(s): n for s, n in zip(SEEDS, n_invalid)},
        "n_invalid_total": total,
        "n_unique_invalid_strings": len(strings),
        "invalid_rate": mean_std([n / len(rows) for n in n_invalid]),
        "categories": {
            c: {
                "count_total": sum(counts[c]),
                "count_per_seed": {str(s): n for s, n in zip(SEEDS, counts[c])},
                "share_of_invalid": mean_std([k / n for k, n in zip(counts[c], n_invalid)]),
                "share_of_all_rows": mean_std([k / len(rows) for k in counts[c]]),
                "pooled_share_of_invalid": sum(counts[c]) / total,
            }
            for c in CATEGORIES
        },
        "exact_held_out_matching_own_row_intent": {"count_total": sum(own_row), "count_per_seed": {str(s): n for s, n in zip(SEEDS, own_row)}},
        "max_generated_tokens": max_tokens,
        "n_truncated_invalid": truncated,
        "top10_invalid_strings": [
            {"text": t, "count": c, "category": classify(t, held_out)}
            for t, c in sorted(strings.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        ],
    }


def intent_case(master: dict[str, Any], id2label: dict[str, str]) -> dict[str, Any]:
    rows = load_rows("test_near_ood")
    mask = np.array([r["original_intent"] == CASE_INTENT for r in rows])
    arms: dict[str, Any] = {}
    for arm in ALL_ARMS:
        runs = [CachedRun(arm, s) for s in SEEDS]
        entry: dict[str, Any] = {}
        for v in VARIANTS:
            views = [(r.view("test_id", v), r.view("test_near_ood", v)) for r in runs]
            entry[v] = {
                "auroc": mean_std([M.ood_auroc(i.rank, o.rank[mask]) for i, o in views]),
                "mean_confidence": mean_std([float(o.conf[mask].mean()) for _, o in views]),
            }
        dist = {}
        for s, r in zip(SEEDS, runs):  # labels do not depend on temperature
            tally = Counter(id2label[str(p)] if p >= 0 else "MALFORMED_LABEL" for p in r.view("test_near_ood", "raw").pred[mask])
            dist[str(s)] = dict(sorted(tally.items(), key=lambda kv: (-kv[1], kv[0])))
        entry["predicted_label_counts"] = dist
        entry["yes_share"] = mean_std([d.get("yes", 0) / int(mask.sum()) for d in dist.values()])
        arms[arm] = entry

    case = arms[CASE_ARM]
    for v in VARIANTS:  # must agree with the locked Phase 4 value
        listed = master["per_domain_near_ood"]["arms"][CASE_ARM][v]["top5_failure_intents"]
        stored = next(f for f in listed if f["original_intent"] == CASE_INTENT)
        for s in map(str, SEEDS):
            assert abs(stored["auroc"]["per_seed"][s] - case[v]["auroc"]["per_seed"][s]) < 1e-12
    below = {v: [s for s in map(str, SEEDS) if case[v]["auroc"]["per_seed"][s] < 0.5] for v in VARIANTS}
    return {
        "intent": CASE_INTENT,
        "domain": rows[int(np.flatnonzero(mask)[0])]["domain"],
        "n_rows": int(mask.sum()),
        "focus_arm": CASE_ARM,
        "seeds_with_auroc_below_half": below,
        "seed_dependent": all(0 < len(b) < len(SEEDS) for b in below.values()),
        "arms": arms,
    }


def main() -> int:
    master = read_json(MASTER_PATH)
    label_map = read_json(DATA_DIR / "label_map.json")
    held_out = set(label_map["near_ood_intents"])
    exp = yaml.safe_load((REPO_ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    config_limit = int(exp["models"]["arm4_matched_autoregressive"]["decoding"]["max_new_tokens"])
    executed = {int(CachedRun(AR_ARM, s).meta["decoding"]["max_new_tokens"]) for s in SEEDS}
    assert len(executed) == 1
    executed_limit = executed.pop()
    observed = int(master["arm4_max_generated_tokens_all_splits"])

    taxonomy = {sp: invalid_taxonomy(sp, held_out, executed_limit) for sp in ("test_near_ood", "test_far_ood")}
    for sp, regime in (("test_near_ood", "id_plus_near_ood"), ("test_far_ood", "id_plus_far_ood")):
        valid = master["track_a_all_arms"][AR_ARM]["raw"][regime]["schema_valid_rate_ood"]["mean"]
        assert abs((1.0 - valid) - taxonomy[sp]["invalid_rate"]["mean"]) < 1e-12

    payload = {
        "schema_version": "phase5-1.0",
        "generated_by": "src/eval/error_analysis.py",
        "master_metrics_sha256": sha256_file(MASTER_PATH),
        "arm4_invalid_taxonomy": {
            "rules": {
                "order": CATEGORIES,
                "exact_held_out_near_ood_intent": "string equals one of the 30 held-out intent names; exact_held_out_matching_own_row_intent counts those that also equal the true intent of their own row",
                "abstention_like": f"contains a whole word from {sorted(ABSTENTION_WORDS)} or the phrase '{ABSTENTION_PHRASE}'",
                "plausible_invented_intent": "lowercase words or digits joined by single underscores or spaces, not an ID or held-out intent name",
                "other": "anything else",
            },
            "interpretation_note": "CLINC150 is public, so an exact held-out name may reflect pretraining exposure to the label set rather than generalization; this data cannot separate the two.",
            **taxonomy,
        },
        "arm4_truncation": {
            "max_generated_tokens_observed": observed,
            "limit": executed_limit,
            "n_truncated_invalid": sum(t["n_truncated_invalid"] for t in taxonomy.values()),
        },
        "arm4_max_new_tokens_audit": {
            "config_value": config_limit,
            "executed_value": executed_limit,
            "max_observed": observed,
            "impact": "none" if observed <= config_limit else "possible",
        },
        "no_intent_case": intent_case(master, label_map["id2label"]),
        "top5_high_confidence_near_ood_failures": {
            arm: {v: master["per_domain_near_ood"]["arms"][arm][v]["top5_failure_intents"] for v in VARIANTS} for arm in ALL_ARMS
        },
    }
    write_json(OUT_PATH, payload)

    brief = {
        sp: {
            "invalid": round(t["invalid_rate"]["mean"], 4),
            "n": t["n_invalid_total"],
            "own_row": t["exact_held_out_matching_own_row_intent"]["count_total"],
            **{c: [t["categories"][c]["count_total"], round(t["categories"][c]["share_of_invalid"]["mean"], 4)] for c in CATEGORIES},
        }
        for sp, t in taxonomy.items()
    }
    case = payload["no_intent_case"]
    brief["no_case"] = {a: {"yes": round(e["yes_share"]["mean"], 3), "auroc_cal": [round(x, 3) for x in e["cal"]["auroc"]["per_seed"].values()]} for a, e in case["arms"].items()}
    brief["seed_dependent"], brief["audit"] = case["seed_dependent"], payload["arm4_max_new_tokens_audit"]
    print(json.dumps(brief, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
