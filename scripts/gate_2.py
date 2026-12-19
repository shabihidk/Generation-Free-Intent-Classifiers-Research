#!/usr/bin/env python3
"""
Phase 2 Deterministic Verification Gate (`scripts/gate_2.py`)
GIKI FCSE CS 493 CCP — Group 35:
"When Do Generation-Free Language Models Become Overconfident?
 Evaluating Calibration Under Near-OOD Intent Shift"

Independently audits the constructed CLINC150-Shift benchmark and exits 0 ONLY
if every assertion passes:
  1. Exact split counts, schema hygiene, 1-to-1 alignment, and 10-domain balance
     (12 ID + 3 Near-OOD intents per domain).
  2. Strict zero normalized-text overlap across train/val/test/Near-OOD/Far-OOD
     (logging upstream raw CLINC150 duplicates resolved during build).
  3. Statistical verification via `sentence-transformers/all-MiniLM-L6-v2` ID
     centroids confirming mean_cos_sim(ID, Near-OOD) > mean_cos_sim(ID, Far-OOD)
     with one-sided Mann-Whitney U and Welch's t-test p < 0.01.
  4. Independent Lexical-Shift embedding check confirming 100% cosine_sim >= 0.85,
     >= 95% lexical modification rate, and valid 50-row `data/lexical_audit_50.csv`.
  5. Writes compact (< 2 KB) reproducible audit summary to `data/dataset_audit.json`
     with SHA-256 hashes of all 6 `.jsonl` files.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.embedder import DEFAULT_EMBED_MODEL, MiniLMEmbedder
from src.data.text_utils import (
    normalize_text,
    normalize_text_space,
    read_jsonl,
    sha256_file,
)

PROCESSED_DIR = REPO_ROOT / "data/processed"
LABEL_MAP_PATH = PROCESSED_DIR / "label_map.json"
AUDIT_CSV_PATH = REPO_ROOT / "data/lexical_audit_50.csv"
AUDIT_JSON_PATH = REPO_ROOT / "data/dataset_audit.json"
CONFIG_PATH = REPO_ROOT / "configs/experiment.yaml"

SPLIT_FILES = {
    "train_id": PROCESSED_DIR / "train_id.jsonl",
    "val_id": PROCESSED_DIR / "val_id.jsonl",
    "test_id": PROCESSED_DIR / "test_id.jsonl",
    "test_lexical_shift": PROCESSED_DIR / "test_lexical_shift.jsonl",
    "test_near_ood": PROCESSED_DIR / "test_near_ood.jsonl",
    "test_far_ood": PROCESSED_DIR / "test_far_ood.jsonl",
}

EXPECTED_COUNTS = {
    "train_id": 12000,
    "val_id": 2400,
    "test_id": 3600,
    "test_lexical_shift": 3600,
    "test_near_ood": 900,
    "test_far_ood": 1000,
}

EXPECTED_CSV_HEADER = [
    "example_id",
    "domain",
    "intent_name",
    "original_text",
    "perturbed_text",
    "cosine_sim",
    "human_label_preserved_ok",
]


def _fail(errors: list[str], msg: str) -> None:
    errors.append(msg)
    print(f"[FAIL] {msg}", file=sys.stderr)


def main() -> int:
    errors: list[str] = []

    if not CONFIG_PATH.exists():
        _fail(errors, f"Missing config file: {CONFIG_PATH}")
        return 1
    if not LABEL_MAP_PATH.exists():
        _fail(errors, f"Missing label map: {LABEL_MAP_PATH}")
        return 1

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    label_map = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))

    # Verify config alignment
    exp_cfg_counts = cfg["dataset"]["expected_counts"]
    cfg_checks = {
        "train_id": int(exp_cfg_counts["id_train"]),
        "val_id": int(exp_cfg_counts["id_val"]),
        "test_id": int(exp_cfg_counts["id_test"]),
        "test_lexical_shift": int(exp_cfg_counts["lexical_id_test"]),
        "test_near_ood": int(exp_cfg_counts["near_ood_test"]),
        "test_far_ood": int(exp_cfg_counts["far_ood_test"]),
    }
    if cfg_checks != EXPECTED_COUNTS:
        _fail(errors, f"Expected counts mismatch vs configs/experiment.yaml: {cfg_checks}")

    # 1. Load all 6 JSONL files and check counts + schema + domain balance
    splits: dict[str, list[dict[str, Any]]] = {}
    actual_counts: dict[str, int] = {}
    sha256_hashes: dict[str, str] = {}

    for name, path in SPLIT_FILES.items():
        if not path.exists():
            _fail(errors, f"Missing split file: {path}")
            continue
        rows = read_jsonl(path)
        splits[name] = rows
        actual_counts[name] = len(rows)
        sha256_hashes[path.name] = sha256_file(path)
        if len(rows) != EXPECTED_COUNTS[name]:
            _fail(errors, f"{name}: expected {EXPECTED_COUNTS[name]} rows, got {len(rows)}")

    if errors:
        return 1

    # Domain balance verification from label_map + actual splits
    id_intents = label_map["id_intents"]
    near_ood_intents = label_map["near_ood_intents"]
    domain_splits = label_map["domain_splits"]
    if len(id_intents) != 120 or len(near_ood_intents) != 30:
        _fail(errors, f"Expected 120 ID / 30 Near-OOD intents, got {len(id_intents)} / {len(near_ood_intents)}")
    if not set(id_intents).isdisjoint(set(near_ood_intents)):
        _fail(errors, "ID intents and Near-OOD intents overlap in label_map.json")
    if len(domain_splits) != 10:
        _fail(errors, f"Expected 10 domains, got {len(domain_splits)}")

    domain_balance_ok = True
    for dom, d_info in sorted(domain_splits.items()):
        if len(d_info["id_intents"]) != 12 or len(d_info["near_ood_intents"]) != 3:
            domain_balance_ok = False
            _fail(
                errors,
                f"Domain '{dom}' imbalance: {len(d_info['id_intents'])} ID, {len(d_info['near_ood_intents'])} Near-OOD",
            )

    # Row-level schema validation
    for split_name in ("train_id", "val_id", "test_id", "test_lexical_shift"):
        seen_ids: set[str] = set()
        intent_counts: Counter[int] = Counter()
        for idx, row in enumerate(splits[split_name]):
            txt = row.get("text")
            if not isinstance(txt, str) or not txt.strip():
                _fail(errors, f"{split_name}[{idx}] has missing/empty text")
                break
            lab = row.get("label")
            if not isinstance(lab, int) or not (0 <= lab < 120):
                _fail(errors, f"{split_name}[{idx}] out-of-range label: {lab}")
                break
            if row.get("intent_name") != id_intents[lab]:
                _fail(errors, f"{split_name}[{idx}] intent_name mismatch for label {lab}")
                break
            eid = row.get("example_id")
            if not isinstance(eid, str) or eid in seen_ids:
                _fail(errors, f"{split_name}[{idx}] invalid/duplicate example_id: {eid}")
                break
            seen_ids.add(eid)
            intent_counts[lab] += 1

        expected_per_class = {"train_id": 100, "val_id": 20, "test_id": 30, "test_lexical_shift": 30}[split_name]
        if len(intent_counts) != 120 or any(c != expected_per_class for c in intent_counts.values()):
            _fail(errors, f"{split_name}: per-intent counts deviate from {expected_per_class} across 120 classes")

    # Near-OOD schema check
    near_intent_counts: Counter[str] = Counter()
    for idx, row in enumerate(splits["test_near_ood"]):
        txt = row.get("text")
        if not isinstance(txt, str) or not txt.strip():
            _fail(errors, f"test_near_ood[{idx}] missing/empty text")
            break
        if row.get("label") != -1 or row.get("split_type") != "near_ood":
            _fail(errors, f"test_near_ood[{idx}] invalid label/split_type: {row.get('label')}, {row.get('split_type')}")
            break
        orig_intent = row.get("original_intent")
        if orig_intent not in near_ood_intents or row.get("domain") not in domain_splits:
            _fail(errors, f"test_near_ood[{idx}] invalid original_intent/domain: {orig_intent}, {row.get('domain')}")
            break
        near_intent_counts[orig_intent] += 1
    if len(near_intent_counts) != 30 or any(c != 30 for c in near_intent_counts.values()):
        _fail(errors, "test_near_ood: per-intent counts deviate from 30 across 30 Near-OOD intents")

    # Far-OOD schema check
    for idx, row in enumerate(splits["test_far_ood"]):
        txt = row.get("text")
        if not isinstance(txt, str) or not txt.strip():
            _fail(errors, f"test_far_ood[{idx}] missing/empty text")
            break
        if row.get("label") != -1 or row.get("split_type") != "far_ood":
            _fail(errors, f"test_far_ood[{idx}] invalid label/split_type")
            break

    # 1-to-1 alignment check between test_id and test_lexical_shift
    for idx, (r_id, r_lex) in enumerate(zip(splits["test_id"], splits["test_lexical_shift"])):
        if r_id["example_id"] != r_lex["example_id"] or r_id["label"] != r_lex["label"] or r_id["domain"] != r_lex["domain"]:
            _fail(errors, f"test_lexical_shift[{idx}] misaligned with test_id ({r_lex['example_id']} vs {r_id['example_id']})")
            break

    # 2. Strict Train/Val/Test Leakage Check (both punctuation-strip and punctuation-space)
    norm_sets_strip = {k: {normalize_text(r["text"]) for r in v} for k, v in splits.items()}
    norm_sets_space = {k: {normalize_text_space(r["text"]) for r in v} for k, v in splits.items()}

    leakage_pairs = [
        ("train_id", "val_id"),
        ("train_id", "test_id"),
        ("train_id", "test_near_ood"),
        ("train_id", "test_far_ood"),
        ("val_id", "test_id"),
        ("val_id", "test_near_ood"),
        ("val_id", "test_far_ood"),
        ("test_id", "test_near_ood"),
        ("test_id", "test_far_ood"),
        ("test_near_ood", "test_far_ood"),
        ("train_id", "test_lexical_shift"),
        ("val_id", "test_lexical_shift"),
    ]
    post_overlaps: dict[str, int] = {}
    for a, b in leakage_pairs:
        ov_strip = len(norm_sets_strip[a] & norm_sets_strip[b])
        ov_space = len(norm_sets_space[a] & norm_sets_space[b])
        ov = max(ov_strip, ov_space)
        post_overlaps[f"{a}_vs_{b}"] = ov
        if ov > 0:
            _fail(errors, f"Leakage detected between {a} and {b}: strip={ov_strip}, space={ov_space}")

    max_post_overlap = max(post_overlaps.values())

    # 3. Embedding-Distance Statistical Verification (Near-OOD vs Far-OOD)
    embedder = MiniLMEmbedder(model_name=DEFAULT_EMBED_MODEL)

    train_embs = embedder.encode([r["text"] for r in splits["train_id"]], batch_size=256)
    train_labels = np.array([r["label"] for r in splits["train_id"]], dtype=np.int64)

    # Compute 120 L2-normalized ID intent centroids
    centroids = np.zeros((120, train_embs.shape[1]), dtype=np.float32)
    for c in range(120):
        mean_vec = train_embs[train_labels == c].mean(axis=0)
        norm_val = np.linalg.norm(mean_vec)
        if norm_val <= 1e-12:
            _fail(errors, f"Zero-norm centroid for class {c}")
            return 1
        centroids[c] = mean_vec / norm_val

    test_id_embs = embedder.encode([r["text"] for r in splits["test_id"]], batch_size=256)
    test_lex_embs = embedder.encode([r["text"] for r in splits["test_lexical_shift"]], batch_size=256)
    near_ood_embs = embedder.encode([r["text"] for r in splits["test_near_ood"]], batch_size=256)
    far_ood_embs = embedder.encode([r["text"] for r in splits["test_far_ood"]], batch_size=256)

    id_max_sim = (test_id_embs @ centroids.T).max(axis=1).astype(np.float64)
    near_max_sim = (near_ood_embs @ centroids.T).max(axis=1).astype(np.float64)
    far_max_sim = (far_ood_embs @ centroids.T).max(axis=1).astype(np.float64)

    mwu = stats.mannwhitneyu(near_max_sim, far_max_sim, alternative="greater")
    welch = stats.ttest_ind(near_max_sim, far_max_sim, equal_var=False, alternative="greater")

    if not (float(near_max_sim.mean()) > float(far_max_sim.mean())):
        _fail(
            errors,
            f"Near-OOD mean cosine sim ({near_max_sim.mean():.4f}) is NOT > Far-OOD ({far_max_sim.mean():.4f})",
        )
    if not (float(mwu.pvalue) < 0.01):
        _fail(errors, f"Mann-Whitney U one-sided p={float(mwu.pvalue):.4e} >= 0.01")
    if not (float(welch.pvalue) < 0.01):
        _fail(errors, f"Welch t-test one-sided p={float(welch.pvalue):.4e} >= 0.01")

    # 4. Independent Lexical-Shift Integrity Check + 50-row CSV audit
    lex_pair_sims = np.sum(test_id_embs * test_lex_embs, axis=1).astype(np.float64)
    lex_min_sim = float(lex_pair_sims.min())
    lex_mean_sim = float(lex_pair_sims.mean())
    lex_std_sim = float(lex_pair_sims.std(ddof=1))
    lex_pct_ge_085 = float(np.mean(lex_pair_sims >= 0.85) * 100.0)

    raw_mod_rate = float(
        np.mean([a["text"] != b["text"] for a, b in zip(splits["test_id"], splits["test_lexical_shift"])])
    )
    norm_mod_rate = float(
        np.mean(
            [
                normalize_text(a["text"]) != normalize_text(b["text"])
                for a, b in zip(splits["test_id"], splits["test_lexical_shift"])
            ]
        )
    )

    if lex_min_sim < 0.85:
        n_below = int(np.sum(lex_pair_sims < 0.85))
        _fail(errors, f"Lexical-Shift semantic check failed: {n_below} rows < 0.85 (min={lex_min_sim:.4f})")
    if raw_mod_rate < 0.95:
        _fail(errors, f"Lexical-Shift modification rate {raw_mod_rate:.4f} < 0.95")

    csv_row_count = 0
    if not AUDIT_CSV_PATH.exists():
        _fail(errors, f"Missing human audit CSV: {AUDIT_CSV_PATH}")
    else:
        with AUDIT_CSV_PATH.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != EXPECTED_CSV_HEADER:
                _fail(errors, f"Audit CSV header mismatch: {reader.fieldnames}")
            csv_rows = list(reader)
            csv_row_count = len(csv_rows)
            if csv_row_count != 50:
                _fail(errors, f"Expected 50 rows in {AUDIT_CSV_PATH}, got {csv_row_count}")
            id_by_eid = {r["example_id"]: r for r in splits["test_id"]}
            lex_by_eid = {r["example_id"]: r for r in splits["test_lexical_shift"]}
            for r in csv_rows:
                eid = r["example_id"]
                if eid not in id_by_eid or r["original_text"] != id_by_eid[eid]["text"] or r["perturbed_text"] != lex_by_eid[eid]["text"]:
                    _fail(errors, f"Audit CSV row {eid} does not match processed jsonl files")
                    break

    if errors:
        print(f"GATE 2 FAILED ({len(errors)} error(s)).", file=sys.stderr)
        return 1

    # 5. Write compact (< 2 KB) dataset_audit.json
    dedup = label_map["upstream_dedup_audit"]
    audit_payload: dict[str, Any] = {
        "gate_2_status": "PASS",
        "seed": int(label_map["split_seed"]),
        "splits": actual_counts,
        "domains": {
            "count": 10,
            "id_per_domain": 12,
            "near_ood_per_domain": 3,
            "balanced": domain_balance_ok,
        },
        "leakage": {
            "post_resolution_max_overlap": max_post_overlap,
            "upstream_raw_cross_split_unique": int(dedup["upstream_cross_split_unique_norm_texts"]),
            "upstream_cross_intent_collisions": len(dedup["upstream_cross_intent_collisions"]),
            "eval_rows_swapped_with_unique_train": int(dedup["total_eval_rows_swapped_with_unique_train"]),
        },
        "centroid_cos_sim": {
            "model": DEFAULT_EMBED_MODEL,
            "id_mean": round(float(id_max_sim.mean()), 4),
            "id_std": round(float(id_max_sim.std(ddof=1)), 4),
            "near_ood_mean": round(float(near_max_sim.mean()), 4),
            "near_ood_std": round(float(near_max_sim.std(ddof=1)), 4),
            "far_ood_mean": round(float(far_max_sim.mean()), 4),
            "far_ood_std": round(float(far_max_sim.std(ddof=1)), 4),
            "mwu_p": float(f"{float(mwu.pvalue):.3e}"),
            "welch_t": round(float(welch.statistic), 4),
            "welch_p": float(f"{float(welch.pvalue):.3e}"),
        },
        "lexical_shift": {
            "mean_cos": round(lex_mean_sim, 4),
            "std_cos": round(lex_std_sim, 4),
            "min_cos": round(lex_min_sim, 4),
            "pct_ge_085": round(lex_pct_ge_085, 2),
            "raw_mod_rate": round(raw_mod_rate, 4),
            "norm_mod_rate": round(norm_mod_rate, 4),
            "audit_csv_rows": csv_row_count,
        },
        "sha256": sha256_hashes,
    }

    serialized = json.dumps(audit_payload, indent=2) + "\n"
    size_bytes = len(serialized.encode("utf-8"))
    if size_bytes >= 2048:
        _fail(errors, f"data/dataset_audit.json is {size_bytes} bytes (>= 2048 bytes limit)")
        return 1

    AUDIT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON_PATH.write_text(serialized, encoding="utf-8", newline="\n")

    print(serialized, end="")
    print(f"[PASS] Gate 2 verified cleanly ({size_bytes} bytes audit summary).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
