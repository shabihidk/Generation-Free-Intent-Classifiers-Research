#!/usr/bin/env python3
"""Deterministic builder for the CLINC150-Shift benchmark (Phase 2).

Constructs the domain-stratified 120-ID / 30-Near-OOD / 1,000-Far-OOD splits
from official CLINC150 (`clinc/clinc_oos`, `plus` configuration) and the
official Larson et al. (2019) 10-domain mapping (`data/raw/domains.json`).

Hygiene guarantees:
  1. Domain-stratified deterministic holdout with locked `split_seed` from
     `configs/experiment.yaml` (12 ID + 3 Near-OOD intents per domain).
  2. Strict OOS exclusion from train/val (all 250 train OOS and 100 val OOS
     rows from `clinc_oos` `plus` are discarded).
  3. Explicit upstream cross-split duplicate resolution: any normalized text
     appearing across splits (or duplicated inside val/test) in raw CLINC150
     is consolidated deterministically into `train_id` by swapping with an
     uncolliding, unique `train_id` utterance of the exact same intent.
     Preserves exact locked class counts (12,000 / 2,400 / 3,600 / 900 / 1,000),
     original utterances, and original labels while achieving zero leakage.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import datasets.config
import huggingface_hub.constants as hf_constants
import requests
import yaml
from datasets import DownloadConfig, load_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.text_utils import normalize_text, normalize_text_space, write_jsonl

DOMAINS_URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/domains.json"


def load_experiment_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_domains_mapping(domains_path: Path) -> dict[str, list[str]]:
    if domains_path.exists():
        return json.loads(domains_path.read_text(encoding="utf-8"))
    resp = requests.get(DOMAINS_URL, timeout=30)
    resp.raise_for_status()
    domains = resp.json()
    domains_path.parent.mkdir(parents=True, exist_ok=True)
    domains_path.write_text(json.dumps(domains, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return domains


def load_clinc_plus(hf_source: str, hf_subset: str):
    """Load CLINC150 plus cleanly across datasets >= 5.x (namespace required) and offline caches."""
    candidates = [hf_source]
    if "/" not in hf_source and hf_source == "clinc_oos":
        candidates = ["clinc/clinc_oos", "clinc_oos"]

    last_err: Exception | None = None
    prev_ds_offline = datasets.config.HF_DATASETS_OFFLINE
    prev_hub_const_offline = hf_constants.HF_HUB_OFFLINE
    prev_hub_offline = os.environ.get("HF_HUB_OFFLINE")
    try:
        datasets.config.HF_DATASETS_OFFLINE = True
        hf_constants.HF_HUB_OFFLINE = True
        os.environ["HF_HUB_OFFLINE"] = "1"
        for repo_id in candidates:
            try:
                return load_dataset(
                    repo_id,
                    hf_subset,
                    download_config=DownloadConfig(local_files_only=True),
                )
            except Exception as exc:
                last_err = exc
    finally:
        datasets.config.HF_DATASETS_OFFLINE = prev_ds_offline
        hf_constants.HF_HUB_OFFLINE = prev_hub_const_offline
        if prev_hub_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_hub_offline

    for repo_id in candidates:
        try:
            return load_dataset(repo_id, hf_subset)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to load CLINC150 dataset ({candidates}, {hf_subset}): {last_err}")


def _record_keys(text: str) -> tuple[str, str]:
    return (normalize_text(text), normalize_text_space(text))


def _count_cross_split_overlaps(
    buckets: dict[str, list[dict[str, Any]]],
    norm_fn=normalize_text,
) -> dict[str, int]:
    sets = {name: {norm_fn(r["text"]) for r in rows} for name, rows in buckets.items()}
    pairs = [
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
    ]
    return {f"{a}_vs_{b}": len(sets[a] & sets[b]) for a, b in pairs}


def resolve_upstream_overlaps(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    near_ood_rows: list[dict[str, Any]],
    far_ood_rows: list[dict[str, Any]],
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Consolidate upstream cross-split and within-eval duplicates strictly into train_id.

    Every row in val_id or test_id whose normalized text (under either punctuation-strip
    or punctuation-space normalization) collides with another split or duplicates another
    row in val_id/test_id is swapped deterministically with a unique, non-colliding
    train_id row of the EXACT SAME intent.
    """
    raw_buckets = {
        "train_id": train_rows,
        "val_id": val_rows,
        "test_id": test_rows,
        "test_near_ood": near_ood_rows,
        "test_far_ood": far_ood_rows,
    }
    raw_overlaps_strip = _count_cross_split_overlaps(raw_buckets, normalize_text)
    raw_overlaps_space = _count_cross_split_overlaps(raw_buckets, normalize_text_space)

    # Global occurrence counts across all five raw splits (both normalizers)
    all_rows = train_rows + val_rows + test_rows + near_ood_rows + far_ood_rows
    strip_counts = Counter(normalize_text(r["text"]) for r in all_rows)
    space_counts = Counter(normalize_text_space(r["text"]) for r in all_rows)

    ood_strip = {normalize_text(r["text"]) for r in near_ood_rows + far_ood_rows}
    ood_space = {normalize_text_space(r["text"]) for r in near_ood_rows + far_ood_rows}

    # Index train rows per intent that are strictly globally unique and OOD-disjoint
    train_by_intent: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(train_rows):
        train_by_intent[row["intent_name"]].append(idx)

    rng = random.Random(seed + 1000)
    candidate_pools: dict[str, list[int]] = {}
    for intent, indices in sorted(train_by_intent.items()):
        unique_indices = [
            idx
            for idx in indices
            if strip_counts[normalize_text(train_rows[idx]["text"])] == 1
            and space_counts[normalize_text_space(train_rows[idx]["text"])] == 1
            and normalize_text(train_rows[idx]["text"]) not in ood_strip
            and normalize_text_space(train_rows[idx]["text"]) not in ood_space
        ]
        rng.shuffle(unique_indices)
        candidate_pools[intent] = unique_indices

    # Track unique upstream colliding texts before swaps
    cross_split_unique_texts: set[str] = set()
    cross_intent_collisions: list[dict[str, Any]] = []
    text_to_splits_intents: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for split_name, rows in raw_buckets.items():
        for r in rows:
            text_to_splits_intents[normalize_text(r["text"])].add((split_name, r["original_intent"]))
    for norm_txt, pairs_set in sorted(text_to_splits_intents.items()):
        splits_present = {s for s, _ in pairs_set}
        intents_present = {i for _, i in pairs_set}
        if len(splits_present) > 1:
            cross_split_unique_texts.add(norm_txt)
            if len(intents_present) > 1:
                cross_intent_collisions.append(
                    {
                        "normalized_text": norm_txt,
                        "occurrences": sorted([{"split": s, "intent": i} for s, i in pairs_set], key=lambda x: (x["split"], x["intent"])),
                    }
                )

    swaps_performed: list[dict[str, Any]] = []

    def _swap_if_colliding(eval_rows: list[dict[str, Any]], split_label: str) -> None:
        for i, row in enumerate(eval_rows):
            s_key, sp_key = _record_keys(row["text"])
            is_dup = (
                strip_counts[s_key] > 1
                or space_counts[sp_key] > 1
                or s_key in ood_strip
                or sp_key in ood_space
            )
            if not is_dup:
                continue
            intent = row["intent_name"]
            pool = candidate_pools[intent]
            if not pool:
                raise RuntimeError(f"Exhausted unique train_id swap candidates for intent '{intent}'")
            train_idx = pool.pop()
            train_row = train_rows[train_idx]
            # Swap texts/metadata in place while preserving split membership tags
            eval_rows[i] = {
                **train_row,
                "split": split_label,
                "split_type": "id",
            }
            train_rows[train_idx] = {
                **row,
                "split": "train_id",
                "split_type": "id",
            }
            swaps_performed.append(
                {
                    "eval_split": split_label,
                    "intent_name": intent,
                    "moved_to_train_norm": s_key,
                }
            )

    _swap_if_colliding(val_rows, "val_id")
    _swap_if_colliding(test_rows, "test_id")

    post_buckets = {
        "train_id": train_rows,
        "val_id": val_rows,
        "test_id": test_rows,
        "test_near_ood": near_ood_rows,
        "test_far_ood": far_ood_rows,
    }
    post_overlaps_strip = _count_cross_split_overlaps(post_buckets, normalize_text)
    post_overlaps_space = _count_cross_split_overlaps(post_buckets, normalize_text_space)

    if any(v > 0 for v in post_overlaps_strip.values()) or any(v > 0 for v in post_overlaps_space.values()):
        raise RuntimeError(
            f"Non-zero overlaps remain after resolution: strip={post_overlaps_strip}, space={post_overlaps_space}"
        )

    dedup_audit = {
        "resolution_strategy": "within_intent_train_consolidation_swap",
        "upstream_cross_split_unique_norm_texts": len(cross_split_unique_texts),
        "upstream_cross_intent_collisions": cross_intent_collisions,
        "upstream_raw_overlaps_strip": raw_overlaps_strip,
        "upstream_raw_overlaps_space": raw_overlaps_space,
        "total_eval_rows_swapped_with_unique_train": len(swaps_performed),
        "swaps_by_eval_split": dict(Counter(s["eval_split"] for s in swaps_performed)),
        "post_resolution_overlaps_strip": post_overlaps_strip,
        "post_resolution_overlaps_space": post_overlaps_space,
    }
    return train_rows, val_rows, test_rows, dedup_audit


def build_clinc150_shift(
    config_path: Path = REPO_ROOT / "configs/experiment.yaml",
    domains_path: Path = REPO_ROOT / "data/raw/domains.json",
    output_dir: Path = REPO_ROOT / "data/processed",
) -> dict[str, Any]:
    cfg = load_experiment_config(config_path)
    ds_cfg = cfg["dataset"]
    seed = int(ds_cfg["split_seed"])
    hf_source = str(ds_cfg["hf_source"])
    hf_subset = str(ds_cfg["hf_subset"])

    domains = load_domains_mapping(domains_path)
    ds = load_clinc_plus(hf_source, hf_subset)

    intent_names: list[str] = list(ds["train"].features["intent"].names)
    if "oos" not in intent_names:
        raise RuntimeError("Expected 'oos' class in CLINC150 intent features.")
    in_scope_names = sorted(n for n in intent_names if n != "oos")
    if len(in_scope_names) != 150:
        raise RuntimeError(f"Expected 150 in-scope intents, got {len(in_scope_names)}")

    # Verify exact 10-domain x 15-intent partition matching CLINC150
    if len(domains) != int(ds_cfg["num_domains"]):
        raise RuntimeError(f"Expected {ds_cfg['num_domains']} domains, got {len(domains)}")
    domain_intents_all: list[str] = []
    intent_to_domain: dict[str, str] = {}
    for domain in sorted(domains.keys()):
        intents = sorted(domains[domain])
        if len(intents) != int(ds_cfg["intents_per_domain_total"]):
            raise RuntimeError(f"Domain '{domain}' has {len(intents)} intents, expected 15.")
        for intent in intents:
            intent_to_domain[intent] = domain
            domain_intents_all.append(intent)

    if sorted(domain_intents_all) != in_scope_names:
        missing = sorted(set(in_scope_names) - set(domain_intents_all))
        extra = sorted(set(domain_intents_all) - set(in_scope_names))
        raise RuntimeError(f"domains.json mismatch vs HF CLINC150: missing={missing}, extra={extra}")

    # Deterministic domain-stratified 12-ID / 3-Near-OOD holdout (PROTOCOL.md Section 3.1)
    rng = random.Random(seed)
    domain_splits: dict[str, dict[str, list[str]]] = {}
    id_intents_unsorted: list[str] = []
    near_ood_intents_unsorted: list[str] = []
    n_near = int(ds_cfg["near_ood_intents_per_domain"])

    for domain in sorted(domains.keys()):
        perm = sorted(domains[domain])
        rng.shuffle(perm)
        near_dom = sorted(perm[:n_near])
        id_dom = sorted(perm[n_near:])
        domain_splits[domain] = {
            "id_intents": id_dom,
            "near_ood_intents": near_dom,
        }
        near_ood_intents_unsorted.extend(near_dom)
        id_intents_unsorted.extend(id_dom)

    id_intents = sorted(id_intents_unsorted)
    near_ood_intents = sorted(near_ood_intents_unsorted)
    assert len(id_intents) == int(ds_cfg["num_id_classes"]) == 120
    assert len(near_ood_intents) == int(ds_cfg["num_near_ood_classes"]) == 30
    assert set(id_intents).isdisjoint(set(near_ood_intents))

    label2id = {name: idx for idx, name in enumerate(id_intents)}
    id2label = {str(idx): name for idx, name in enumerate(id_intents)}
    id_set = set(id_intents)
    near_set = set(near_ood_intents)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    near_ood_rows: list[dict[str, Any]] = []
    far_ood_rows: list[dict[str, Any]] = []

    excluded_oos_counts = {"train_oos": 0, "val_oos": 0}
    excluded_near_counts = {"train_near_ood": 0, "val_near_ood": 0}

    for hf_split, target_list, oos_key, near_key in [
        ("train", train_rows, "train_oos", "train_near_ood"),
        ("validation", val_rows, "val_oos", "val_near_ood"),
    ]:
        for row in ds[hf_split]:
            intent_name = intent_names[int(row["intent"])]
            text = str(row["text"]).strip()
            if intent_name == "oos":
                excluded_oos_counts[oos_key] += 1
                continue
            if intent_name in near_set:
                excluded_near_counts[near_key] += 1
                continue
            assert intent_name in id_set
            target_list.append(
                {
                    "text": text,
                    "label": label2id[intent_name],
                    "intent_name": intent_name,
                    "original_intent": intent_name,
                    "domain": intent_to_domain[intent_name],
                    "split_type": "id",
                    "split": "train_id" if hf_split == "train" else "val_id",
                }
            )

    for row in ds["test"]:
        intent_name = intent_names[int(row["intent"])]
        text = str(row["text"]).strip()
        if intent_name in id_set:
            test_rows.append(
                {
                    "text": text,
                    "label": label2id[intent_name],
                    "intent_name": intent_name,
                    "original_intent": intent_name,
                    "domain": intent_to_domain[intent_name],
                    "split_type": "id",
                    "split": "test_id",
                }
            )
        elif intent_name in near_set:
            near_ood_rows.append(
                {
                    "text": text,
                    "label": -1,
                    "intent_name": "oos_near",
                    "original_intent": intent_name,
                    "domain": intent_to_domain[intent_name],
                    "split_type": "near_ood",
                    "split": "test_near_ood",
                }
            )
        elif intent_name == "oos":
            far_ood_rows.append(
                {
                    "text": text,
                    "label": -1,
                    "intent_name": "oos_far",
                    "original_intent": "oos",
                    "domain": "oos",
                    "split_type": "far_ood",
                    "split": "test_far_ood",
                }
            )
        else:
            raise RuntimeError(f"Unexpected intent '{intent_name}' in test split")

    # Resolve upstream cross-split & within-eval duplicate strings deterministically
    train_rows, val_rows, test_rows, dedup_audit = resolve_upstream_overlaps(
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        near_ood_rows=near_ood_rows,
        far_ood_rows=far_ood_rows,
        seed=seed,
    )

    # Assign stable deterministic example_ids after final split assignment
    def _assign_ids(rows: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            rec = {"example_id": f"{prefix}_{idx:05d}", **row}
            out.append(rec)
        return out

    train_rows = _assign_ids(train_rows, "train_id")
    val_rows = _assign_ids(val_rows, "val_id")
    test_rows = _assign_ids(test_rows, "test_id")
    near_ood_rows = _assign_ids(near_ood_rows, "test_near_ood")
    far_ood_rows = _assign_ids(far_ood_rows, "test_far_ood")

    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {
        "train_id": write_jsonl(output_dir / "train_id.jsonl", train_rows),
        "val_id": write_jsonl(output_dir / "val_id.jsonl", val_rows),
        "test_id": write_jsonl(output_dir / "test_id.jsonl", test_rows),
        "test_near_ood": write_jsonl(output_dir / "test_near_ood.jsonl", near_ood_rows),
        "test_far_ood": write_jsonl(output_dir / "test_far_ood.jsonl", far_ood_rows),
    }

    label_map = {
        "dataset_name": ds_cfg["name"],
        "hf_source": "clinc/clinc_oos",
        "hf_subset": hf_subset,
        "split_seed": seed,
        "num_domains": len(domains),
        "num_id_classes": len(id_intents),
        "num_near_ood_classes": len(near_ood_intents),
        "id_intents": id_intents,
        "near_ood_intents": near_ood_intents,
        "label2id": label2id,
        "id2label": id2label,
        "intent_to_domain": intent_to_domain,
        "domain_splits": domain_splits,
        "excluded_upstream_counts": {**excluded_oos_counts, **excluded_near_counts},
        "upstream_dedup_audit": dedup_audit,
    }
    (output_dir / "label_map.json").write_text(
        json.dumps(label_map, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )

    summary = {
        "status": "OK",
        "counts": counts,
        "excluded_upstream_counts": label_map["excluded_upstream_counts"],
        "upstream_cross_split_unique_norm_texts": dedup_audit["upstream_cross_split_unique_norm_texts"],
        "upstream_cross_intent_collisions": len(dedup_audit["upstream_cross_intent_collisions"]),
        "total_eval_rows_swapped_with_unique_train": dedup_audit["total_eval_rows_swapped_with_unique_train"],
        "post_resolution_max_overlap": max(
            list(dedup_audit["post_resolution_overlaps_strip"].values())
            + list(dedup_audit["post_resolution_overlaps_space"].values())
        ),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic CLINC150-Shift splits.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiment.yaml")
    parser.add_argument("--domains", type=Path, default=REPO_ROOT / "data/raw/domains.json")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data/processed")
    args = parser.parse_args()

    summary = build_clinc150_shift(args.config, args.domains, args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
