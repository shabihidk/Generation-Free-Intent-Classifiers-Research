#!/usr/bin/env python3
"""
Phase 4 Deterministic Verification Gate (`scripts/gate_4.py`)
GIKI FCSE CS 493 CCP — Group 35

Exits 0 ONLY if every check passes:
  1. Required outputs exist and parse as strict JSON; the T4 runner compiles and shares the
     local latency schema; linked blocks and input hashes in master_metrics.json are current.
  2. Independent re-computation from the seed-42 caches of arms 1, 3 and 4 (this file imports
     nothing from `src/`): accuracy, top-1 BCE, Adaptive ECE, Near-OOD AUROC and AURC within
     1e-6, plus DeLong z and McNemar counts for two pairs.
  3. No NaN / Inf anywhere, and every pool-level and domain-level OOD AUROC > 0.50.
  4. All 4 arms profiled on the same GPU: batch size 1, 200 measured calls, peak VRAM <= 5.5 GiB.
  5. Writes `results/phase4_summary.json` (< 2048 bytes).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import py_compile
import sys
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = REPO_ROOT / "results/predictions"
ARMS = ["arm1_modernbert", "arm2_qwen_head", "arm3_qwen_typed", "arm4_qwen_ar"]
SEEDS = ["42", "1337", "2026"]
REGIMES = {"id_plus_near_ood": "test_near_ood", "id_plus_far_ood": "test_far_ood"}
TOL = 1e-6
EPS = 1e-7
T4_SCRIPT = REPO_ROOT / "scripts/colab_t4_latency_benchmark.py"
T4_DOC = REPO_ROOT / "docs/t4_latency_instructions.md"

errors: list[str] = []


def check(ok: bool, msg: str) -> bool:
    if not ok:
        errors.append(msg)
        print(f"[FAIL] {msg}", file=sys.stderr)
    return bool(ok)


def strict_load(path: Path) -> Any:
    def reject(token: str) -> None:
        raise ValueError(f"non-finite constant {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def leaves(obj: Any, path: tuple = ()) -> Iterator[tuple[tuple, Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, path + (str(i),))
    else:
        yield path, obj


# --------------------------------------------------------------------------- check 2 helpers
def example_hash(split: str) -> list[int]:
    out = []
    with (REPO_ROOT / f"data/processed/{split}.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                digest = hashlib.sha256(json.loads(line)["example_id"].encode("utf-8")).hexdigest()
                out.append(int(digest[:16], 16))
    return out


def load_split(arm: str, split: str, variant: str, ranking_rule: str) -> dict[str, np.ndarray]:
    with np.load(PRED_DIR / f"{arm}_seed42.npz", allow_pickle=False) as z:
        y = z[f"{split}_labels"]
        if arm == "arm4_qwen_ar":
            if ranking_rule != "seq_logprob_sum_over_seq_len_f64":
                raise ValueError(f"unknown arm4_ranking_score {ranking_rule!r}")
            conf = z[f"{split}_seq_conf_{variant}"].astype(np.float64)
            score = np.float64(z[f"{split}_seq_logprob_sum"]) / np.float64(z[f"{split}_seq_len"])
            pred = z[f"{split}_pred_id"]
        else:
            t = 1.0 if variant == "raw" else float(z["temperature_star"])
            s = z[f"{split}_logits"].astype(np.float64) / t
            s -= s.max(axis=1, keepdims=True)
            p = np.exp(s)
            p /= p.sum(axis=1, keepdims=True)
            conf, pred = p.max(axis=1), p.argmax(axis=1)
            score = conf
    return {"conf": conf, "score": score, "correct": ((pred == y) & (y >= 0)).astype(float)}


def recompute(arm: str, variant: str, rule: str, hashes: dict[str, list[int]]) -> dict[str, float]:
    a, o = load_split(arm, "test_id", variant, rule), load_split(arm, "test_near_ood", variant, rule)
    n = len(a["conf"])
    p = np.clip(a["conf"], EPS, 1 - EPS)
    bce = -np.mean(np.where(a["correct"] == 1, np.log(p), np.log(1 - p)))

    desc = sorted(range(n), key=lambda i: (-a["score"][i], hashes["test_id"][i]))
    ece = 0.0
    for b in np.array_split(np.array(desc[::-1]), 15):
        ece += len(b) / n * abs(a["correct"][b].mean() - a["conf"][b].mean())

    score = np.concatenate([a["score"], o["score"]])
    is_ood = np.r_[np.zeros(n), np.ones(len(o["score"]))]
    correct = np.concatenate([a["correct"], o["correct"]])
    keys = hashes["test_id"] + hashes["test_near_ood"]
    wrong, risks = 0.0, []
    for k, i in enumerate(sorted(range(len(score)), key=lambda i: (-score[i], keys[i])), start=1):
        wrong += 1.0 - correct[i]
        risks.append(wrong / k)
    return {
        "accuracy": float(a["correct"].mean()),
        "top1_bce": float(bce),
        "adaptive_ece_15": float(ece),
        "auroc": float(roc_auc_score(is_ood, -score)),
        "aurc": math.fsum(risks) / len(risks),
    }


def naive_delong_z(a: tuple, b: tuple) -> float:
    """O(mn) DeLong z from explicit pairwise comparisons (the pipeline uses mid-ranks)."""

    def parts(s_id: np.ndarray, s_ood: np.ndarray) -> tuple:
        k = (s_id[:, None] > s_ood[None, :]) + 0.5 * (s_id[:, None] == s_ood[None, :])
        return k.mean(), k.mean(axis=1), k.mean(axis=0)

    pa, pb = parts(*a), parts(*b)
    cov = np.cov(pa[1], pb[1]) / len(a[0]) + np.cov(pa[2], pb[2]) / len(a[1])
    return float((pa[0] - pb[0]) / math.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]))


# --------------------------------------------------------------------------- checks
def check_structure(master: dict, stats: dict, lat: dict, res: Path) -> None:
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}_seed{seed}.npz"
            check(master["inputs_sha256"].get(name) == sha256(PRED_DIR / name), f"stale or missing input hash for {name}")
    check(master["efficiency"]["source_sha256"] == sha256(res / "latency_profile.json"), "master efficiency block is stale")
    check(master["statistical_tests"]["source_sha256"] == sha256(res / "stat_tests.json"), "master statistical_tests block is stale")
    check(set(master["ablations"]) == {"raw_vs_temp_scaled", "scoring_function", "readout_paradigm_isolation"}, "ablation set mismatch")
    iso = master["ablations"]["readout_paradigm_isolation"]["arms"]
    check(set(iso) == set(ARMS[1:]), "readout_paradigm_isolation must cover exactly the 3 Qwen arms")
    for arm in ARMS:
        for key in ("p50_ms", "p95_ms", "peak_vram_gib"):
            check(master["efficiency"]["arms"][arm][key] == lat["arms"][arm][key], f"efficiency {arm}/{key} differs from latency profile")
        if arm in iso:
            check(iso[arm].get("efficiency") == master["efficiency"]["arms"][arm], f"ablation 3 efficiency missing for {arm}")
    audit = master["human_lexical_audit"]
    check(audit["n_rows"] == 50 and audit["preservation_rate"] == audit["n_preserved"] / audit["n_rows"], "human lexical audit block invalid")

    pairs = stats["pairs"]["matched_backbone_preregistered"] + stats["pairs"]["encoder_comparisons"]
    check(len(set(pairs)) == 6, "expected 6 distinct pairs")
    scopes = SEEDS + ["pooled_3N", "pooled_clustered"]
    for regime in ("test_id", "test_lexical_shift", *REGIMES):
        for variant in ("raw", "cal"):
            for metric, by_scope in stats["paired_bootstrap"][regime][variant].items():
                for scope in scopes:
                    cell = by_scope[scope]
                    ok = set(cell) == set(pairs) and all(
                        0 < c["p"] <= 1 and c["p_holm_family6"] >= c["p"] and c["ci95_low"] <= c["ci95_high"] for c in cell.values()
                    )
                    check(ok, f"bootstrap cell invalid: {regime}/{variant}/{metric}/{scope}")


def check_recomputation(master: dict, stats: dict) -> int:
    rule = master["conventions"]["arm4_ranking_score"]
    hashes = {sp: example_hash(sp) for sp in ("test_id", "test_near_ood")}
    n = 0
    for arm in ("arm1_modernbert", "arm3_qwen_typed", "arm4_qwen_ar"):
        for variant in ("raw", "cal"):
            block = master["track_a_all_arms"][arm][variant]
            for metric, value in recompute(arm, variant, rule, hashes).items():
                regime = "id_plus_near_ood" if metric in ("auroc", "aurc") else "test_id"
                stored = block[regime][metric]["per_seed"]["42"]
                check(abs(stored - value) <= TOL, f"{arm}/{variant}/{metric}: stored {stored:.9f} vs recomputed {value:.9f}")
                n += 1
    for other in ("arm1_modernbert", "arm4_qwen_ar"):
        pair = f"arm3_qwen_typed_vs_{other}"
        views = [[load_split(arm, sp, "raw", rule) for sp in ("test_id", "test_near_ood")] for arm in ("arm3_qwen_typed", other)]
        z = naive_delong_z(*[(v[0]["score"], v[1]["score"]) for v in views])
        stored_z = stats["delong_auroc"]["id_plus_near_ood"]["raw"]["42"][pair]["z"]
        check(abs(z - stored_z) <= TOL, f"DeLong z {pair}: stored {stored_z} vs {z}")
        ca, cb = views[0][0]["correct"], views[1][0]["correct"]
        mc = stats["mcnemar"]["test_id"]["42"][pair]
        check((mc["n10"], mc["n01"]) == (int((ca > cb).sum()), int((ca < cb).sum())), f"McNemar counts differ for {pair}")
        n += 2
    return n


def check_finite_and_oriented(docs: dict[str, dict]) -> tuple[int, float, list[str]]:
    for name, doc in docs.items():
        for path, v in leaves(doc):
            if isinstance(v, float) and not math.isfinite(v):
                check(False, f"non-finite value in {name}: {'/'.join(path)}")
    count, lowest, single_intent = 0, 1.0, []
    for path, v in leaves(docs["master_metrics.json"]):
        if "auroc" not in path or "std" in path or "delta_cal_minus_raw" in path or "statistical_tests" in path:
            continue
        if not isinstance(v, float):
            continue
        if "top5_failure_intents" in path:
            # One 30-row intent can truly rank above ID data; that is a finding, not a sign error.
            if v <= 0.5:
                single_intent.append("/".join(path[2:]))
            continue
        count, lowest = count + 1, min(lowest, v)
        check(v > 0.5, f"AUROC not oriented (> 0.50): {'/'.join(path)} = {v:.4f}")
    check(count > 0, "no AUROC values found")
    return count, lowest, single_intent


def check_latency(lat: dict, res: Path) -> None:
    arms = lat["arms"]
    check(set(arms) == set(ARMS), "latency profile must contain exactly the 4 arms")
    check(len({e["gpu_name"] for e in arms.values()} | {lat["gpu_name"]}) == 1, "arms were profiled on different GPUs")
    for arm, e in arms.items():
        check(e["batch_size"] == 1, f"{arm}: batch_size != 1")
        check(e["n_measured"] == 200 == len(e["latencies_ms"]), f"{arm}: n_measured != 200")
        check(e["n_warmup"] == 20, f"{arm}: n_warmup != 20")
        check(0 < e["peak_vram_gib"] <= 5.5, f"{arm}: peak VRAM {e['peak_vram_gib']} GiB")
        check(e["weights_source"] == f"checkpoints/{arm}_seed42", f"{arm}: unexpected weights_source")
        check(e["prediction_agreement_with_cache"] >= 0.98, f"{arm}: profiled model disagrees with cached predictions")
        for q, key in ((50, "p50_ms"), (95, "p95_ms"), (99, "p99_ms")):
            check(abs(np.percentile(e["latencies_ms"], q) - e[key]) < 1e-3, f"{arm}: {key} does not match latencies_ms")
        reps = [r["p50_ms"] for r in e["replicates"]]
        check(len(reps) == lat["n_replicates"] and e["p50_ms"] == sorted(reps)[len(reps) // 2], f"{arm}: headline is not the median pass")
    check(arms["arm4_qwen_ar"]["mean_generated_tokens"] > 1, "arm 4 generated-token count missing")
    fused = any(lat["fast_kernels_bound_qwen35"].values())
    check(lat["hardware_tag"].endswith("pytorch_fallback") != fused, "hardware_tag contradicts the bound kernel state")
    t4_out = res / "latency_profile_t4.json"
    if t4_out.exists():
        check("T4" in strict_load(t4_out)["gpu_name"].split(), "latency_profile_t4.json was not measured on a T4")


def dict_keys_in_source(path: Path) -> set[str]:
    """Every string key of dict literals in a Python file (static check, nothing is executed)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {k.value for n in ast.walk(tree) if isinstance(n, ast.Dict) for k in n.keys if isinstance(k, ast.Constant)}


def check_t4_runner(lat: dict) -> None:
    py_compile.compile(str(T4_SCRIPT), doraise=True)
    needed = set(lat) | {k for k in lat["arms"]["arm4_qwen_ar"]}
    missing = needed - dict_keys_in_source(T4_SCRIPT) - {"replicates"}
    check(not missing, f"T4 runner does not emit: {sorted(missing)}")


def build_summary(master: dict, lat: dict, n_recomputed: int) -> dict:
    def ms(leaf: dict) -> str:
        return f"{leaf['mean']:.4f}+/-{leaf['std']:.4f}"

    rows = {}
    for arm in ARMS:
        raw, cal = master["track_a_all_arms"][arm]["raw"], master["track_a_all_arms"][arm]["cal"]

        def rc(regime: str, metric: str) -> list[float]:
            return [round(v[regime][metric]["mean"], 4) for v in (raw, cal)]

        e = lat["arms"][arm]
        rows[arm] = {
            "id_acc": ms(raw["test_id"]["accuracy"]),
            "lex_acc": ms(raw["test_lexical_shift"]["accuracy"]),
            "id_ece": rc("test_id", "adaptive_ece_15"),
            "near_auroc": rc("id_plus_near_ood", "auroc"),
            "near_aurc": rc("id_plus_near_ood", "aurc"),
            "near_shift_ece": rc("id_plus_near_ood", "shift_adaptive_ece_15"),
            "far_auroc": rc("id_plus_far_ood", "auroc"),
            "schema_valid_id": round(raw["test_id"]["schema_valid_rate"]["mean"], 4),
            "p50_p95_ms": [round(e["p50_ms"], 1), round(e["p95_ms"], 1)],
            "vram_gib": round(e["peak_vram_gib"], 3),
        }
    return {
        "gate_4_status": "PASS",
        "note": "3-seed means; [a, b] = [raw, T*-calibrated]; latency seed 42, batch 1",
        "hardware_tag": lat["hardware_tag"],
        "recomputed_values_ok": n_recomputed,
        "arms": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 4 verification gate")
    ap.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    res = ap.parse_args().results_dir.resolve()
    summary_path = res / "phase4_summary.json"

    docs: dict[str, dict] = {}
    for name in ("master_metrics.json", "stat_tests.json", "latency_profile.json"):
        try:
            docs[name] = strict_load(res / name)
        except (OSError, ValueError) as exc:
            check(False, f"{name}: {exc}")
    check(T4_DOC.exists() and T4_DOC.stat().st_size > 0, "docs/t4_latency_instructions.md missing or empty")
    n_recomputed, auroc_count, auroc_min, intents = 0, 0, 0.0, []
    if len(docs) == 3:
        master, stats, lat = docs["master_metrics.json"], docs["stat_tests.json"], docs["latency_profile.json"]
        steps = [
            lambda: check_structure(master, stats, lat, res),
            lambda: check_latency(lat, res),
            lambda: check_t4_runner(lat),
        ]
        for step in steps:
            try:
                step()
            except Exception as exc:  # a malformed document must fail the gate, not crash it
                check(False, f"{type(exc).__name__}: {exc}")
        try:
            n_recomputed = check_recomputation(master, stats)
            auroc_count, auroc_min, intents = check_finite_and_oriented(docs)
        except Exception as exc:
            check(False, f"{type(exc).__name__}: {exc}")

    if not errors:
        rows = build_summary(docs["master_metrics.json"], docs["latency_profile.json"], n_recomputed)
        body = ",\n".join(f"  {json.dumps(a)}: {json.dumps(r)}" for a, r in rows.pop("arms").items())
        text = json.dumps(rows, indent=1)[:-2] + ',\n "arms": {\n' + body + "\n }\n}\n"
        if check(len(text.encode("utf-8")) < 2048, f"summary is {len(text.encode('utf-8'))} bytes (limit 2047)"):
            summary_path.write_text(text, encoding="utf-8", newline="\n")
            check(strict_load(summary_path)["gate_4_status"] == "PASS" and summary_path.stat().st_size < 2048, "summary failed re-read")

    if errors:
        summary_path.unlink(missing_ok=True)  # never leave a stale PASS behind
        print(f"GATE 4: FAIL ({len(errors)} error(s))")
        return 1
    print(
        f"GATE 4: PASS | recomputed {n_recomputed} values within {TOL} | {auroc_count} pool/domain AUROCs > 0.50 "
        f"(min {auroc_min:.4f}) | single-intent AUROC <= 0.50: {len(intents)} | summary {summary_path.stat().st_size} bytes"
    )
    for p in intents:
        print(f"  finding (not a sign error): {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
