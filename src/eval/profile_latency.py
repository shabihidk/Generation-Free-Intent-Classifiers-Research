#!/usr/bin/env python3
"""Phase 4 local latency and VRAM profile -> `results/latency_profile.json`.

Each arm runs in its own subprocess (clean CUDA peak statistics, no Windows commit
exhaustion) with the trained seed-42 checkpoint, batch size 1, 20 discarded warmup
calls and 200 measured calls over the same stratified `test_id` rows. The full protocol
is repeated in 3 passes with rotated arm order, because laptop GPU clocks drift; the
headline entry of an arm is its median-p50 pass and every pass is listed in `replicates`.

Run on an otherwise idle machine:
  .venv/Scripts/python.exe -m src.eval.profile_latency
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.cache import ALL_ARMS, DATA_DIR, LATENCY_PATH, MASTER_PATH, PRED_DIR, load_rows, read_json, write_json

SEED, N_WARMUP, N_MEASURED, BATCH_SIZE, MAX_NEW_TOKENS = 42, 20, 200, 1, 16
N_REPLICATES = 3
REPLICATE_POLICY = (
    "3 independent passes of the full 20-warmup / 200-call protocol with rotated arm order; each arm reports the pass "
    "with the median p50_ms, and all passes are listed under replicates in execution order"
)
REPLICATE_KEYS = ["p50_ms", "p95_ms", "p99_ms", "mean_ms", "peak_vram_gib", "prediction_agreement_with_cache"]
TIMED_REGION = (
    "token ids already on the GPU -> predicted label (Arms 1-3: class id; Arm 4: greedy label tokens) plus its "
    "confidence, including Arm 4 per-step log-probabilities; tokenization, label-string decoding and abstention "
    "thresholding are excluded for every arm"
)


def select_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic (measured, warmup) rows: 20 + 2 per domain, round-robin over its 12 intents."""
    rng = random.Random(SEED)
    tree: dict[str, dict[str, list[int]]] = {}
    for i, r in enumerate(rows):
        tree.setdefault(r["domain"], {}).setdefault(r["intent_name"], []).append(i)
    per_m, per_w = N_MEASURED // len(tree), N_WARMUP // len(tree)
    measured: list[int] = []
    warmup: list[int] = []
    for domain in sorted(tree):
        intents = sorted(tree[domain])
        rng.shuffle(intents)
        pools = [tree[domain][it] for it in intents]
        for pool in pools:
            rng.shuffle(pool)
        order = [pool[d] for d in range(max(map(len, pools))) for pool in pools if d < len(pool)]
        measured += order[:per_m]
        warmup += order[per_m : per_m + per_w]
    rng.shuffle(measured)
    rng.shuffle(warmup)
    return [rows[i] for i in measured], [rows[i] for i in warmup]


def gpu_state() -> dict[str, str]:
    fields = ["temperature.gpu", "pstate", "clocks.sm", "power.draw"]
    try:
        res = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"], capture_output=True, text=True, check=True
        )
        return dict(zip(fields, [x.strip() for x in res.stdout.splitlines()[0].split(",")]))
    except (OSError, subprocess.CalledProcessError, IndexError):
        return {}


def bound_kernels() -> dict[str, bool]:
    """Which Qwen3.5 linear-attention functions are bound to a non-PyTorch implementation."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    out = {}
    for label, attr in [
        ("gated_delta_rule", "torch_chunk_gated_delta_rule"),
        ("recurrent_gated_delta_rule", "torch_recurrent_gated_delta_rule"),
        ("causal_conv1d", "causal_conv1d_fn"),
    ]:
        # transformers wraps the function in a `Func` module whose forward closes over it
        forward = type(getattr(mq, attr)).forward
        fn = dict(zip(forward.__code__.co_freevars, forward.__closure__))["func"].cell_contents
        out[label] = bool(dict(zip(fn.__code__.co_freevars, fn.__closure__))["is_new_implementation"].cell_contents)
    return out


def build_arm(arm: str, rt: dict[str, Any], hw: dict[str, Any], label_map: dict[str, Any]) -> tuple[Any, Callable, Callable]:
    """Return (model, encode(text) -> ids, decide(ids, mask) -> (pred, conf tensor, n_generated))."""
    import torch
    import torch.nn.functional as F

    from src.models import arm1_modernbert as a1
    from src.models import arm2_qwen_head as a2
    from src.models import arm3_qwen_typed as a3
    from src.models.common import format_prompt, load_qwen35_causal_lm, load_tokenizer_offline_first

    ckpt = REPO_ROOT / "checkpoints" / f"{arm}_seed{SEED}"
    device, dtype, fast = rt["device"], rt["compute_dtype"], rt["use_fast_kernels"]
    max_len = int(hw["sequence_lengths"]["classification_max_seq_len"])
    qwen_id = "Qwen/Qwen3.5-0.8B"
    tok = load_tokenizer_offline_first("answerdotai/ModernBERT-base" if arm == "arm1_modernbert" else qwen_id)

    def encode_prompt(text: str) -> list[int]:
        return tok(format_prompt(text), truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]

    def decide_from_logits(logits: "torch.Tensor") -> tuple:
        conf, pred = torch.softmax(logits.float(), dim=-1).max(dim=-1)
        return pred, conf, None

    if arm == "arm1_modernbert":
        model = a1._load_modernbert(ckpt, use_fast_kernels=fast).to(device).eval()
        encode = lambda text: tok(text, truncation=True, max_length=max_len)["input_ids"]
        return model, encode, lambda ids, mask: decide_from_logits(model(input_ids=ids, attention_mask=mask).logits)

    if arm == "arm2_qwen_head":
        model = a2.QwenFixedHeadClassifier.load_checkpoint(ckpt, qwen_id, dtype, device, fast)
        return model, encode_prompt, lambda ids, mask: decide_from_logits(model(input_ids=ids, attention_mask=mask))

    if arm == "arm3_qwen_typed":
        anchors = [int(x) for x in read_json(PRED_DIR / "arm3_anchor_map.json")["anchor_token_ids"]]
        model = a3.QwenTypedReadoutClassifier.load_checkpoint(ckpt, anchors, qwen_id, dtype, device, fast)
        return model, encode_prompt, lambda ids, mask: decide_from_logits(model(input_ids=ids, attention_mask=mask))

    from peft import PeftModel

    base = load_qwen35_causal_lm(qwen_id, dtype=dtype, use_fast_kernels=fast).to(device)
    model = PeftModel.from_pretrained(base, ckpt, is_trainable=False).to(device).eval()
    model.base_model.model.config.use_cache = True
    eos, pad = int(tok.eos_token_id), int(tok.pad_token_id)
    label2id = {k: int(v) for k, v in label_map["label2id"].items()}

    def generate(ids: "torch.Tensor", mask: "torch.Tensor") -> tuple:
        out = model.generate(
            input_ids=ids,
            attention_mask=mask,
            do_sample=False,
            num_beams=1,
            max_new_tokens=MAX_NEW_TOKENS,
            eos_token_id=eos,
            pad_token_id=pad,
            return_dict_in_generate=True,
            output_scores=True,
            use_cache=True,
        )
        new = out.sequences[0, ids.shape[1] :]
        lp = torch.stack([F.log_softmax(s[0].float(), dim=-1)[t] for s, t in zip(out.scores, new)])
        return new, lp.mean().exp(), int(new.shape[0])

    model.decode_label = lambda new: label2id.get(tok.decode([t for t in new.tolist() if t != eos], skip_special_tokens=True).strip(), -1)
    return model, encode_prompt, generate


def worker(arm: str, out_path: Path) -> None:
    import torch

    from src.models.common import load_configs, resolve_runtime_settings, seed_everything

    _, hw = load_configs(REPO_ROOT / "configs/experiment.yaml", REPO_ROOT / "configs/hw_local_6gb.yaml")
    rt = resolve_runtime_settings(hw)
    assert rt["device"].type == "cuda", "latency profiling requires CUDA"
    seed_everything(SEED)
    rows = load_rows("test_id")
    measured, warmup = select_rows(rows)
    model, encode, decide = build_arm(arm, rt, hw, read_json(DATA_DIR / "label_map.json"))

    def to_gpu(row: dict[str, Any]) -> tuple["torch.Tensor", "torch.Tensor"]:
        ids = torch.tensor([encode(row["text"])], dtype=torch.long, device=rt["device"])
        return ids, torch.ones_like(ids)

    def timed(batch: tuple) -> tuple[float, tuple]:
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        with torch.amp.autocast("cuda", dtype=rt["compute_dtype"]):
            result = decide(*batch)
        torch.cuda.synchronize()
        return (time.perf_counter_ns() - t0) / 1e6, result

    warm_batches, batches = [to_gpu(r) for r in warmup], [to_gpu(r) for r in measured]
    load_peak = torch.cuda.max_memory_allocated() / 1024**3
    torch.cuda.reset_peak_memory_stats()
    before = gpu_state()
    gc.collect()
    gc.disable()
    with torch.inference_mode():
        for batch in warm_batches:
            timed(batch)
        results = [timed(batch) for batch in batches]
    gc.enable()
    after = gpu_state()
    peak = torch.cuda.max_memory_allocated() / 1024**3
    reserved = torch.cuda.max_memory_reserved() / 1024**3

    lat = np.array([r[0] for r in results], dtype=np.float64)
    preds = [model.decode_label(r[1][0]) if arm == "arm4_qwen_ar" else int(r[1][0][0]) for r in results]
    confs = np.array([float(r[1][1]) for r in results])
    assert np.isfinite(lat).all() and np.isfinite(confs).all()

    # The profiled model must be the one behind the cached Phase 3 predictions.
    where = {r["example_id"]: i for i, r in enumerate(rows)}
    sel = np.array([where[r["example_id"]] for r in measured])
    with np.load(PRED_DIR / f"{arm}_seed{SEED}.npz", allow_pickle=False) as z:
        cached = z["test_id_pred_id"][sel] if arm == "arm4_qwen_ar" else z["test_id_logits"][sel].argmax(axis=1)

    p50, p95, p99 = np.percentile(lat, [50, 95, 99])
    entry: dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(0),
        "batch_size": BATCH_SIZE,
        "n_warmup": len(warm_batches),
        "n_measured": len(lat),
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "mean_ms": float(lat.mean()),
        "std_ms": float(lat.std(ddof=1)),
        "throughput_qps": float(1000.0 / lat.mean()),
        "peak_vram_gib": float(peak),
        "peak_reserved_gib": float(reserved),
        "load_peak_vram_gib": float(load_peak),
        "precision": rt["precision_label"],
        "weights_dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
        "weights_source": f"checkpoints/{arm}_seed{SEED}",
        "lora_merged": False if arm != "arm1_modernbert" else None,
        "mean_input_tokens": float(np.mean([b[0].shape[1] for b in batches])),
        "mean_generated_tokens": float(np.mean([r[1][2] for r in results])) if arm == "arm4_qwen_ar" else 0.0,
        "prediction_agreement_with_cache": float(np.mean(np.array(preds) == cached)),
        "gpu_state_before": before,
        "gpu_state_after": after,
        "latencies_ms": [round(float(x), 4) for x in lat],
    }
    payload = {"entry": entry, "kernels_bound": bound_kernels(), "kernels_installed": rt["kernels"], "total_vram_gib": torch.cuda.get_device_properties(0).total_memory / 1024**3}
    out_path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")


def software_versions() -> dict[str, str]:
    import peft
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "transformers": transformers.__version__,
        "peft": peft.__version__,
    }


def hardware_tag(gpu_name: str, total_gib: float, fused: bool) -> str:
    short = "".join(gpu_name.replace("NVIDIA", "").replace("GeForce", "").replace("Laptop GPU", "").lower().split())
    return f"local_{short}_{round(total_gib)}gb_{platform.system().lower()}_{'fused_kernels' if fused else 'pytorch_fallback'}"


def merge_replicates(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Median-p50 pass as the headline entry plus a compact record of every pass."""
    median = sorted(entries, key=lambda e: e["p50_ms"])[len(entries) // 2]
    return {**median, "replicates": [{k: e[k] for k in REPLICATE_KEYS} for e in entries]}


def orchestrate(out_path: Path) -> None:
    env = {**os.environ, "TQDM_DISABLE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    results: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ALL_ARMS}
    with tempfile.TemporaryDirectory() as tmp:
        for rep in range(N_REPLICATES):
            for arm in ALL_ARMS[rep:] + ALL_ARMS[:rep]:
                part, log = Path(tmp) / f"{arm}_{rep}.json", REPO_ROOT / f"logs/phase4_latency_{arm}_rep{rep}.log"
                cmd = [sys.executable, "-m", "src.eval.profile_latency", "--worker", arm, "--output", str(part)]
                with log.open("w", encoding="utf-8") as fh:
                    subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, check=True)
                results[arm].append(read_json(part))

    first = results[ALL_ARMS[0]][0]
    measured, warmup = select_rows(load_rows("test_id"))
    ids = "\n".join(r["example_id"] for r in measured)
    fused = bool(first["kernels_bound"]["gated_delta_rule"])
    payload = {
        "schema_version": "phase4-latency-1.0",
        "generated_by": "src/eval/profile_latency.py",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware_tag": hardware_tag(first["entry"]["gpu_name"], first["total_vram_gib"], fused),
        "gpu_name": first["entry"]["gpu_name"],
        "total_vram_gib": first["total_vram_gib"],
        "os": platform.platform(),
        "software": software_versions(),
        "precision": first["entry"]["precision"],
        "fast_kernels": first["kernels_installed"],
        "fast_kernels_bound_qwen35": first["kernels_bound"],
        "batch_size": BATCH_SIZE,
        "n_warmup": N_WARMUP,
        "n_measured": N_MEASURED,
        "n_replicates": N_REPLICATES,
        "replicate_policy": REPLICATE_POLICY,
        "timed_region": TIMED_REGION,
        "sampling": {
            "split": "test_id",
            "seed": SEED,
            "stratification": "20 measured + 2 warmup rows per domain, round-robin over its 12 intents; warmup rows are disjoint from measured rows",
            "measured_example_ids_sha256": hashlib.sha256(ids.encode("utf-8")).hexdigest(),
        },
        "peak_vram_definition": "torch.cuda.max_memory_allocated over warmup + measured calls, weights included, statistics reset after loading",
        "arms": {arm: merge_replicates([r["entry"] for r in results[arm]]) for arm in ALL_ARMS},
    }
    write_json(out_path, payload)
    if out_path == LATENCY_PATH and MASTER_PATH.exists():
        from src.eval.run_phase4_eval import refresh_links

        refresh_links()
    keys = ["p50_ms", "p95_ms", "peak_vram_gib", "mean_generated_tokens", "prediction_agreement_with_cache"]
    brief = {a: {**{k: round(payload["arms"][a][k], 3) for k in keys}, "p50_all": [round(r["p50_ms"], 1) for r in payload["arms"][a]["replicates"]]} for a in ALL_ARMS}
    print(json.dumps({"tag": payload["hardware_tag"], **brief}, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", choices=ALL_ARMS, help="internal: profile one arm in this process")
    ap.add_argument("--output", type=Path, default=LATENCY_PATH)
    args = ap.parse_args()
    if args.worker:
        worker(args.worker, args.output)
    else:
        orchestrate(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
