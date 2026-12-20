#!/usr/bin/env python3
"""Portable T4 (Linux, FP16) latency and VRAM benchmark -> `results/latency_profile_t4.json`.

Single file: it needs only the cloned repository data, the four trained
`checkpoints/<arm>_seed42/` folders and `torch`, `transformers`, `peft`, `numpy`.
Protocol, sampled rows and JSON schema match `src/eval/profile_latency.py`:
batch size 1, 20 discarded warmup calls, 200 measured calls, one subprocess per arm,
3 passes with rotated arm order (headline = median-p50 pass).

  python scripts/colab_t4_latency_benchmark.py --repo-root . --checkpoints-dir checkpoints

See `docs/t4_latency_instructions.md`. Hub kernels stay disabled (`use_kernels=False`);
transformers still binds locally installed `fla` / `causal_conv1d` packages at import
time, and the output records which functions were actually bound.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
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

ALL_ARMS = ["arm1_modernbert", "arm2_qwen_head", "arm3_qwen_typed", "arm4_qwen_ar"]
SEED, N_WARMUP, N_MEASURED, BATCH_SIZE, MAX_NEW_TOKENS = 42, 20, 200, 1, 16
MAX_SEQ_LEN = 64
QWEN_ID, MODERNBERT_ID = "Qwen/Qwen3.5-0.8B", "answerdotai/ModernBERT-base"
PROMPT_TEMPLATE = "Classify the user intent.\nQuery: {text}\nIntent:"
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


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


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


def load_test_rows(repo: Path) -> list[dict[str, Any]]:
    with (repo / "data/processed/test_id.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def gpu_state() -> dict[str, str]:
    fields = ["temperature.gpu", "pstate", "clocks.sm", "power.draw"]
    try:
        res = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"], capture_output=True, text=True, check=True
        )
        return dict(zip(fields, [x.strip() for x in res.stdout.splitlines()[0].split(",")]))
    except (OSError, subprocess.CalledProcessError, IndexError):
        return {}


def installed_kernels() -> dict[str, bool]:
    names = {"triton": "triton", "flash_linear_attention": "fla", "causal_conv1d": "causal_conv1d"}
    return {label: importlib.util.find_spec(module) is not None for label, module in names.items()}


def bound_kernels() -> dict[str, bool]:
    """Which Qwen3.5 linear-attention functions are bound to a non-PyTorch implementation."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    out = {}
    for label, attr in [
        ("gated_delta_rule", "torch_chunk_gated_delta_rule"),
        ("recurrent_gated_delta_rule", "torch_recurrent_gated_delta_rule"),
        ("causal_conv1d", "causal_conv1d_fn"),
    ]:
        forward = type(getattr(mq, attr)).forward
        fn = dict(zip(forward.__code__.co_freevars, forward.__closure__))["func"].cell_contents
        out[label] = bool(dict(zip(fn.__code__.co_freevars, fn.__closure__))["is_new_implementation"].cell_contents)
    return out


def build_arm(arm: str, repo: Path, ckpt: Path, dtype: Any) -> tuple[Any, Callable, Callable]:
    """Return (model, encode(text) -> ids, decide(ids, mask) -> (pred, conf tensor, n_generated))."""
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODERNBERT_ID if arm == "arm1_modernbert" else QWEN_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def decide_from_logits(logits: "torch.Tensor") -> tuple:
        conf, pred = torch.softmax(logits.float(), dim=-1).max(dim=-1)
        return pred, conf, None

    if arm == "arm1_modernbert":
        model = AutoModelForSequenceClassification.from_pretrained(ckpt, use_kernels=False).to(device).eval()
        encode = lambda text: tok(text, truncation=True, max_length=MAX_SEQ_LEN)["input_ids"]
        return model, encode, lambda ids, mask: decide_from_logits(model(input_ids=ids, attention_mask=mask).logits)

    def encode_prompt(text: str) -> list[int]:
        return tok(PROMPT_TEMPLATE.format(text=text), truncation=True, max_length=MAX_SEQ_LEN, add_special_tokens=False)["input_ids"]

    base = AutoModelForCausalLM.from_pretrained(QWEN_ID, dtype=dtype, use_kernels=False).to(device)
    base.config.use_cache = arm == "arm4_qwen_ar"
    model = PeftModel.from_pretrained(base, ckpt, is_trainable=False).to(device).eval()
    causal_lm = model.base_model.model

    def last_hidden(ids: "torch.Tensor", mask: "torch.Tensor") -> "torch.Tensor":
        hidden = causal_lm.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        return hidden[torch.arange(hidden.size(0), device=device), mask.sum(dim=1) - 1]

    if arm == "arm2_qwen_head":
        head = torch.load(ckpt / "classifier_head.pt", map_location="cpu", weights_only=True)
        linear = torch.nn.Linear(int(head["hidden_size"]), int(head["num_labels"]), bias=True, dtype=torch.float32)
        linear.load_state_dict(head["classifier_state_dict"])
        linear.to(device).eval()
        return model, encode_prompt, lambda ids, mask: decide_from_logits(linear(last_hidden(ids, mask).float()))

    if arm == "arm3_qwen_typed":
        anchor_map = read_json(repo / "results/predictions/arm3_anchor_map.json")
        anchors = torch.tensor([int(x) for x in anchor_map["anchor_token_ids"]], device=device)
        return model, encode_prompt, lambda ids, mask: decide_from_logits(
            F.linear(last_hidden(ids, mask), causal_lm.lm_head.weight[anchors])
        )

    eos, pad = int(tok.eos_token_id), int(tok.pad_token_id)
    label2id = {k: int(v) for k, v in read_json(repo / "data/processed/label_map.json")["label2id"].items()}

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


def worker(arm: str, repo: Path, ckpt_dir: Path, precision: str, out_path: Path) -> None:
    import torch

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rows = load_test_rows(repo)
    measured, warmup = select_rows(rows)
    model, encode, decide = build_arm(arm, repo, ckpt_dir / f"{arm}_seed{SEED}", dtype)

    def to_gpu(row: dict[str, Any]) -> tuple["torch.Tensor", "torch.Tensor"]:
        ids = torch.tensor([encode(row["text"])], dtype=torch.long, device="cuda")
        return ids, torch.ones_like(ids)

    def timed(batch: tuple) -> tuple[float, tuple]:
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        with torch.amp.autocast("cuda", dtype=dtype):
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
    if not np.isfinite(confs).all():
        raise RuntimeError(f"{arm}: non-finite confidences under {precision}; these latencies are not valid")

    where = {r["example_id"]: i for i, r in enumerate(rows)}
    sel = np.array([where[r["example_id"]] for r in measured])
    with np.load(repo / f"results/predictions/{arm}_seed{SEED}.npz", allow_pickle=False) as z:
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
        "precision": precision,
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
    payload = {"entry": entry, "kernels_bound": bound_kernels(), "kernels_installed": installed_kernels(), "total_vram_gib": torch.cuda.get_device_properties(0).total_memory / 1024**3}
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


def merge_replicates(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Median-p50 pass as the headline entry plus a compact record of every pass."""
    median = sorted(entries, key=lambda e: e["p50_ms"])[len(entries) // 2]
    return {**median, "replicates": [{k: e[k] for k in REPLICATE_KEYS} for e in entries]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--checkpoints-dir", type=Path, help="default: <repo-root>/checkpoints")
    ap.add_argument("--precision", choices=["fp16", "bf16"], default="fp16", help="fp16 is the T4 protocol")
    ap.add_argument("--output", type=Path, help="default: <repo-root>/results/latency_profile_t4.json (T4 GPUs only)")
    ap.add_argument("--worker", choices=ALL_ARMS, help=argparse.SUPPRESS)
    args = ap.parse_args()
    repo = args.repo_root.resolve()
    ckpt_dir = (args.checkpoints_dir or repo / "checkpoints").resolve()
    if args.worker:
        worker(args.worker, repo, ckpt_dir, args.precision, args.output)
        return 0

    import torch

    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible. In Colab choose Runtime > Change runtime type > T4 GPU.")
    gpu_name = torch.cuda.get_device_name(0)
    is_t4 = "T4" in gpu_name.split()
    if args.output is None and not is_t4:
        sys.exit(f"Refusing to write latency_profile_t4.json from '{gpu_name}'. Pass --output for a non-T4 test run.")
    missing = [f"{a}_seed{SEED}" for a in ALL_ARMS if not (ckpt_dir / f"{a}_seed{SEED}").is_dir()]
    if missing:
        sys.exit(f"Missing trained checkpoints in {ckpt_dir}: {missing}. See docs/t4_latency_instructions.md.")

    out_path = (args.output or repo / "results/latency_profile_t4.json").resolve()
    env = {**os.environ, "TQDM_DISABLE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"}
    results: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ALL_ARMS}
    with tempfile.TemporaryDirectory() as tmp:
        for rep in range(N_REPLICATES):
            for arm in ALL_ARMS[rep:] + ALL_ARMS[:rep]:
                part = Path(tmp) / f"{arm}_{rep}.json"
                cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", arm, "--output", str(part)]
                cmd += ["--repo-root", str(repo), "--checkpoints-dir", str(ckpt_dir), "--precision", args.precision]
                res = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if res.returncode != 0:
                    sys.exit(f"{arm} failed (pass {rep}):\n{res.stderr[-3000:]}")
                results[arm].append(read_json(part))

    first = results[ALL_ARMS[0]][0]
    measured, _ = select_rows(load_test_rows(repo))
    ids = "\n".join(r["example_id"] for r in measured)
    short = "".join(gpu_name.replace("NVIDIA", "").replace("GeForce", "").replace("Tesla", "").replace("Laptop GPU", "").lower().split())
    size = 16 if is_t4 else round(first["total_vram_gib"])
    state = "fused_kernels" if first["kernels_bound"]["gated_delta_rule"] else "pytorch_fallback"
    payload = {
        "schema_version": "phase4-latency-1.0",
        "generated_by": "scripts/colab_t4_latency_benchmark.py",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware_tag": f"{'cloud' if is_t4 else 'other'}_{short}_{size}gb_{platform.system().lower()}_{state}",
        "gpu_name": gpu_name,
        "total_vram_gib": first["total_vram_gib"],
        "os": platform.platform(),
        "software": software_versions(),
        "precision": args.precision,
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    keys = ["p50_ms", "p95_ms", "peak_vram_gib", "mean_generated_tokens", "prediction_agreement_with_cache"]
    print(json.dumps({"tag": payload["hardware_tag"], **{a: {k: round(payload["arms"][a][k], 3) for k in keys} for a in ALL_ARMS}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
