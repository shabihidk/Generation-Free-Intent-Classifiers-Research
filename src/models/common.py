"""Shared training, hardware config, seeding, LoRA, and prediction-caching utilities (Phase 3)."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy.special import log_softmax
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.text_utils import read_jsonl

PROMPT_TEMPLATE = "Classify the user intent.\nQuery: {text}\nIntent:"

QWEN35_LORA_TARGETS = [
    "down_proj",
    "gate_proj",
    "in_proj_a",
    "in_proj_b",
    "in_proj_qkv",
    "in_proj_z",
    "k_proj",
    "o_proj",
    "out_proj",
    "q_proj",
    "up_proj",
    "v_proj",
]

EVAL_SPLITS = [
    "val_id",
    "test_id",
    "test_lexical_shift",
    "test_near_ood",
    "test_far_ood",
]

EXPECTED_EVAL_COUNTS = {
    "val_id": 2400,
    "test_id": 3600,
    "test_lexical_shift": 3600,
    "test_near_ood": 900,
    "test_far_ood": 1000,
}

ALL_ARMS = [
    "arm1_modernbert",
    "arm2_qwen_head",
    "arm3_qwen_typed",
    "arm4_qwen_ar",
]


def seed_everything(seed: int, deterministic_cudnn: bool = True) -> None:
    """Lock Python, NumPy, and PyTorch RNG state deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def detect_fast_linear_attn_kernels() -> dict[str, bool]:
    """Detect whether fast Linux linear-attention kernels are available."""
    return {
        "triton": importlib.util.find_spec("triton") is not None,
        "flash_linear_attention": importlib.util.find_spec("fla") is not None,
        "causal_conv1d": importlib.util.find_spec("causal_conv1d") is not None,
    }


def load_configs(exp_config_path: Path, hw_config_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    exp_cfg = yaml.safe_load(exp_config_path.read_text(encoding="utf-8"))
    hw_cfg = yaml.safe_load(hw_config_path.read_text(encoding="utf-8"))
    return exp_cfg, hw_cfg


def resolve_runtime_settings(hw_cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve device, compute dtype, GradScaler need, TF32, and kernel state from hw_config."""
    want_device = str(hw_cfg["compute"].get("device", "cuda"))
    device = torch.device("cuda" if (want_device == "cuda" and torch.cuda.is_available()) else "cpu")

    prec_req = str(hw_cfg["compute"].get("precision", "auto")).lower()
    if device.type == "cuda":
        if prec_req == "bf16" or (prec_req == "auto" and torch.cuda.is_bf16_supported()):
            compute_dtype = torch.bfloat16
            precision_label = "bf16"
        else:
            compute_dtype = torch.float16
            precision_label = "fp16"

        allow_tf32 = bool(hw_cfg["compute"].get("tf32_matmul", False))
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        device_name = torch.cuda.get_device_name(0)
    else:
        compute_dtype = torch.float32
        precision_label = "fp32"
        device_name = "cpu"

    kernels = detect_fast_linear_attn_kernels()
    use_fast_kernels = bool(kernels["triton"] and kernels["flash_linear_attention"])

    return {
        "device": device,
        "device_name": device_name,
        "compute_dtype": compute_dtype,
        "precision_label": precision_label,
        "use_grad_scaler": (device.type == "cuda" and compute_dtype == torch.float16),
        "gradient_checkpointing": bool(hw_cfg["compute"].get("gradient_checkpointing", True)),
        "peak_vram_ceiling_gb": float(hw_cfg.get("peak_vram_ceiling_gb", 5.5)),
        "kernels": kernels,
        "use_fast_kernels": use_fast_kernels,
    }


def load_all_splits(data_dir: Path = REPO_ROOT / "data/processed") -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load train_id, all 5 eval splits, and label_map.json."""
    splits: dict[str, list[dict[str, Any]]] = {
        "train_id": read_jsonl(data_dir / "train_id.jsonl"),
    }
    for sp in EVAL_SPLITS:
        splits[sp] = read_jsonl(data_dir / f"{sp}.jsonl")
    label_map = json.loads((data_dir / "label_map.json").read_text(encoding="utf-8"))
    return splits, label_map


def load_tokenizer_offline_first(model_id: str):
    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    return tok


def load_qwen35_causal_lm(
    model_id: str,
    dtype: torch.dtype,
    use_fast_kernels: bool = False,
):
    """Load Qwen3.5-0.8B text CausalLM cleanly across local cache and Linux/Windows kernels."""
    kwargs: dict[str, Any] = {"dtype": dtype}
    if not use_fast_kernels:
        kwargs["use_kernels"] = False

    for local_only in (True, False):
        call_kwargs = dict(kwargs, local_files_only=local_only)
        try:
            return AutoModelForCausalLM.from_pretrained(model_id, **call_kwargs)
        except TypeError:
            call_kwargs.pop("use_kernels", None)
            try:
                return AutoModelForCausalLM.from_pretrained(model_id, **call_kwargs)
            except TypeError:
                call_kwargs.pop("dtype", None)
                call_kwargs["torch_dtype"] = dtype
                try:
                    return AutoModelForCausalLM.from_pretrained(model_id, **call_kwargs)
                except Exception:
                    if not local_only:
                        raise
        except Exception:
            if not local_only:
                raise
    raise RuntimeError(f"Unable to load {model_id}")


def enable_gradient_checkpointing(model: torch.nn.Module) -> None:
    """Enable non-reentrant gradient/activation checkpointing cleanly."""
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return int(trainable), int(total)


def compute_multiclass_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute Top-1 accuracy, Macro-F1, and multiclass NLL in float64."""
    logits64 = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    preds = np.argmax(logits64, axis=1)
    acc = float(np.mean(preds == y))
    macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))
    log_p = log_softmax(logits64, axis=1)
    nll = float(-np.mean(log_p[np.arange(len(y)), y]))
    return {"acc": acc, "macro_f1": macro_f1, "nll": nll}


def get_peak_vram_gib() -> tuple[float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0
    torch.cuda.synchronize()
    alloc = torch.cuda.max_memory_allocated(0) / (1024**3)
    res = torch.cuda.max_memory_reserved(0) / (1024**3)
    return round(float(alloc), 4), round(float(res), 4)


def format_prompt(text: str) -> str:
    return PROMPT_TEMPLATE.format(text=text)


def make_length_sorted_indices(lengths: list[int]) -> tuple[list[int], list[int]]:
    """Return (sorted_order, inverse_order) so eval batches have minimal padding."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    inv = [0] * len(lengths)
    for pos, orig_idx in enumerate(order):
        inv[orig_idx] = pos
    return order, inv


def make_epoch_bucketed_batches(
    lengths: list[int],
    batch_size: int,
    seed: int,
    epoch: int,
    mega_batch_mult: int = 32,
) -> list[list[int]]:
    """Stochastic length-bucketed batching (zero bias, minimal padding waste).

    Shuffles all indices with seed+epoch, partitions into mega-batches of
    `batch_size * mega_batch_mult`, sorts within each mega-batch by length to
    cut padding waste ~2.5x, splits into micro-batches, and shuffles the micro-batch
    order deterministically. Every sample is seen exactly once per epoch.
    """
    rng = random.Random(seed * 1009 + epoch * 97 + 13)
    indices = list(range(len(lengths)))
    rng.shuffle(indices)

    mega_size = batch_size * mega_batch_mult
    batches: list[list[int]] = []
    for start in range(0, len(indices), mega_size):
        chunk = indices[start : start + mega_size]
        chunk.sort(key=lambda i: lengths[i])
        for b_start in range(0, len(chunk), batch_size):
            batches.append(chunk[b_start : b_start + batch_size])
    rng.shuffle(batches)
    return batches


def build_or_load_arm3_anchor_map(
    tokenizer,
    id_intents: list[str],
    intent_to_domain: dict[str, str],
    map_path: Path = REPO_ROOT / "results/predictions/arm3_anchor_map.json",
) -> dict[str, Any]:
    """Deterministically map all 120 ID intents 1-to-1 to unique single-token Qwen3.5 anchors."""
    if map_path.exists():
        data = json.loads(map_path.read_text(encoding="utf-8"))
        if (
            data.get("num_anchors") == 120
            and len(data.get("anchor_token_ids", [])) == 120
            and len(set(data["anchor_token_ids"])) == 120
            and data.get("id_intents") == id_intents
        ):
            return data

    # Semantic candidate words tailored to CLINC150 intent names (checked for strict 1-token roundtrip)
    def _is_single_token(s: str) -> int | None:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1 and ids[0] < tokenizer.vocab_size:
            return int(ids[0])
        return None

    # Gather fallback pool of clean, well-trained ASCII single-token English words
    fallback_pool: list[tuple[int, str]] = []
    for tid in range(min(30000, len(tokenizer))):
        piece = tokenizer.decode([tid])
        if (
            len(piece) >= 4
            and piece.startswith(" ")
            and piece[1:].isalpha()
            and piece[1:].isascii()
            and piece[1:].islower()
        ):
            if _is_single_token(piece) == tid:
                fallback_pool.append((tid, piece))

    used_ids: set[int] = set()
    anchor_ids: list[int] = []
    anchor_tokens: list[str] = []
    intent_to_anchor: dict[str, dict[str, Any]] = {}
    fallback_cursor = 0

    for label_id, intent in enumerate(id_intents):
        parts = [p for p in re.split(r"[_\-]+", intent.lower()) if p]
        domain_parts = [p for p in re.split(r"[_\-]+", intent_to_domain[intent].lower()) if p and p != "and"]

        # Candidate search order: exact intent word(s), capitalized forms, domain words
        cand_strings: list[str] = []
        for p in reversed(parts):
            cand_strings.append(" " + p)
            cand_strings.append(" " + p.capitalize())
        for p in parts:
            if len(p) >= 2:
                cand_strings.append(" " + p.upper())
        for dp in domain_parts:
            cand_strings.append(" " + dp)
            cand_strings.append(" " + dp.capitalize())

        chosen_tid: int | None = None
        chosen_str: str | None = None
        for cs in cand_strings:
            tid = _is_single_token(cs)
            if tid is not None and tid not in used_ids:
                chosen_tid = tid
                chosen_str = cs
                break

        while chosen_tid is None:
            if fallback_cursor >= len(fallback_pool):
                raise RuntimeError("Exhausted single-token anchor candidates in Qwen3.5 tokenizer.")
            tid, piece = fallback_pool[fallback_cursor]
            fallback_cursor += 1
            if tid not in used_ids:
                chosen_tid = tid
                chosen_str = piece

        assert chosen_tid is not None and chosen_str is not None
        used_ids.add(chosen_tid)
        anchor_ids.append(chosen_tid)
        anchor_tokens.append(chosen_str)
        intent_to_anchor[intent] = {
            "label_id": label_id,
            "token_id": chosen_tid,
            "token_str": chosen_str,
            "domain": intent_to_domain[intent],
        }

    assert len(anchor_ids) == 120 and len(set(anchor_ids)) == 120
    payload = {
        "model_id": "Qwen/Qwen3.5-0.8B",
        "prompt_template": PROMPT_TEMPLATE,
        "num_anchors": 120,
        "id_intents": id_intents,
        "anchor_token_ids": anchor_ids,
        "anchor_tokens": anchor_tokens,
        "intent_to_anchor": intent_to_anchor,
    }
    map_path.parent.mkdir(parents=True, exist_ok=True)
    map_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def verify_saved_prediction_pair(arm: str, seed: int, pred_dir: Path = REPO_ROOT / "results/predictions") -> bool:
    """Fast integrity check used by `--resume` to safely skip already-completed runs."""
    npz_path = pred_dir / f"{arm}_seed{seed}.npz"
    meta_path = pred_dir / f"{arm}_seed{seed}_meta.json"
    if not npz_path.exists() or not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("arm") != arm or int(meta.get("seed", -1)) != seed:
            return False
        if float(meta.get("peak_vram_gib", 99.0)) > 5.5:
            return False
        with np.load(npz_path, allow_pickle=False) as data:
            if arm == "arm4_qwen_ar":
                for sp, expected_n in EXPECTED_EVAL_COUNTS.items():
                    if len(data[f"{sp}_pred_id"]) != expected_n:
                        return False
                    for key in (f"{sp}_seq_conf_raw", f"{sp}_seq_conf_cal", f"{sp}_first_tok_entropy", f"{sp}_first_tok_energy"):
                        arr = data[key]
                        if len(arr) != expected_n or not np.all(np.isfinite(arr)):
                            return False
            else:
                for sp, expected_n in EXPECTED_EVAL_COUNTS.items():
                    arr = data[f"{sp}_logits"]
                    if arr.shape != (expected_n, 120) or not np.all(np.isfinite(arr)):
                        return False
        return True
    except Exception:
        return False


def ensure_clean_env() -> None:
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
