#!/usr/bin/env python3
"""Arm 3 — Generation-Free Typed Option Readout / System-One Interface (`Qwen/Qwen3.5-0.8B` + BF16 LoRA).

Reads out 120 logits directly from Qwen3.5's frozen pretrained `lm_head` at 120
dedicated, unique single-token label anchor IDs (saved in
`results/predictions/arm3_anchor_map.json`) in ONE forward pass with zero
autoregressive decoding. Exact same LoRA budget as Arms 2 and 4.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import get_cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration.temp_scaling import fit_temperature_multiclass
from src.models.common import (
    EVAL_SPLITS,
    QWEN35_LORA_TARGETS,
    build_or_load_arm3_anchor_map,
    compute_multiclass_metrics,
    count_parameters,
    enable_gradient_checkpointing,
    ensure_clean_env,
    format_prompt,
    get_peak_vram_gib,
    load_all_splits,
    load_configs,
    load_qwen35_causal_lm,
    load_tokenizer_offline_first,
    make_epoch_bucketed_batches,
    make_length_sorted_indices,
    resolve_runtime_settings,
    seed_everything,
)

ARM_NAME = "arm3_qwen_typed"


class QwenTypedReadoutClassifier(nn.Module):
    """Single-pass System-One typed readout over 120 dedicated single-token LM-head anchors."""

    def __init__(self, peft_model: PeftModel, anchor_ids: list[int]) -> None:
        super().__init__()
        self.peft_model = peft_model
        self.register_buffer("anchor_ids", torch.tensor(anchor_ids, dtype=torch.long), persistent=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        causal_lm = self.peft_model.base_model.model
        outputs = causal_lm.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = outputs.last_hidden_state
        last_idx = attention_mask.long().sum(dim=1) - 1
        batch_idx = torch.arange(hidden.size(0), device=hidden.device)
        h_last = hidden[batch_idx, last_idx]
        anchor_weight = causal_lm.lm_head.weight[self.anchor_ids]
        return F.linear(h_last, anchor_weight).float()

    def forward_full_lm_head_check(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Reference full-vocab lm_head forward used strictly during parity self-verification."""
        out = self.peft_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        last_idx = attention_mask.long().sum(dim=1) - 1
        batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
        return out.logits[batch_idx, last_idx][:, self.anchor_ids].float()

    def save_checkpoint(self, ckpt_dir: Path) -> None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.peft_model.save_pretrained(ckpt_dir)

    @classmethod
    def load_checkpoint(
        cls,
        ckpt_dir: Path,
        anchor_ids: list[int],
        model_id: str,
        dtype: torch.dtype,
        device: torch.device,
        use_fast_kernels: bool,
    ) -> "QwenTypedReadoutClassifier":
        base = load_qwen35_causal_lm(model_id, dtype=dtype, use_fast_kernels=use_fast_kernels).to(device)
        if hasattr(base.config, "use_cache"):
            base.config.use_cache = False
        peft_m = PeftModel.from_pretrained(base, ckpt_dir, is_trainable=False).to(device)
        wrapper = cls(peft_model=peft_m, anchor_ids=anchor_ids).to(device)
        wrapper.eval()
        return wrapper


def _collate_tokens(
    enc_ids: list[list[int]],
    indices: list[int],
    pad_token_id: int,
    labels: list[int] | None = None,
) -> dict[str, torch.Tensor]:
    max_len = max(len(enc_ids[i]) for i in indices)
    bs = len(indices)
    input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    for row_i, idx in enumerate(indices):
        seq = enc_ids[idx]
        L = len(seq)
        input_ids[row_i, :L] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row_i, :L] = 1
    out = {"input_ids": input_ids, "attention_mask": attention_mask}
    if labels is not None:
        out["labels"] = torch.tensor([labels[i] for i in indices], dtype=torch.long)
    return out


@torch.inference_mode()
def predict_logits(
    model: QwenTypedReadoutClassifier,
    enc_ids: list[list[int]],
    pad_token_id: int,
    batch_size: int,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> np.ndarray:
    model.eval()
    lengths = [len(s) for s in enc_ids]
    order, inv = make_length_sorted_indices(lengths)
    all_logits: list[np.ndarray] = []

    for start in range(0, len(order), batch_size):
        batch_idx = order[start : start + batch_size]
        batch = _collate_tokens(enc_ids, batch_idx, pad_token_id)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=compute_dtype, enabled=(device.type == "cuda")):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).float()
        all_logits.append(logits.cpu().numpy())

    stacked = np.vstack(all_logits).astype(np.float32)
    return stacked[inv]


def train_and_cache(
    seed: int,
    exp_config_path: Path,
    hw_config_path: Path,
    data_dir: Path,
    pred_dir: Path,
    ckpt_root: Path,
    micro_batch_override: int | None = None,
) -> dict[str, Any]:
    ensure_clean_env()
    exp_cfg, hw_cfg = load_configs(exp_config_path, hw_config_path)
    seed_everything(seed, deterministic_cudnn=bool(exp_cfg["reproducibility"].get("deterministic_cudnn", True)))
    rt = resolve_runtime_settings(hw_cfg)
    device = rt["device"]
    compute_dtype = rt["compute_dtype"]

    model_cfg = exp_cfg["models"]["arm3_genfree_typed_readout"]
    inv_cfg = exp_cfg["training_invariants"]
    lora_cfg_dict = inv_cfg["lora"]

    model_id = str(model_cfg["hf_model_id"])
    lr = float(model_cfg["learning_rate"])
    epochs = int(inv_cfg["epochs"])
    weight_decay = float(inv_cfg["weight_decay"])
    warmup_ratio = float(inv_cfg["warmup_ratio"])
    max_grad_norm = float(inv_cfg["max_grad_norm"])
    eff_bs = int(inv_cfg["effective_batch_size"])

    q_hw = hw_cfg["batching"]["qwen35_0_8b"]
    if micro_batch_override is not None:
        assert eff_bs % micro_batch_override == 0, f"{micro_batch_override} must divide {eff_bs}"
        micro_bs = micro_batch_override
        grad_accum = eff_bs // micro_batch_override
    else:
        micro_bs = int(q_hw["train_micro_batch_size"])
        grad_accum = int(q_hw["gradient_accumulation_steps"])
    eval_bs = int(q_hw["eval_batch_size"])
    max_seq_len = int(hw_cfg["sequence_lengths"]["classification_max_seq_len"])
    assert micro_bs * grad_accum == eff_bs

    splits, label_map = load_all_splits(data_dir)
    tokenizer = load_tokenizer_offline_first(model_id)
    tokenizer.padding_side = "right"
    pad_token_id = int(tokenizer.pad_token_id)

    anchor_map = build_or_load_arm3_anchor_map(
        tokenizer=tokenizer,
        id_intents=label_map["id_intents"],
        intent_to_domain=label_map["intent_to_domain"],
        map_path=pred_dir / "arm3_anchor_map.json",
    )
    anchor_ids: list[int] = [int(x) for x in anchor_map["anchor_token_ids"]]

    def _encode_split(rows: list[dict[str, Any]]) -> tuple[list[list[int]], list[int]]:
        prompts = [format_prompt(r["text"]) for r in rows]
        enc = tokenizer(prompts, truncation=True, max_length=max_seq_len, padding=False, add_special_tokens=False)["input_ids"]
        labs = [int(r["label"]) for r in rows]
        return enc, labs

    train_enc, train_labels = _encode_split(splits["train_id"])
    train_lengths = [len(s) for s in train_enc]
    eval_encoded = {sp: _encode_split(splits[sp]) for sp in EVAL_SPLITS}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    base = load_qwen35_causal_lm(model_id, dtype=compute_dtype, use_fast_kernels=rt["use_fast_kernels"]).to(device)
    if hasattr(base.config, "use_cache"):
        base.config.use_cache = False
    if rt["gradient_checkpointing"]:
        enable_gradient_checkpointing(base)

    peft_config = LoraConfig(
        r=int(lora_cfg_dict["r"]),
        lora_alpha=int(lora_cfg_dict["lora_alpha"]),
        lora_dropout=float(lora_cfg_dict["lora_dropout"]),
        bias=str(lora_cfg_dict["bias"]),
        target_modules=QWEN35_LORA_TARGETS,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base, peft_config)
    model = QwenTypedReadoutClassifier(peft_model=peft_model, anchor_ids=anchor_ids).to(device)

    trainable_params, total_params = count_parameters(model)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    steps_per_epoch = math.ceil(math.ceil(len(train_enc) / micro_bs) / grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=rt["use_grad_scaler"])

    ckpt_dir = ckpt_root / f"{ARM_NAME}_seed{seed}"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    val_enc, val_labels = eval_encoded["val_id"]
    val_labels_np = np.asarray(val_labels, dtype=np.int64)
    parity_batch = _collate_tokens(val_enc, list(range(8)), pad_token_id)
    p_ids = parity_batch["input_ids"].to(device)
    p_mask = parity_batch["attention_mask"].to(device)

    best_val_nll = float("inf")
    best_epoch = -1
    best_parity_ref_logits: np.ndarray | None = None
    epoch_history: list[dict[str, Any]] = []

    t_train_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batches = make_epoch_bucketed_batches(train_lengths, micro_bs, seed=seed, epoch=epoch)
        running_loss = 0.0
        n_samples = 0

        for step_idx, batch_idx in enumerate(batches, start=1):
            batch = _collate_tokens(train_enc, batch_idx, pad_token_id, train_labels)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast(device.type, dtype=compute_dtype, enabled=(device.type == "cuda")):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = F.cross_entropy(logits, labels)

            running_loss += float(loss.detach().item()) * len(batch_idx)
            n_samples += len(batch_idx)

            is_last_micro = step_idx == len(batches)
            accum_denom = grad_accum if not is_last_micro else ((step_idx - 1) % grad_accum + 1)
            scaled_loss = loss / accum_denom

            if rt["use_grad_scaler"]:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if step_idx % grad_accum == 0 or is_last_micro:
                if rt["use_grad_scaler"]:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_grad_norm,
                )
                if rt["use_grad_scaler"]:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_logits = predict_logits(model, val_enc, pad_token_id, eval_bs, device, compute_dtype)
        val_m = compute_multiclass_metrics(val_logits, val_labels_np)
        ep_sec = round(time.perf_counter() - ep_t0, 2)
        ep_rec = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_samples), 6),
            "val_nll": round(val_m["nll"], 6),
            "val_acc": round(val_m["acc"], 6),
            "val_macro_f1": round(val_m["macro_f1"], 6),
            "epoch_sec": ep_sec,
        }
        epoch_history.append(ep_rec)
        print(f"[{ARM_NAME} seed={seed}] epoch {epoch}/{epochs}: {json.dumps(ep_rec)}", flush=True)

        if val_m["nll"] < best_val_nll:
            best_val_nll = val_m["nll"]
            best_epoch = epoch
            model.eval()
            with torch.inference_mode(), torch.amp.autocast(device.type, dtype=compute_dtype, enabled=(device.type == "cuda")):
                best_parity_ref_logits = model(input_ids=p_ids, attention_mask=p_mask).float().cpu().numpy()
            model.save_checkpoint(ckpt_dir)

    train_time_sec = round(time.perf_counter() - t_train_start, 2)

    # Strict fresh save -> reload parity check + full-vocab lm_head equivalence check
    del model, peft_model, base, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    reloaded = QwenTypedReadoutClassifier.load_checkpoint(
        ckpt_dir=ckpt_dir,
        anchor_ids=anchor_ids,
        model_id=model_id,
        dtype=compute_dtype,
        device=device,
        use_fast_kernels=rt["use_fast_kernels"],
    )
    with torch.inference_mode(), torch.amp.autocast(device.type, dtype=compute_dtype, enabled=(device.type == "cuda")):
        rel_logits = reloaded(input_ids=p_ids, attention_mask=p_mask).float().cpu().numpy()
        full_lm_logits = reloaded.forward_full_lm_head_check(input_ids=p_ids, attention_mask=p_mask).float().cpu().numpy()

    assert best_parity_ref_logits is not None
    reload_parity_max_diff = float(np.max(np.abs(best_parity_ref_logits - rel_logits)))
    lm_head_equiv_diff = float(np.max(np.abs(rel_logits - full_lm_logits)))
    if reload_parity_max_diff >= 1e-4:
        raise RuntimeError(f"Arm 3 reload parity failed: max_abs_diff={reload_parity_max_diff:.6e}")
    if lm_head_equiv_diff >= 1e-4:
        raise RuntimeError(f"Arm 3 anchor-slice vs full lm_head mismatch: {lm_head_equiv_diff:.6e}")

    # Full 5-split inference from verified reloaded model
    t_inf_start = time.perf_counter()
    npz_payload: dict[str, np.ndarray] = {}
    for sp in EVAL_SPLITS:
        sp_enc, sp_labels = eval_encoded[sp]
        sp_logits = predict_logits(reloaded, sp_enc, pad_token_id, eval_bs, device, compute_dtype)
        npz_payload[f"{sp}_logits"] = sp_logits.astype(np.float32)
        npz_payload[f"{sp}_labels"] = np.asarray(sp_labels, dtype=np.int64)
    infer_time_sec = round(time.perf_counter() - t_inf_start, 2)

    val_metrics_final = compute_multiclass_metrics(npz_payload["val_id_logits"], npz_payload["val_id_labels"])
    cal = fit_temperature_multiclass(npz_payload["val_id_logits"], npz_payload["val_id_labels"])
    npz_payload["temperature_star"] = np.array(cal["temperature_star"], dtype=np.float32)

    peak_vram_gib, peak_reserved_gib = get_peak_vram_gib()

    pred_dir.mkdir(parents=True, exist_ok=True)
    npz_path = pred_dir / f"{ARM_NAME}_seed{seed}.npz"
    meta_path = pred_dir / f"{ARM_NAME}_seed{seed}_meta.json"
    np.savez_compressed(npz_path, **npz_payload)

    meta = {
        "arm": ARM_NAME,
        "model_id": model_id,
        "seed": seed,
        "hw_config": str(hw_config_path.relative_to(REPO_ROOT)).replace("\\", "/")
        if hw_config_path.is_relative_to(REPO_ROOT)
        else str(hw_config_path),
        "device_name": rt["device_name"],
        "precision": f"{rt['precision_label']}_lora",
        "fallback_to_4bit": False,
        "fast_linear_attn_kernels": rt["kernels"],
        "lora_r": int(lora_cfg_dict["r"]),
        "lora_alpha": int(lora_cfg_dict["lora_alpha"]),
        "lora_target_modules": QWEN35_LORA_TARGETS,
        "anchor_map_path": "results/predictions/arm3_anchor_map.json",
        "lm_head_equiv_max_diff": float(f"{lm_head_equiv_diff:.3e}"),
        "micro_batch_size": micro_bs,
        "grad_accum_steps": grad_accum,
        "effective_batch_size": micro_bs * grad_accum,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "train_time_sec": train_time_sec,
        "infer_time_sec": infer_time_sec,
        "peak_vram_gib": peak_vram_gib,
        "peak_reserved_gib": peak_reserved_gib,
        "best_epoch": best_epoch,
        "val_id_acc": round(val_metrics_final["acc"], 6),
        "val_id_macro_f1": round(val_metrics_final["macro_f1"], 6),
        "val_id_nll_raw": cal["val_id_nll_raw"],
        "val_id_nll_cal": cal["val_id_nll_cal"],
        "temperature_star": cal["temperature_star"],
        "reload_parity_max_diff": float(f"{reload_parity_max_diff:.3e}"),
        "epoch_history": epoch_history,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return {
        "arm": ARM_NAME,
        "seed": seed,
        "val_id_acc": meta["val_id_acc"],
        "val_id_nll_raw": meta["val_id_nll_raw"],
        "val_id_nll_cal": meta["val_id_nll_cal"],
        "temperature_star": meta["temperature_star"],
        "peak_vram_gib": meta["peak_vram_gib"],
        "train_time_sec": meta["train_time_sec"],
        "reload_parity_max_diff": meta["reload_parity_max_diff"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Arm 3 (Qwen3.5 Typed Readout + LoRA).")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--exp-config", type=Path, default=REPO_ROOT / "configs/experiment.yaml")
    parser.add_argument("--hw-config", type=Path, default=REPO_ROOT / "configs/hw_local_6gb.yaml")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data/processed")
    parser.add_argument("--pred-dir", type=Path, default=REPO_ROOT / "results/predictions")
    parser.add_argument("--ckpt-root", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--micro-batch-override", type=int, default=None)
    args = parser.parse_args()

    summary = train_and_cache(
        seed=args.seed,
        exp_config_path=args.exp_config.resolve(),
        hw_config_path=args.hw_config.resolve(),
        data_dir=args.data_dir.resolve(),
        pred_dir=args.pred_dir.resolve(),
        ckpt_root=args.ckpt_root.resolve(),
        micro_batch_override=args.micro_batch_override,
    )
    print("SUMMARY_JSON:" + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
