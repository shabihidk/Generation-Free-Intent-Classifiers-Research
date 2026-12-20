#!/usr/bin/env python3
"""Arm 4 — Matched Autoregressive Baseline (`Qwen/Qwen3.5-0.8B` + BF16 LoRA, Non-Thinking Mode).

Trains Qwen3.5-0.8B with matched LoRA rank/alpha/target modules in plain-text
non-thinking mode (`max_seq_len=96`), masking all prompt tokens with `-100` so
cross-entropy loss is computed strictly on the target intent label string + EOS.
Runs deterministic greedy decoding (`do_sample=False, max_new_tokens=16`) across
all 5 splits, extracting generated text, schema validity, length-normalized
sequence confidence, first-step Shannon entropy, and first-step negative
log-sum-exp energy, then fits ID-Val scalar temperature scaling (`T*`).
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
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from sklearn.metrics import f1_score
from transformers import get_cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration.temp_scaling import (
    apply_temperature_binary_ar,
    fit_temperature_binary_ar,
)
from src.models.common import (
    EVAL_SPLITS,
    QWEN35_LORA_TARGETS,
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

ARM_NAME = "arm4_qwen_ar"


def _collate_sft(
    seq_ids: list[list[int]],
    seq_labels: list[list[int]],
    indices: list[int],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    max_len = max(len(seq_ids[i]) for i in indices)
    bs = len(indices)
    input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    for row_i, idx in enumerate(indices):
        ids = seq_ids[idx]
        labs = seq_labels[idx]
        L = len(ids)
        input_ids[row_i, :L] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row_i, :L] = 1
        labels[row_i, :L] = torch.tensor(labs, dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _compute_masked_lm_loss(
    peft_model: PeftModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact target-only CausalLM cross-entropy without materializing prompt-token vocab logits."""
    causal_lm = peft_model.base_model.model
    hidden = causal_lm.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    ).last_hidden_state
    shift_hidden = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    active_hidden = shift_hidden[valid_mask]
    active_targets = shift_labels[valid_mask]
    active_logits = F.linear(active_hidden, causal_lm.lm_head.weight).float()
    loss = F.cross_entropy(active_logits, active_targets)
    return loss, active_logits


@torch.inference_mode()
def evaluate_teacher_forced_nll(
    peft_model: PeftModel,
    seq_ids: list[list[int]],
    seq_labels: list[list[int]],
    pad_token_id: int,
    batch_size: int,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> float:
    """Fast teacher-forced target-token NLL on val_id for best-checkpoint selection."""
    peft_model.eval()
    lengths = [len(s) for s in seq_ids]
    order, _ = make_length_sorted_indices(lengths)
    total_nll = 0.0
    total_tokens = 0

    for start in range(0, len(order), batch_size):
        batch_idx = order[start : start + batch_size]
        batch = _collate_sft(seq_ids, seq_labels, batch_idx, pad_token_id)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast(device.type, dtype=compute_dtype, enabled=(device.type == "cuda")):
            loss, active_logits = _compute_masked_lm_loss(peft_model, input_ids, attention_mask, labels)
        n_tok = int(active_logits.size(0))
        total_nll += float(loss.item()) * n_tok
        total_tokens += n_tok

    return total_nll / max(1, total_tokens)


@torch.inference_mode()
def generate_and_score_split(
    peft_model: PeftModel,
    tokenizer,
    prompts: list[str],
    label2id: dict[str, int],
    max_prompt_len: int,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> dict[str, np.ndarray]:
    """Deterministic greedy generation + sequence confidence, first-step entropy & energy."""
    peft_model.eval()
    causal_lm = peft_model.base_model.model
    if hasattr(causal_lm.config, "use_cache"):
        causal_lm.config.use_cache = True

    tokenizer.padding_side = "left"
    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id)

    raw_enc = tokenizer(prompts, truncation=True, max_length=max_prompt_len, padding=False, add_special_tokens=False)["input_ids"]
    lengths = [len(s) for s in raw_enc]
    order, inv = make_length_sorted_indices(lengths)

    n = len(prompts)
    gen_texts_sorted: list[str] = [""] * n
    pred_ids_sorted = np.full(n, -1, dtype=np.int64)
    schema_valid_sorted = np.zeros(n, dtype=bool)
    seq_logprob_sum_sorted = np.zeros(n, dtype=np.float32)
    seq_len_sorted = np.zeros(n, dtype=np.int32)
    seq_conf_raw_sorted = np.zeros(n, dtype=np.float32)
    first_tok_entropy_sorted = np.zeros(n, dtype=np.float32)
    first_tok_energy_sorted = np.zeros(n, dtype=np.float32)

    for start in range(0, n, batch_size):
        batch_pos = list(range(start, min(start + batch_size, n)))
        batch_orig = [order[p] for p in batch_pos]
        max_len = max(len(raw_enc[i]) for i in batch_orig)
        bs = len(batch_orig)

        input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        for row_i, orig_idx in enumerate(batch_orig):
            seq = raw_enc[orig_idx]
            L = len(seq)
            input_ids[row_i, max_len - L :] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row_i, max_len - L :] = 1

        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)

        with torch.amp.autocast(device.type, dtype=compute_dtype, enabled=(device.type == "cuda")):
            gen_out = peft_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
                return_dict_in_generate=True,
                output_scores=True,
                use_cache=True,
            )

        # First-token distribution diagnostics (Ablation 2: Entropy & Free Energy)
        scores0 = gen_out.scores[0].float()  # (bs, vocab)
        log_p0 = F.log_softmax(scores0, dim=-1)
        p0 = log_p0.exp()
        ent0 = -(p0 * torch.where(p0 > 0, log_p0, torch.zeros_like(log_p0))).sum(dim=-1)
        energy0 = -torch.logsumexp(scores0, dim=-1)

        # Gather per-step chosen token log-probs across generated steps
        gen_seqs = gen_out.sequences[:, max_len:]  # (bs, T_gen)
        t_gen = len(gen_out.scores)
        step_logprobs = torch.empty((bs, t_gen), dtype=torch.float32, device=device)
        for t in range(t_gen):
            lp_t = F.log_softmax(gen_out.scores[t].float(), dim=-1)
            tok_t = gen_seqs[:, t].unsqueeze(1)
            step_logprobs[:, t] = lp_t.gather(1, tok_t).squeeze(1)

        gen_seqs_cpu = gen_seqs.cpu().tolist()
        step_lp_cpu = step_logprobs.cpu().numpy()
        ent0_cpu = ent0.cpu().numpy()
        energy0_cpu = energy0.cpu().numpy()

        for row_i, sorted_pos in enumerate(batch_pos):
            toks = gen_seqs_cpu[row_i]
            if eos_id in toks:
                eos_idx = toks.index(eos_id)
                eff_len = eos_idx + 1  # Include EOS stopping probability per PROTOCOL.md
                text_toks = toks[:eos_idx]
            else:
                eff_len = len(toks)
                text_toks = toks

            eff_len = max(1, eff_len)
            lp_sum = float(np.sum(step_lp_cpu[row_i, :eff_len]))
            conf_raw = float(math.exp(lp_sum / eff_len))
            gen_txt = tokenizer.decode(text_toks, skip_special_tokens=True).strip()
            pid = int(label2id.get(gen_txt, -1))

            gen_texts_sorted[sorted_pos] = gen_txt
            pred_ids_sorted[sorted_pos] = pid
            schema_valid_sorted[sorted_pos] = pid != -1
            seq_logprob_sum_sorted[sorted_pos] = lp_sum
            seq_len_sorted[sorted_pos] = eff_len
            seq_conf_raw_sorted[sorted_pos] = conf_raw
            first_tok_entropy_sorted[sorted_pos] = float(ent0_cpu[row_i])
            first_tok_energy_sorted[sorted_pos] = float(energy0_cpu[row_i])

    # Unsort back to exact original split order
    inv_arr = np.asarray(inv, dtype=np.int64)
    gen_texts_orig = np.array([gen_texts_sorted[inv[i]] for i in range(n)], dtype=str)
    return {
        "generated_text": gen_texts_orig,
        "pred_id": pred_ids_sorted[inv_arr],
        "schema_valid": schema_valid_sorted[inv_arr],
        "seq_logprob_sum": seq_logprob_sum_sorted[inv_arr],
        "seq_len": seq_len_sorted[inv_arr],
        "seq_conf_raw": seq_conf_raw_sorted[inv_arr],
        "first_tok_entropy": first_tok_entropy_sorted[inv_arr],
        "first_tok_energy": first_tok_energy_sorted[inv_arr],
    }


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

    model_cfg = exp_cfg["models"]["arm4_matched_autoregressive"]
    inv_cfg = exp_cfg["training_invariants"]
    lora_cfg_dict = inv_cfg["lora"]

    model_id = str(model_cfg["hf_model_id"])
    lr = float(model_cfg["learning_rate"])
    epochs = int(inv_cfg["epochs"])
    weight_decay = float(inv_cfg["weight_decay"])
    warmup_ratio = float(inv_cfg["warmup_ratio"])
    max_grad_norm = float(inv_cfg["max_grad_norm"])
    eff_bs = int(inv_cfg["effective_batch_size"])
    max_new_tokens = 16  # Prompt Section 2.4 specifies max_new_tokens=16

    q_hw = hw_cfg["batching"]["qwen35_0_8b"]
    if micro_batch_override is not None:
        assert eff_bs % micro_batch_override == 0, f"{micro_batch_override} must divide {eff_bs}"
        micro_bs = micro_batch_override
        grad_accum = eff_bs // micro_batch_override
    else:
        micro_bs = int(q_hw["train_micro_batch_size"])
        grad_accum = int(q_hw["gradient_accumulation_steps"])
    eval_bs = int(q_hw["eval_batch_size"])
    max_seq_len = int(hw_cfg["sequence_lengths"]["autoregressive_max_seq_len"])
    max_prompt_len = int(hw_cfg["sequence_lengths"]["classification_max_seq_len"])
    assert micro_bs * grad_accum == eff_bs

    splits, label_map = load_all_splits(data_dir)
    label2id: dict[str, int] = {k: int(v) for k, v in label_map["label2id"].items()}

    tokenizer = load_tokenizer_offline_first(model_id)
    tokenizer.padding_side = "right"
    pad_token_id = int(tokenizer.pad_token_id)
    eos_token_id = int(tokenizer.eos_token_id)

    def _encode_sft_split(rows: list[dict[str, Any]]) -> tuple[list[list[int]], list[list[int]]]:
        all_ids: list[list[int]] = []
        all_labs: list[list[int]] = []
        for r in rows:
            prompt_ids = tokenizer.encode(format_prompt(r["text"]), add_special_tokens=False)[:max_prompt_len]
            target_ids = tokenizer.encode(" " + r["intent_name"], add_special_tokens=False) + [eos_token_id]
            combined = (prompt_ids + target_ids)[:max_seq_len]
            labs = ([-100] * len(prompt_ids) + target_ids)[:max_seq_len]
            all_ids.append(combined)
            all_labs.append(labs)
        return all_ids, all_labs

    train_ids, train_sft_labels = _encode_sft_split(splits["train_id"])
    train_lengths = [len(s) for s in train_ids]
    val_sft_ids, val_sft_labels = _encode_sft_split(splits["val_id"])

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
    trainable_params, total_params = count_parameters(peft_model)

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    steps_per_epoch = math.ceil(math.ceil(len(train_ids) / micro_bs) / grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=rt["use_grad_scaler"])

    ckpt_dir = ckpt_root / f"{ARM_NAME}_seed{seed}"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    parity_batch = _collate_sft(val_sft_ids, val_sft_labels, list(range(8)), pad_token_id)
    p_ids = parity_batch["input_ids"].to(device)
    p_mask = parity_batch["attention_mask"].to(device)
    p_labs = parity_batch["labels"].to(device)

    best_val_tf_nll = float("inf")
    best_epoch = -1
    best_parity_ref_logits: np.ndarray | None = None
    epoch_history: list[dict[str, Any]] = []

    t_train_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        peft_model.train()
        optimizer.zero_grad(set_to_none=True)
        batches = make_epoch_bucketed_batches(train_lengths, micro_bs, seed=seed, epoch=epoch)
        running_loss = 0.0
        n_samples = 0

        for step_idx, batch_idx in enumerate(batches, start=1):
            batch = _collate_sft(train_ids, train_sft_labels, batch_idx, pad_token_id)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast(device.type, dtype=compute_dtype, enabled=(device.type == "cuda")):
                loss, _ = _compute_masked_lm_loss(peft_model, input_ids, attention_mask, labels)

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
                    [p for p in peft_model.parameters() if p.requires_grad],
                    max_grad_norm,
                )
                if rt["use_grad_scaler"]:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_tf_nll = evaluate_teacher_forced_nll(
            peft_model, val_sft_ids, val_sft_labels, pad_token_id, eval_bs, device, compute_dtype
        )
        ep_sec = round(time.perf_counter() - ep_t0, 2)
        ep_rec = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_samples), 6),
            "val_tf_nll": round(val_tf_nll, 6),
            "epoch_sec": ep_sec,
        }
        epoch_history.append(ep_rec)
        print(f"[{ARM_NAME} seed={seed}] epoch {epoch}/{epochs}: {json.dumps(ep_rec)}", flush=True)

        if val_tf_nll < best_val_tf_nll:
            best_val_tf_nll = val_tf_nll
            best_epoch = epoch
            peft_model.eval()
            with torch.inference_mode(), torch.amp.autocast(device.type, dtype=compute_dtype, enabled=(device.type == "cuda")):
                _, ref_act = _compute_masked_lm_loss(peft_model, p_ids, p_mask, p_labs)
                best_parity_ref_logits = ref_act.cpu().numpy()
            peft_model.save_pretrained(ckpt_dir)

    train_time_sec = round(time.perf_counter() - t_train_start, 2)

    # Strict fresh save -> reload parity check
    del peft_model, base, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    base_rel = load_qwen35_causal_lm(model_id, dtype=compute_dtype, use_fast_kernels=rt["use_fast_kernels"]).to(device)
    if hasattr(base_rel.config, "use_cache"):
        base_rel.config.use_cache = False
    reloaded = PeftModel.from_pretrained(base_rel, ckpt_dir, is_trainable=False).to(device)
    reloaded.eval()

    with torch.inference_mode(), torch.amp.autocast(device.type, dtype=compute_dtype, enabled=(device.type == "cuda")):
        _, rel_act = _compute_masked_lm_loss(reloaded, p_ids, p_mask, p_labs)
        rel_logits = rel_act.cpu().numpy()

    assert best_parity_ref_logits is not None
    reload_parity_max_diff = float(np.max(np.abs(best_parity_ref_logits - rel_logits)))
    if reload_parity_max_diff >= 1e-4:
        raise RuntimeError(f"Arm 4 reload parity failed: max_abs_diff={reload_parity_max_diff:.6e}")

    # Full 5-split deterministic greedy generation from verified reloaded model
    t_inf_start = time.perf_counter()
    split_outputs: dict[str, dict[str, np.ndarray]] = {}
    for sp in EVAL_SPLITS:
        prompts = [format_prompt(r["text"]) for r in splits[sp]]
        split_outputs[sp] = generate_and_score_split(
            peft_model=reloaded,
            tokenizer=tokenizer,
            prompts=prompts,
            label2id=label2id,
            max_prompt_len=max_prompt_len,
            max_new_tokens=max_new_tokens,
            batch_size=eval_bs,
            device=device,
            compute_dtype=compute_dtype,
        )
        split_outputs[sp]["labels"] = np.asarray([int(r["label"]) for r in splits[sp]], dtype=np.int64)
    infer_time_sec = round(time.perf_counter() - t_inf_start, 2)

    # Fit scalar temperature T* strictly on val_id generated-sequence correctness
    val_out = split_outputs["val_id"]
    val_is_correct = (val_out["pred_id"] == val_out["labels"]).astype(np.float64)
    val_acc = float(np.mean(val_is_correct))
    val_schema_valid_rate = float(np.mean(val_out["schema_valid"]))
    # Macro-F1 across the 120 ID classes (malformed -1 predictions are scored strictly as misses)
    val_macro_f1 = float(f1_score(val_out["labels"], val_out["pred_id"], labels=list(range(120)), average="macro", zero_division=0))

    cal = fit_temperature_binary_ar(val_out["seq_conf_raw"], val_is_correct)
    t_star = float(cal["temperature_star"])

    npz_payload: dict[str, np.ndarray] = {"temperature_star": np.array(t_star, dtype=np.float32)}
    schema_valid_rates: dict[str, float] = {}
    for sp in EVAL_SPLITS:
        out = split_outputs[sp]
        out["seq_conf_cal"] = apply_temperature_binary_ar(out["seq_conf_raw"], t_star)
        schema_valid_rates[sp] = round(float(np.mean(out["schema_valid"])), 6)
        for k, v in out.items():
            npz_payload[f"{sp}_{k}"] = v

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
        "thinking_mode": False,
        "fast_linear_attn_kernels": rt["kernels"],
        "lora_r": int(lora_cfg_dict["r"]),
        "lora_alpha": int(lora_cfg_dict["lora_alpha"]),
        "lora_target_modules": QWEN35_LORA_TARGETS,
        "decoding": {"do_sample": False, "num_beams": 1, "max_new_tokens": max_new_tokens},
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
        "best_val_tf_nll": round(best_val_tf_nll, 6),
        "val_id_acc": round(val_acc, 6),
        "val_id_macro_f1": round(val_macro_f1, 6),
        "val_id_schema_valid_rate": round(val_schema_valid_rate, 6),
        "schema_valid_rates_by_split": schema_valid_rates,
        "val_id_nll_raw": cal["val_id_nll_raw"],
        "val_id_nll_cal": cal["val_id_nll_cal"],
        "temperature_star": cal["temperature_star"],
        "calibration_formula": cal["calibration_formula"],
        "first_tok_energy_sign": "negative_logsumexp (-logsumexp(first_step_logits)); lower = higher ID certainty",
        "reload_parity_max_diff": float(f"{reload_parity_max_diff:.3e}"),
        "epoch_history": epoch_history,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return {
        "arm": ARM_NAME,
        "seed": seed,
        "val_id_acc": meta["val_id_acc"],
        "val_id_schema_valid_rate": meta["val_id_schema_valid_rate"],
        "val_id_nll_raw": meta["val_id_nll_raw"],
        "val_id_nll_cal": meta["val_id_nll_cal"],
        "temperature_star": meta["temperature_star"],
        "peak_vram_gib": meta["peak_vram_gib"],
        "train_time_sec": meta["train_time_sec"],
        "infer_time_sec": meta["infer_time_sec"],
        "reload_parity_max_diff": meta["reload_parity_max_diff"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Arm 4 (Qwen3.5 Autoregressive + LoRA).")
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
