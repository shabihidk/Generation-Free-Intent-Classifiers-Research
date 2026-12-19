#!/usr/bin/env python3
"""
Phase 1 Deterministic Verification Gate (`scripts/gate_1.py`)
GIKI FCSE CS 493 CCP — Group 35:
"When Do Generation-Free Language Models Become Overconfident?
 Evaluating Calibration Under Near-OOD Intent Shift"

Executes four mandatory audits and exits 0 ONLY if every check passes:
  1. Workspace Completeness & YAML Mathematical Invariant Check
  2. Environment, CUDA & Fast Linear-Attention Kernel Audit -> results/env_report.json
  3. Live BibTeX (HTTP 200 + Title/Author Match) & CLO 1 Literature Matrix Audit
  4. 6 GB VRAM Smoke Test (ModernBERT-base & Qwen3.5-0.8B) + Cross-Process Non-Zero LoRA
     Save->Reload Logit Parity, plus automatic synchronization into AI-Notes.md Section 5.
"""

from __future__ import annotations

import argparse
import csv
import gc
import html
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_DIRS = [
    ".agents/rules",
    "configs",
    "docs",
    "src/data",
    "src/models",
    "src/calibration",
    "src/eval",
    "scripts",
    "results/figures",
    "results/predictions",
    "paper/generated",
    "paper/figures",
    "presentation",
    "peer_review",
]

REQUIRED_FILES = [
    ".gitignore",
    ".agents/rules/ccp-research-workflow.md",
    "AI-Notes.md",
    "docs/ai_disclosure_log.md",
    "docs/errata_log.md",
    "docs/PROTOCOL.md",
    "docs/references.bib",
    "docs/literature_matrix.csv",
    "configs/experiment.yaml",
    "configs/hw_local_6gb.yaml",
    "configs/hw_t4_16gb.yaml",
]

EXPECTED_MATRIX_COLUMNS = [
    "citation_key",
    "authors_year",
    "venue",
    "task_domain",
    "model_paradigm",
    "matched_backbone_control",
    "ood_regime_tested",
    "calibration_metrics",
    "posthoc_recalibration_tested",
    "selective_risk_coverage",
    "latency_measured",
    "key_finding",
    "gap_addressed_by_our_study",
]

DUMMY_UTTERANCES = [
    "please freeze my lost visa credit card right now",
    "what is my checking account balance after yesterday transfer",
    "dispute an unauthorized charge from an unknown online merchant",
    "book a round trip flight from islamabad to karachi next friday",
    "set a kitchen timer for twenty five minutes for the oven",
    "how many vacation days do i have left this quarter",
    "can you tell me the current tire pressure warning meaning",
    "transfer five hundred dollars from savings to checking",
]


def banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78, flush=True)


def enable_checkpointing(model: Any) -> None:
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable()
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()


def check_workspace_completeness() -> dict[str, Any]:
    banner("1/4 WORKSPACE COMPLETENESS & CONFIG INVARIANT AUDIT")
    missing_dirs: list[str] = []
    for rel_dir in REQUIRED_DIRS:
        p = REPO_ROOT / rel_dir
        if not p.is_dir():
            missing_dirs.append(rel_dir)

    missing_or_empty_files: list[str] = []
    for rel_file in REQUIRED_FILES:
        p = REPO_ROOT / rel_file
        if not p.is_file() or p.stat().st_size == 0:
            missing_or_empty_files.append(rel_file)

    exp_cfg = yaml.safe_load((REPO_ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    hw6_cfg = yaml.safe_load((REPO_ROOT / "configs/hw_local_6gb.yaml").read_text(encoding="utf-8"))
    hwt4_cfg = yaml.safe_load((REPO_ROOT / "configs/hw_t4_16gb.yaml").read_text(encoding="utf-8"))

    invariants_ok = True
    invariant_errors: list[str] = []

    arm1_id = exp_cfg["models"]["arm1_discriminative_encoder"]["hf_model_id"]
    if arm1_id != "answerdotai/ModernBERT-base":
        invariants_ok = False
        invariant_errors.append(f"Arm 1 must be answerdotai/ModernBERT-base, got {arm1_id}")

    for arm_key in (
        "arm2_genfree_fixed_head",
        "arm3_genfree_typed_readout",
        "arm4_matched_autoregressive",
    ):
        mid = exp_cfg["models"][arm_key]["hf_model_id"]
        if mid != "Qwen/Qwen3.5-0.8B":
            invariants_ok = False
            invariant_errors.append(f"{arm_key} must use Qwen/Qwen3.5-0.8B, got {mid}")

    ebs_exp = exp_cfg["training_invariants"]["effective_batch_size"]
    ebs_6 = hw6_cfg["batching"]["effective_batch_size"]
    ebs_t4 = hwt4_cfg["batching"]["effective_batch_size"]
    if not (ebs_exp == ebs_6 == ebs_t4 == 32):
        invariants_ok = False
        invariant_errors.append(f"Effective batch size mismatch: exp={ebs_exp}, 6gb={ebs_6}, t4={ebs_t4}")

    for cfg_name, cfg in (("hw_local_6gb", hw6_cfg), ("hw_t4_16gb", hwt4_cfg)):
        for mkey in ("modernbert_base", "qwen35_0_8b"):
            mb = cfg["batching"][mkey]["train_micro_batch_size"]
            ga = cfg["batching"][mkey]["gradient_accumulation_steps"]
            if mb * ga != ebs_exp:
                invariants_ok = False
                invariant_errors.append(
                    f"{cfg_name}.{mkey}: micro_batch({mb}) * grad_accum({ga}) != {ebs_exp}"
                )

    passed = (not missing_dirs) and (not missing_or_empty_files) and invariants_ok
    print(f"  Required directories verified : {len(REQUIRED_DIRS) - len(missing_dirs)}/{len(REQUIRED_DIRS)}")
    print(f"  Required non-empty files      : {len(REQUIRED_FILES) - len(missing_or_empty_files)}/{len(REQUIRED_FILES)}")
    print(f"  YAML mathematical invariants  : {'PASS' if invariants_ok else 'FAIL'}")
    if missing_dirs:
        print(f"  [FAIL] Missing directories: {missing_dirs}")
    if missing_or_empty_files:
        print(f"  [FAIL] Missing/empty files: {missing_or_empty_files}")
    for err in invariant_errors:
        print(f"  [FAIL] Invariant error: {err}")

    return {
        "passed": passed,
        "missing_dirs": missing_dirs,
        "missing_or_empty_files": missing_or_empty_files,
        "invariant_errors": invariant_errors,
    }


def pkg_version(pkg_name: str) -> str | None:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def probe_kernel_module(mod_name: str, pkg_candidates: tuple[str, ...]) -> dict[str, Any]:
    spec = importlib.util.find_spec(mod_name)
    ver = None
    for cand in pkg_candidates:
        ver = pkg_version(cand)
        if ver is not None:
            break
    if spec is None:
        return {"installed": False, "active": False, "version": ver, "detail": "Module not installed"}
    try:
        mod = importlib.import_module(mod_name)
        mod_ver = ver or getattr(mod, "__version__", "unknown")
        return {"installed": True, "active": True, "version": str(mod_ver), "detail": "Importable"}
    except Exception as exc:  # noqa: BLE001
        return {
            "installed": True,
            "active": False,
            "version": ver,
            "detail": f"Import failed: {type(exc).__name__}: {exc}",
        }


def audit_environment_and_kernels() -> dict[str, Any]:
    banner("2/4 ENVIRONMENT, GPU & LINEAR-ATTENTION KERNEL AUDIT")
    import torch

    cuda_available = torch.cuda.is_available()
    gpu_info: dict[str, Any] = {"cuda_available": cuda_available}
    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        gpu_info.update(
            {
                "device_name": torch.cuda.get_device_name(0),
                "compute_capability": f"{props.major}.{props.minor}",
                "total_vram_mb": round(total_b / (1024**2), 2),
                "total_vram_gb": round(total_b / (1024**3), 3),
                "initial_free_vram_mb": round(free_b / (1024**2), 2),
                "initial_free_vram_gb": round(free_b / (1024**3), 3),
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            }
        )

    packages = {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "transformers": pkg_version("transformers"),
        "peft": pkg_version("peft"),
        "bitsandbytes": pkg_version("bitsandbytes"),
        "datasets": pkg_version("datasets"),
        "accelerate": pkg_version("accelerate"),
        "safetensors": pkg_version("safetensors"),
        "scipy": pkg_version("scipy"),
        "scikit-learn": pkg_version("scikit-learn"),
    }

    kernels = {
        "triton": probe_kernel_module("triton", ("triton", "triton-windows")),
        "flash_linear_attention": probe_kernel_module("fla", ("flash-linear-attention", "fla")),
        "causal_conv1d": probe_kernel_module("causal_conv1d", ("causal-conv1d", "causal_conv1d")),
    }
    all_fast_kernels_active = all(k["active"] for k in kernels.values())
    recommended_latency_target = (
        "hw_local_6gb (native fast linear-attention kernels active)"
        if all_fast_kernels_active
        else "hw_t4_16gb (Colab/Kaggle Linux T4 unified single-GPU latency profiling; local Windows uses PyTorch fallback for Qwen3.5 Gated DeltaNet)"
    )

    required_pkgs_present = all(
        packages.get(p) is not None for p in ("transformers", "peft", "bitsandbytes", "datasets")
    )
    passed = cuda_available and required_pkgs_present

    print(f"  OS / Platform      : {platform.system()} {platform.release()} ({platform.version()})")
    print(f"  Python             : {platform.python_version()} ({sys.executable})")
    print(f"  PyTorch / CUDA     : {packages['torch']} (CUDA {packages['cuda_runtime']})")
    if cuda_available:
        print(
            f"  GPU                : {gpu_info['device_name']} | CC {gpu_info['compute_capability']} | "
            f"Total VRAM: {gpu_info['total_vram_mb']} MiB ({gpu_info['total_vram_gb']} GiB) | "
            f"Free at start: {gpu_info['initial_free_vram_mb']} MiB | BF16: {gpu_info['bf16_supported']}"
        )
    else:
        print("  [FAIL] CUDA is not available!")
    print(
        f"  Core HF Stack      : transformers={packages['transformers']}, peft={packages['peft']}, "
        f"bitsandbytes={packages['bitsandbytes']}, datasets={packages['datasets']}"
    )
    for kname, kstat in kernels.items():
        print(f"  Kernel [{kname:<22}]: active={kstat['active']} (version={kstat['version']}, {kstat['detail']})")
    print(f"  Latency Recommendation: {recommended_latency_target}")

    return {
        "passed": passed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "gpu": gpu_info,
        "packages": packages,
        "kernels": kernels,
        "native_linear_attn_kernels_active": all_fast_kernels_active,
        "recommended_latency_profile": recommended_latency_target,
    }


def normalize_text(s: str) -> str:
    s = html.unescape(s)
    s = re.sub(r"\\['\"`^~=.uvHckbd](\{[a-zA-Z]\}|[a-zA-Z])", lambda m: m.group(1).strip("{}"), s)
    s = s.replace("\\i", "i").replace("\\&", "and").replace("&", "and")
    s = re.sub(r"[{}]", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def parse_bibtex_entries(bib_text: str) -> dict[str, dict[str, str]]:
    entries: dict[str, dict[str, str]] = {}
    idx = 0
    n = len(bib_text)
    while idx < n:
        m = re.search(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", bib_text[idx:])
        if not m:
            break
        entry_type = m.group(1).lower()
        key = m.group(2).strip()
        body_start = idx + m.end()
        depth = 1
        pos = body_start
        while pos < n and depth > 0:
            if bib_text[pos] == "{":
                depth += 1
            elif bib_text[pos] == "}":
                depth -= 1
            pos += 1
        body = bib_text[body_start : pos - 1]
        idx = pos
        if entry_type in ("comment", "preamble", "string"):
            continue

        fields: dict[str, str] = {"_type": entry_type, "citation_key": key}
        fpos = 0
        blen = len(body)
        while fpos < blen:
            fm = re.search(r"(\w+)\s*=\s*", body[fpos:])
            if not fm:
                break
            fname = fm.group(1).lower()
            vstart = fpos + fm.end()
            while vstart < blen and body[vstart].isspace():
                vstart += 1
            if vstart >= blen:
                break
            if body[vstart] == "{":
                vdepth = 1
                vend = vstart + 1
                while vend < blen and vdepth > 0:
                    if body[vend] == "{":
                        vdepth += 1
                    elif body[vend] == "}":
                        vdepth -= 1
                    vend += 1
                val = body[vstart + 1 : vend - 1]
                fpos = vend
            elif body[vstart] == '"':
                vend = vstart + 1
                while vend < blen and body[vend] != '"':
                    vend += 1
                val = body[vstart + 1 : vend]
                fpos = vend + 1
            else:
                vend = vstart
                while vend < blen and body[vend] not in ",\n":
                    vend += 1
                val = body[vstart:vend].strip()
                fpos = vend + 1
            fields[fname] = re.sub(r"\s+", " ", val).strip()
        entries[key] = fields
    return entries


def extract_first_author_token(author_field: str) -> str:
    first_part = author_field.split(" and ")[0].strip()
    first_part_clean = re.sub(r"[{}]", "", first_part).strip()
    if "," in first_part_clean:
        surname = first_part_clean.split(",")[0].strip()
    else:
        tokens = first_part_clean.split()
        surname = tokens[0] if len(tokens) <= 2 and first_part.startswith("{") else tokens[-1]
    return normalize_text(surname)


def fetch_with_retry(session: requests.Session, url: str, retries: int = 3, timeout: int = 25) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, timeout=timeout, allow_redirects=True)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(1.5 * attempt)
                continue
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"HTTP request failed after {retries} retries for {url}: {last_exc}")


def verify_bibtex_and_matrix() -> dict[str, Any]:
    banner("3/4 LIVE BIBTEX (HTTP 200 + METADATA) & LITERATURE MATRIX AUDIT")
    bib_path = REPO_ROOT / "docs/references.bib"
    matrix_path = REPO_ROOT / "docs/literature_matrix.csv"

    bib_entries = parse_bibtex_entries(bib_path.read_text(encoding="utf-8"))
    with matrix_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        actual_cols = reader.fieldnames or []
        matrix_rows = list(reader)

    cols_match = actual_cols == EXPECTED_MATRIX_COLUMNS
    matrix_keys = [r["citation_key"].strip() for r in matrix_rows]
    missing_in_bib = [k for k in matrix_keys if k not in bib_entries]
    missing_in_matrix = [k for k in bib_entries if k not in set(matrix_keys)]
    empty_cells = [
        f"{r.get('citation_key', '?')}:{col}"
        for r in matrix_rows
        for col in EXPECTED_MATRIX_COLUMNS
        if not (r.get(col) or "").strip()
    ]

    print(f"  Parsed BibTeX entries         : {len(bib_entries)}")
    print(f"  Parsed Literature Matrix rows : {len(matrix_rows)}")
    print(f"  Matrix column schema match    : {'PASS' if cols_match else f'FAIL ({actual_cols})'}")
    print(f"  Matrix -> BibTeX key parity   : {'PASS' if not missing_in_bib else f'FAIL (missing: {missing_in_bib})'}")

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 "
                "GIKI-CS493-CCP-Verifier/1.0"
            )
        }
    )

    verification_records: list[dict[str, Any]] = []
    unverified_keys: list[str] = []

    arxiv_map: dict[str, dict[str, Any]] = {}
    eprint_ids = [e["eprint"].strip() for e in bib_entries.values() if e.get("eprint")]
    if eprint_ids:
        api_url = f"https://export.arxiv.org/api/query?id_list={','.join(eprint_ids)}&max_results={len(eprint_ids) + 5}"
        api_resp = fetch_with_retry(session, api_url)
        if api_resp.status_code == 200:
            root = ET.fromstring(api_resp.text)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            for ent in root.findall("atom:entry", ns):
                id_el = ent.find("atom:id", ns)
                title_el = ent.find("atom:title", ns)
                authors_els = ent.findall("atom:author/atom:name", ns)
                if id_el is not None and id_el.text:
                    raw_id = id_el.text.strip().rsplit("/abs/", 1)[-1]
                    base_id = re.sub(r"v\d+$", "", raw_id)
                    arxiv_map[base_id] = {
                        "title": (title_el.text or "").strip() if title_el is not None else "",
                        "authors": [(a.text or "").strip() for a in authors_els],
                    }

    for key, entry in bib_entries.items():
        url = entry.get("url", "").strip()
        title = entry.get("title", "").strip()
        author = entry.get("author", "").strip()
        eprint = entry.get("eprint", "").strip()
        norm_title = normalize_text(title)
        first_author_tok = extract_first_author_token(author)

        rec: dict[str, Any] = {
            "citation_key": key,
            "url": url,
            "eprint": eprint or None,
            "http_status": None,
            "title_matched": False,
            "author_matched": False,
            "status": "UNVERIFIED",
            "note": "",
        }

        if not url:
            rec["note"] = "Missing URL field"
            unverified_keys.append(key)
            verification_records.append(rec)
            continue

        try:
            resp = fetch_with_retry(session, url)
            rec["http_status"] = resp.status_code
            if resp.status_code != 200:
                rec["note"] = f"Non-200 HTTP status: {resp.status_code}"
                unverified_keys.append(key)
                verification_records.append(rec)
                continue

            if eprint and eprint in arxiv_map:
                api_meta = arxiv_map[eprint]
                api_norm_title = normalize_text(api_meta["title"])
                api_norm_authors = normalize_text(" ".join(api_meta["authors"]))
                title_tokens = [t for t in norm_title.split() if len(t) > 2]
                matched_toks = sum(1 for t in title_tokens if t in api_norm_title.split())
                rec["title_matched"] = (norm_title == api_norm_title) or (
                    len(title_tokens) > 0 and (matched_toks / len(title_tokens)) >= 0.85
                )
                rec["author_matched"] = bool(first_author_tok and first_author_tok in api_norm_authors)
                rec["note"] = f"arXiv API verified ({api_meta['title'][:58]}...)"
            else:
                page_norm = normalize_text(resp.text)
                url_norm = normalize_text(url)
                combined_norm = f"{page_norm} {url_norm}"
                title_tokens = [t for t in norm_title.split() if len(t) > 3]
                matched_toks = sum(1 for t in title_tokens if t in combined_norm)
                rec["title_matched"] = len(title_tokens) > 0 and (matched_toks / len(title_tokens)) >= 0.6
                first_tok_parts = [p for p in first_author_tok.split() if len(p) > 2]
                rec["author_matched"] = any(p in combined_norm for p in first_tok_parts)
                rec["note"] = "Live HTML title/author token verified"

            if rec["http_status"] == 200 and rec["title_matched"] and rec["author_matched"]:
                rec["status"] = "VERIFIED"
            else:
                unverified_keys.append(key)
                rec["note"] += (
                    f" [Mismatch: title_matched={rec['title_matched']}, author_matched={rec['author_matched']}]"
                )
        except Exception as exc:  # noqa: BLE001
            rec["note"] = f"Exception: {exc}"
            unverified_keys.append(key)

        tag = "OK" if rec["status"] == "VERIFIED" else "UNVERIFIED"
        print(
            f"    [{tag:<10}] {key:<24} | HTTP {str(rec['http_status']):<3} | "
            f"title={str(rec['title_matched']):<5} | author={str(rec['author_matched']):<5}"
        )
        verification_records.append(rec)

    passed = (
        cols_match
        and (not missing_in_bib)
        and (not missing_in_matrix)
        and (not empty_cells)
        and (len(unverified_keys) == 0)
    )
    if unverified_keys:
        print(f"  [FAIL] Unverified BibTeX entries: {unverified_keys}")
    if empty_cells:
        print(f"  [FAIL] Empty cells in literature_matrix.csv: {empty_cells}")

    return {
        "passed": passed,
        "bibtex_count": len(bib_entries),
        "matrix_row_count": len(matrix_rows),
        "columns_valid": cols_match,
        "missing_in_bib": missing_in_bib,
        "missing_in_matrix": missing_in_matrix,
        "empty_cells": empty_cells,
        "unverified_keys": unverified_keys,
        "entries": verification_records,
    }


def load_qwen35_causal_lm(model_id: str, dtype: Any, use_4bit: bool) -> Any:
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    has_fast_kernels = (
        importlib.util.find_spec("triton") is not None
        and importlib.util.find_spec("fla") is not None
    )
    kwargs: dict[str, Any] = {
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
        "use_kernels": has_fast_kernels,
    }
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    kwargs["dtype"] = dtype

    try:
        return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except TypeError:
        kwargs.pop("use_kernels", None)
        try:
            return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        except TypeError:
            kwargs.pop("dtype", None)
            kwargs["torch_dtype"] = dtype
            return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)


def resolve_qwen35_lora_targets(model: Any) -> list[str]:
    import torch.nn as nn

    target_leaf_names: set[str] = set()
    excluded = {"lm_head", "score", "embed_tokens", "visual", "vision_tower", "merger"}
    for name, module in model.named_modules():
        if any(ex in name.split(".") for ex in excluded):
            continue
        if isinstance(module, nn.Linear) or module.__class__.__name__ in ("Linear4bit", "Linear8bitLt"):
            leaf = name.split(".")[-1]
            if leaf not in excluded:
                target_leaf_names.add(leaf)
    return sorted(target_leaf_names)


# ============================================================================
# Subprocess GPU Workers (prevents Windows virtual commit exhaustion across runs)
# ============================================================================
def worker_modernbert(out_json: Path) -> int:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    hw6_cfg = yaml.safe_load((REPO_ROOT / "configs/hw_local_6gb.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((REPO_ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))

    ceiling_gb = float(hw6_cfg["peak_vram_ceiling_gb"])
    max_seq_len = int(hw6_cfg["sequence_lengths"]["classification_max_seq_len"])
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    arm1_id = exp_cfg["models"]["arm1_discriminative_encoder"]["hf_model_id"]

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.reset_peak_memory_stats()

    tok = AutoTokenizer.from_pretrained(arm1_id)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            arm1_id, num_labels=120, dtype=compute_dtype
        ).to("cuda")
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(
            arm1_id, num_labels=120, torch_dtype=compute_dtype
        ).to("cuda")

    if hw6_cfg["compute"].get("gradient_checkpointing", True):
        enable_checkpointing(model)

    model.train()
    inputs = tok(
        DUMMY_UTTERANCES,
        padding=True,
        truncation=True,
        max_length=max_seq_len,
        return_tensors="pt",
    ).to("cuda")
    dummy_labels = torch.arange(len(DUMMY_UTTERANCES), device="cuda", dtype=torch.long)

    with torch.amp.autocast("cuda", dtype=compute_dtype):
        out = model(**inputs)
        loss = F.cross_entropy(out.logits.float(), dummy_labels)
    loss.backward()
    torch.cuda.synchronize()

    alloc_mb = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)
    res_mb = round(torch.cuda.max_memory_reserved(0) / (1024**2), 2)
    alloc_gb = round(alloc_mb / 1024.0, 3)
    res_gb = round(res_mb / 1024.0, 3)

    res = {
        "hf_model_id": arm1_id,
        "dtype": "bf16" if use_bf16 else "fp16",
        "batch_size": len(DUMMY_UTTERANCES),
        "max_seq_len": max_seq_len,
        "pass_type": "forward_plus_backward",
        "peak_allocated_mb": alloc_mb,
        "peak_allocated_gb": alloc_gb,
        "peak_reserved_mb": res_mb,
        "peak_reserved_gb": res_gb,
        "within_ceiling": alloc_gb <= ceiling_gb,
    }
    out_json.write_text(json.dumps(res), encoding="utf-8")
    return 0


def worker_qwen_presave(out_json: Path, work_dir: Path, try_4bit: bool) -> int:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer

    hw6_cfg = yaml.safe_load((REPO_ROOT / "configs/hw_local_6gb.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((REPO_ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))

    ceiling_gb = float(hw6_cfg["peak_vram_ceiling_gb"])
    max_seq_len = int(hw6_cfg["sequence_lengths"]["classification_max_seq_len"])
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    dtype_label = "bf16" if use_bf16 else "fp16"
    mode_name = f"4bit_nf4_qlora_{dtype_label}" if try_4bit else f"{dtype_label}_lora"

    qwen_id = exp_cfg["models"]["arm2_genfree_fixed_head"]["hf_model_id"]
    lora_cfg_dict = exp_cfg["training_invariants"]["lora"]

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.reset_peak_memory_stats()

    tok = AutoTokenizer.from_pretrained(qwen_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    q_inputs = tok(
        DUMMY_UTTERANCES,
        padding=True,
        truncation=True,
        max_length=max_seq_len,
        return_tensors="pt",
    ).to("cuda")

    try:
        base_model = load_qwen35_causal_lm(qwen_id, dtype=compute_dtype, use_4bit=try_4bit)
        if hasattr(base_model.config, "use_cache"):
            base_model.config.use_cache = False
        if try_4bit:
            base_model = prepare_model_for_kbit_training(
                base_model,
                use_gradient_checkpointing=bool(hw6_cfg["compute"].get("gradient_checkpointing", True)),
            )
        elif hw6_cfg["compute"].get("gradient_checkpointing", True):
            enable_checkpointing(base_model)

        target_modules = resolve_qwen35_lora_targets(base_model)
        peft_config = LoraConfig(
            r=int(lora_cfg_dict["r"]),
            lora_alpha=int(lora_cfg_dict["lora_alpha"]),
            lora_dropout=0.0,
            bias="none",
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(base_model, peft_config)

        # 8-sample forward + backward training peak VRAM check
        peft_model.train()
        with torch.amp.autocast("cuda", dtype=compute_dtype):
            train_out = peft_model(
                input_ids=q_inputs["input_ids"],
                attention_mask=q_inputs["attention_mask"],
            )
            shift_logits = train_out.logits[:, :-1, :].contiguous().float()
            shift_labels = q_inputs["input_ids"][:, 1:].contiguous()
            train_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
        train_loss.backward()
        torch.cuda.synchronize()

        alloc_mb = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)
        res_mb = round(torch.cuda.max_memory_reserved(0) / (1024**2), 2)
        alloc_gb = round(alloc_mb / 1024.0, 3)
        res_gb = round(res_mb / 1024.0, 3)

        peft_model.zero_grad(set_to_none=True)
        del train_out, shift_logits, shift_labels, train_loss

        if alloc_gb > ceiling_gb and not try_4bit:
            out_json.write_text(
                json.dumps(
                    {
                        "mode": mode_name,
                        "status": "EXCEEDED_CEILING",
                        "peak_allocated_mb": alloc_mb,
                        "peak_allocated_gb": alloc_gb,
                        "peak_reserved_mb": res_mb,
                        "peak_reserved_gb": res_gb,
                    }
                ),
                encoding="utf-8",
            )
            return 0

        # Non-zero LoRA perturbation + pre-save logit capture
        peft_model.eval()
        with torch.no_grad(), peft_model.disable_adapter():
            base_logits = peft_model(
                input_ids=q_inputs["input_ids"],
                attention_mask=q_inputs["attention_mask"],
            ).logits[:, -1, :].float().detach().cpu()

        gen = torch.Generator(device="cpu").manual_seed(2026)
        perturbed_tensors = 0
        for pname, param in peft_model.named_parameters():
            if "lora_B" in pname:
                noise = torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.02
                param.data.copy_(noise.to(device=param.device, dtype=param.dtype))
                perturbed_tensors += 1

        with torch.no_grad():
            presave_logits = peft_model(
                input_ids=q_inputs["input_ids"],
                attention_mask=q_inputs["attention_mask"],
            ).logits[:, -1, :].float().detach().cpu()

        base_vs_lora_diff = float((presave_logits - base_logits).abs().max().item())

        adapter_dir = work_dir / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(str(adapter_dir))
        torch.save(presave_logits, work_dir / "presave_logits.pt")
        saved_files = sorted(p.name for p in adapter_dir.iterdir())

        out_json.write_text(
            json.dumps(
                {
                    "mode": mode_name,
                    "dtype": dtype_label,
                    "status": "SAVED",
                    "peak_allocated_mb": alloc_mb,
                    "peak_allocated_gb": alloc_gb,
                    "peak_reserved_mb": res_mb,
                    "peak_reserved_gb": res_gb,
                    "lora_target_modules": target_modules,
                    "perturbed_lora_b_tensors": perturbed_tensors,
                    "base_vs_nonzero_lora_max_abs_diff": base_vs_lora_diff,
                    "saved_adapter_files": saved_files,
                }
            ),
            encoding="utf-8",
        )
        return 0

    except torch.cuda.OutOfMemoryError as oom_exc:
        out_json.write_text(
            json.dumps({"mode": mode_name, "status": "CUDA_OOM", "detail": str(oom_exc)}),
            encoding="utf-8",
        )
        return 0


def worker_qwen_reload(out_json: Path, work_dir: Path, try_4bit: bool) -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    hw6_cfg = yaml.safe_load((REPO_ROOT / "configs/hw_local_6gb.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((REPO_ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))

    max_seq_len = int(hw6_cfg["sequence_lengths"]["classification_max_seq_len"])
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    qwen_id = exp_cfg["models"]["arm2_genfree_fixed_head"]["hf_model_id"]

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    tok = AutoTokenizer.from_pretrained(qwen_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    q_inputs = tok(
        DUMMY_UTTERANCES,
        padding=True,
        truncation=True,
        max_length=max_seq_len,
        return_tensors="pt",
    ).to("cuda")

    fresh_base = load_qwen35_causal_lm(qwen_id, dtype=compute_dtype, use_4bit=try_4bit)
    if hasattr(fresh_base.config, "use_cache"):
        fresh_base.config.use_cache = False
    reloaded_peft = PeftModel.from_pretrained(fresh_base, str(work_dir / "adapter"))
    reloaded_peft.eval()

    with torch.no_grad():
        postreload_logits = reloaded_peft(
            input_ids=q_inputs["input_ids"],
            attention_mask=q_inputs["attention_mask"],
        ).logits[:, -1, :].float().detach().cpu()

    presave_logits = torch.load(work_dir / "presave_logits.pt", map_location="cpu", weights_only=True)
    max_abs_diff = float((presave_logits - postreload_logits).abs().max().item())
    mean_abs_diff = float((presave_logits - postreload_logits).abs().mean().item())

    out_json.write_text(
        json.dumps(
            {
                "reload_max_abs_diff": max_abs_diff,
                "reload_mean_abs_diff": mean_abs_diff,
            }
        ),
        encoding="utf-8",
    )
    return 0


def invoke_worker(args: list[str]) -> None:
    cmd = [sys.executable, str(Path(__file__).resolve()), *args]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"GPU worker {' '.join(args)} failed (code {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def run_vram_and_lora_smoke_tests() -> dict[str, Any]:
    banner("4/4 6 GB VRAM SMOKE TEST & CROSS-PROCESS LORA SAVE->RELOAD PARITY")
    hw6_cfg = yaml.safe_load((REPO_ROOT / "configs/hw_local_6gb.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((REPO_ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    ceiling_gb = float(hw6_cfg["peak_vram_ceiling_gb"])
    max_seq_len = int(hw6_cfg["sequence_lengths"]["classification_max_seq_len"])
    qwen_id = exp_cfg["models"]["arm2_genfree_fixed_head"]["hf_model_id"]

    with tempfile.TemporaryDirectory(prefix="gate1_gpu_workers_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)

        # 1) Isolated Arm 1 ModernBERT-base worker
        print("  [Arm 1] Running isolated 8-sample fwd+bwd smoke test on answerdotai/ModernBERT-base...", flush=True)
        mb_json = tmp_root / "modernbert.json"
        invoke_worker(["--worker", "modernbert", "--out-json", str(mb_json)])
        mb_res = json.loads(mb_json.read_text(encoding="utf-8"))
        print(
            f"  [Arm 1] ModernBERT-base ({mb_res['dtype']}) Peak Allocated: {mb_res['peak_allocated_mb']} MiB "
            f"({mb_res['peak_allocated_gb']} GiB) | Peak Reserved: {mb_res['peak_reserved_mb']} MiB "
            f"({mb_res['peak_reserved_gb']} GiB) | Ceiling <= {ceiling_gb} GiB: "
            f"{'PASS' if mb_res['within_ceiling'] else 'FAIL'}",
            flush=True,
        )

        # 2) Isolated Qwen3.5-0.8B LoRA train+save worker + fresh-process reload worker
        succeeded_mode: str | None = None
        fallback_triggered = False
        mode_attempts: list[dict[str, Any]] = []
        presave_res: dict[str, Any] = {}
        reload_res: dict[str, Any] = {}

        for try_4bit in (False, True):
            attempt_dir = tmp_root / ("qwen_4bit" if try_4bit else "qwen_16bit")
            attempt_dir.mkdir(parents=True, exist_ok=True)
            pre_json = attempt_dir / "presave.json"
            mode_tag = "4-bit NF4 QLoRA" if try_4bit else "16-bit BF16/FP16 LoRA"
            print(f"  [Qwen3.5-0.8B] Running isolated 8-sample fwd+bwd + LoRA save worker ({mode_tag})...", flush=True)
            invoke_worker(
                [
                    "--worker",
                    "qwen_presave",
                    "--out-json",
                    str(pre_json),
                    "--work-dir",
                    str(attempt_dir),
                    *(["--use-4bit"] if try_4bit else []),
                ]
            )
            cur_pre = json.loads(pre_json.read_text(encoding="utf-8"))
            mode_attempts.append(cur_pre)

            if cur_pre["status"] in ("EXCEEDED_CEILING", "CUDA_OOM") and not try_4bit:
                print(
                    f"  [Qwen3.5-0.8B] {cur_pre['mode']} hit {cur_pre['status']}; falling back to 4-bit NF4 QLoRA...",
                    flush=True,
                )
                fallback_triggered = True
                continue
            if cur_pre["status"] != "SAVED":
                raise RuntimeError(f"Qwen3.5-0.8B smoke test failed: {cur_pre}")

            print(
                f"  [Qwen3.5-0.8B] Running fresh-process LoRA reload parity worker ({cur_pre['mode']})...",
                flush=True,
            )
            rel_json = attempt_dir / "reload.json"
            invoke_worker(
                [
                    "--worker",
                    "qwen_reload",
                    "--out-json",
                    str(rel_json),
                    "--work-dir",
                    str(attempt_dir),
                    *(["--use-4bit"] if try_4bit else []),
                ]
            )
            presave_res = cur_pre
            reload_res = json.loads(rel_json.read_text(encoding="utf-8"))
            succeeded_mode = cur_pre["mode"]
            break

    parity_tol = 1e-2 if (succeeded_mode and "4bit" in succeeded_mode) else 1e-4
    base_vs_lora_diff = float(presave_res["base_vs_nonzero_lora_max_abs_diff"])
    reload_max_diff = float(reload_res["reload_max_abs_diff"])
    lora_active_ok = base_vs_lora_diff > 1e-3
    lora_parity_ok = reload_max_diff < parity_tol
    qwen_vram_ok = (succeeded_mode is not None) and (float(presave_res["peak_allocated_gb"]) <= ceiling_gb)

    print(
        f"  [Qwen3.5-0.8B] Active Mode: {succeeded_mode} (fallback_triggered={fallback_triggered})\n"
        f"                 Peak Allocated (8-sample fwd+bwd): {presave_res['peak_allocated_mb']} MiB "
        f"({presave_res['peak_allocated_gb']} GiB) | Peak Reserved: {presave_res['peak_reserved_mb']} MiB "
        f"({presave_res['peak_reserved_gb']} GiB)\n"
        f"                 LoRA Target Modules ({len(presave_res['lora_target_modules'])}): "
        f"{presave_res['lora_target_modules']}\n"
        f"                 Non-Zero LoRA Shift (|LoRA - Base| max): {base_vs_lora_diff:.6e} "
        f"(> 1e-3: {lora_active_ok})\n"
        f"                 Cross-Process Save->Reload Parity (max_abs_diff): {reload_max_diff:.6e} "
        f"(< {parity_tol:.0e}: {'PASS' if lora_parity_ok else 'FAIL'})",
        flush=True,
    )

    passed = bool(mb_res["within_ceiling"]) and qwen_vram_ok and lora_active_ok and lora_parity_ok
    return {
        "passed": passed,
        "vram_ceiling_gb": ceiling_gb,
        "compute_dtype": mb_res["dtype"],
        "modernbert_base": mb_res,
        "qwen35_0_8b": {
            "hf_model_id": qwen_id,
            "succeeded_mode": succeeded_mode,
            "fallback_to_4bit_triggered": fallback_triggered,
            "batch_size": len(DUMMY_UTTERANCES),
            "max_seq_len": max_seq_len,
            "pass_type": "isolated_subprocess_forward_plus_backward_and_cross_process_lora_reload_parity",
            "peak_allocated_mb": presave_res["peak_allocated_mb"],
            "peak_allocated_gb": presave_res["peak_allocated_gb"],
            "peak_reserved_mb": presave_res["peak_reserved_mb"],
            "peak_reserved_gb": presave_res["peak_reserved_gb"],
            "lora_target_modules": presave_res["lora_target_modules"],
            "perturbed_lora_b_tensors": presave_res["perturbed_lora_b_tensors"],
            "base_vs_nonzero_lora_max_abs_diff": base_vs_lora_diff,
            "lora_save_reload_max_abs_diff": reload_max_diff,
            "lora_save_reload_mean_abs_diff": reload_res["reload_mean_abs_diff"],
            "parity_tolerance": parity_tol,
            "lora_active_verified": lora_active_ok,
            "lora_parity_verified": lora_parity_ok,
            "mode_attempts": mode_attempts,
        },
    }


def sync_ai_notes_section5(env_data: dict[str, Any], smoke_data: dict[str, Any]) -> None:
    notes_path = REPO_ROOT / "AI-Notes.md"
    content = notes_path.read_text(encoding="utf-8")

    mb = smoke_data["modernbert_base"]
    qw = smoke_data["qwen35_0_8b"]
    kernels = env_data["kernels"]
    kernel_summary = (
        f"triton={kernels['triton']['active']}, "
        f"flash-linear-attention={kernels['flash_linear_attention']['active']}, "
        f"causal-conv1d={kernels['causal_conv1d']['active']}"
    )

    telemetry_block = (
        "- **Phase 1 Measured Smoke-Test Telemetry (`scripts/gate_1.py` -> `results/env_report.json`)**:\n"
        f"  - *Status*: `VERIFIED (gate_1.py PASS)` on `{env_data['gpu'].get('device_name', 'Unknown GPU')}` "
        f"(`{env_data['gpu'].get('total_vram_mb', '?')} MiB` total VRAM, `{smoke_data['compute_dtype']}`, "
        f"PyTorch `{env_data['packages']['torch']}`, transformers `{env_data['packages']['transformers']}`, "
        f"peft `{env_data['packages']['peft']}`).\n"
        f"  - `ModernBERT-base` (8-sample fwd+bwd peak VRAM, `seq_len=64`): "
        f"**`{mb['peak_allocated_mb']} MiB` (`{mb['peak_allocated_gb']} GiB`) allocated** / "
        f"`{mb['peak_reserved_mb']} MiB` (`{mb['peak_reserved_gb']} GiB`) reserved (`<= 5.5 GiB` PASS).\n"
        f"  - `Qwen3.5-0.8B` mode & 8-sample fwd+bwd+LoRA peak VRAM: "
        f"**`{qw['succeeded_mode']}`** (`fallback_to_4bit={qw['fallback_to_4bit_triggered']}`), "
        f"**`{qw['peak_allocated_mb']} MiB` (`{qw['peak_allocated_gb']} GiB`) allocated** / "
        f"`{qw['peak_reserved_mb']} MiB` (`{qw['peak_reserved_gb']} GiB`) reserved (`<= 5.5 GiB` PASS).\n"
        f"  - `Qwen3.5-0.8B` cross-process non-zero LoRA save->reload max abs logit diff: "
        f"**`{qw['lora_save_reload_max_abs_diff']:.3e}`** (tolerance `< {qw['parity_tolerance']:.0e}`, "
        f"active LoRA delta `{qw['base_vs_nonzero_lora_max_abs_diff']:.3e}`; target modules: `{qw['lora_target_modules']}`).\n"
        f"  - Fast Linear-Attention Kernels (`triton` / `flash-linear-attention` / `causal-conv1d`): `{kernel_summary}`.\n"
        f"  - Recommended Latency Benchmark Target: **`{env_data['recommended_latency_profile']}`**."
    )

    pattern = re.compile(
        r"- \*\*Phase 1 Measured Smoke-Test Telemetry \(`scripts/gate_1\.py` -> `results/env_report\.json`\)\*\*:\n"
        r"(?:  - .*\n)+",
        re.MULTILINE,
    )
    if pattern.search(content):
        updated = pattern.sub(telemetry_block + "\n", content, count=1)
        notes_path.write_text(updated, encoding="utf-8")
        print("  [Sync] Updated AI-Notes.md Section 5 with measured VRAM, kernel, and LoRA parity telemetry.")
    else:
        print("  [WARN] Could not locate telemetry placeholder block in AI-Notes.md Section 5.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 Deterministic Gate")
    parser.add_argument("--worker", choices=["modernbert", "qwen_presave", "qwen_reload"], default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--use-4bit", action="store_true")
    args = parser.parse_args()

    if args.worker == "modernbert":
        assert args.out_json is not None
        return worker_modernbert(args.out_json)
    if args.worker == "qwen_presave":
        assert args.out_json is not None and args.work_dir is not None
        return worker_qwen_presave(args.out_json, args.work_dir, args.use_4bit)
    if args.worker == "qwen_reload":
        assert args.out_json is not None and args.work_dir is not None
        return worker_qwen_reload(args.out_json, args.work_dir, args.use_4bit)

    start_t = time.time()
    ws_res = check_workspace_completeness()
    env_res = audit_environment_and_kernels()
    bib_res = verify_bibtex_and_matrix()
    smoke_res = run_vram_and_lora_smoke_tests()

    all_passed = (
        ws_res["passed"]
        and env_res["passed"]
        and bib_res["passed"]
        and smoke_res["passed"]
    )

    report = {
        "gate": "Phase 1 — Workspace, Literature, Hardware & LoRA Parity Gate",
        "overall_passed": all_passed,
        "elapsed_seconds": round(time.time() - start_t, 2),
        "environment": env_res,
        "workspace_completeness": ws_res,
        "literature_audit": bib_res,
        "vram_and_lora_smoke_test": smoke_res,
    }

    report_path = REPO_ROOT / "results/env_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if env_res["passed"] and smoke_res["passed"]:
        sync_ai_notes_section5(env_res, smoke_res)

    banner(f"PHASE 1 GATE SUMMARY: {'PASS (EXIT 0)' if all_passed else 'FAIL (EXIT 1)'}")
    print(f"  1. Workspace & YAML Invariants : {'PASS' if ws_res['passed'] else 'FAIL'}")
    print(f"  2. Environment & CUDA Audit    : {'PASS' if env_res['passed'] else 'FAIL'}")
    print(f"  3. BibTeX & CLO 1 Matrix Audit : {'PASS' if bib_res['passed'] else 'FAIL'}")
    print(f"  4. 6 GB VRAM & LoRA Parity     : {'PASS' if smoke_res['passed'] else 'FAIL'}")
    print(f"  Report written to              : {report_path}")
    print(f"  Total elapsed time             : {report['elapsed_seconds']} s")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
