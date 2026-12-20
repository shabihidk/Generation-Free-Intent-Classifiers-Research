#!/usr/bin/env python3
"""Laptop-Safe Resumable Phase 3 Orchestrator (`scripts/run_phase3.py`).

Executes each `(arm, seed)` training + temperature-scaling + 5-split caching job
in an isolated Python subprocess (releasing 100% of CUDA memory and Windows
virtual commit charge between runs), redirects verbose logs to
`logs/phase3_<arm>_seed<S>.log`, enforces cooldown pauses for laptop thermal
safety, and prints only compact JSON summaries.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.common import ALL_ARMS, verify_saved_prediction_pair

ARM_SCRIPTS = {
    "arm1_modernbert": REPO_ROOT / "src/models/arm1_modernbert.py",
    "arm2_qwen_head": REPO_ROOT / "src/models/arm2_qwen_head.py",
    "arm3_qwen_typed": REPO_ROOT / "src/models/arm3_qwen_typed.py",
    "arm4_qwen_ar": REPO_ROOT / "src/models/arm4_qwen_ar.py",
}


def _extract_summary_json(log_path: Path) -> dict[str, Any] | None:
    if not log_path.exists():
        return None
    for line in reversed(log_path.read_text(encoding="utf-8", errors="replace").splitlines()):
        if line.startswith("SUMMARY_JSON:"):
            return json.loads(line[len("SUMMARY_JSON:") :].strip())
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 training across arms and seeds.")
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=ALL_ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1337, 2026])
    parser.add_argument("--hw-config", type=Path, default=REPO_ROOT / "configs/hw_local_6gb.yaml")
    parser.add_argument("--exp-config", type=Path, default=REPO_ROOT / "configs/experiment.yaml")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data/processed")
    parser.add_argument("--pred-dir", type=Path, default=REPO_ROOT / "results/predictions")
    parser.add_argument("--ckpt-root", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--log-dir", type=Path, default=REPO_ROOT / "logs")
    parser.add_argument("--resume", action="store_true", help="Skip (arm, seed) pairs already cached and valid.")
    parser.add_argument("--cooldown-sec", type=int, default=30, help="Cooldown sleep seconds between GPU runs.")
    parser.add_argument(
        "--qwen-micro-batch",
        type=int,
        default=None,
        help="Optional micro-batch override for Qwen3.5 arms (must divide effective_batch_size=32, e.g. 4 or 8).",
    )
    args = parser.parse_args()

    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.pred_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_root.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, int]] = [(arm, seed) for seed in args.seeds for arm in args.arms]
    run_results: list[dict[str, Any]] = []
    executed_count = 0

    for job_idx, (arm, seed) in enumerate(jobs, start=1):
        if args.resume and verify_saved_prediction_pair(arm, seed, pred_dir=args.pred_dir):
            meta_path = args.pred_dir / f"{arm}_seed{seed}_meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            rec = {
                "job": f"{job_idx}/{len(jobs)}",
                "arm": arm,
                "seed": seed,
                "status": "SKIPPED_RESUME",
                "val_id_acc": meta.get("val_id_acc"),
                "temperature_star": meta.get("temperature_star"),
                "peak_vram_gib": meta.get("peak_vram_gib"),
            }
            run_results.append(rec)
            print(json.dumps(rec), flush=True)
            continue

        if executed_count > 0 and args.cooldown_sec > 0:
            print(json.dumps({"event": "cooldown", "seconds": args.cooldown_sec}), flush=True)
            time.sleep(args.cooldown_sec)

        log_path = args.log_dir / f"phase3_{arm}_seed{seed}.log"
        cmd = [
            sys.executable,
            str(ARM_SCRIPTS[arm]),
            "--seed",
            str(seed),
            "--exp-config",
            str(args.exp_config),
            "--hw-config",
            str(args.hw_config),
            "--data-dir",
            str(args.data_dir),
            "--pred-dir",
            str(args.pred_dir),
            "--ckpt-root",
            str(args.ckpt_root),
        ]
        if args.qwen_micro_batch is not None and arm != "arm1_modernbert":
            cmd.extend(["--micro-batch-override", str(args.qwen_micro_batch)])

        env = os.environ.copy()
        env["TQDM_DISABLE"] = "1"
        env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["PYTHONUNBUFFERED"] = "1"

        t0 = time.perf_counter()
        print(
            json.dumps(
                {
                    "event": "start",
                    "job": f"{job_idx}/{len(jobs)}",
                    "arm": arm,
                    "seed": seed,
                    "log": str(log_path.relative_to(REPO_ROOT)).replace("\\", "/")
                    if log_path.is_relative_to(REPO_ROOT)
                    else str(log_path),
                }
            ),
            flush=True,
        )
        with log_path.open("w", encoding="utf-8", newline="\n") as log_f:
            proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, cwd=str(REPO_ROOT))
        wall_sec = round(time.perf_counter() - t0, 2)
        executed_count += 1

        if proc.returncode != 0:
            tail_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            print(
                json.dumps(
                    {
                        "event": "FAILED",
                        "arm": arm,
                        "seed": seed,
                        "returncode": proc.returncode,
                        "wall_sec": wall_sec,
                    }
                ),
                file=sys.stderr,
                flush=True,
            )
            print("--- LAST 40 LOG LINES ---", file=sys.stderr)
            print("\n".join(tail_lines), file=sys.stderr, flush=True)
            return proc.returncode

        summary = _extract_summary_json(log_path) or {}
        rec = {
            "event": "done",
            "job": f"{job_idx}/{len(jobs)}",
            "wall_sec": wall_sec,
            **summary,
        }
        run_results.append(rec)
        print(json.dumps(rec), flush=True)

    print(json.dumps({"phase3_runner_status": "OK", "jobs_total": len(jobs), "jobs_executed": executed_count}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
