"""Read-only access to the Phase 3 prediction caches plus shared JSON helpers (Phase 4)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.calibration.metrics import fixed_hash_keys, log_probs, neg_entropy, neg_free_energy

REPO_ROOT = Path(__file__).resolve().parents[2]
PRED_DIR = REPO_ROOT / "results/predictions"
DATA_DIR = REPO_ROOT / "data/processed"
MASTER_PATH = REPO_ROOT / "results/master_metrics.json"
STATS_PATH = REPO_ROOT / "results/stat_tests.json"
LATENCY_PATH = REPO_ROOT / "results/latency_profile.json"

SEEDS = [42, 1337, 2026]
LOGIT_ARMS = ["arm1_modernbert", "arm2_qwen_head", "arm3_qwen_typed"]
AR_ARM = "arm4_qwen_ar"
ALL_ARMS = LOGIT_ARMS + [AR_ARM]
MATCHED_BACKBONE_ARMS = ["arm2_qwen_head", "arm3_qwen_typed", "arm4_qwen_ar"]
VARIANTS = ["raw", "cal"]
CLOSED_SPLITS = ["test_id", "test_lexical_shift"]
OOD_REGIMES = {"id_plus_near_ood": "test_near_ood", "id_plus_far_ood": "test_far_ood"}
TEST_SPLITS = CLOSED_SPLITS + list(OOD_REGIMES.values())


@dataclass(frozen=True)
class SplitView:
    """One arm x seed x variant x split. `rank` is monotone in `conf`; higher = more ID."""

    conf: np.ndarray
    rank: np.ndarray
    pred: np.ndarray
    labels: np.ndarray
    correct: np.ndarray  # I[pred == y] on ID splits, 0 on every OOD row
    valid: np.ndarray


class CachedRun:
    """Lazy view over one `results/predictions/<arm>_seed<S>.npz` file."""

    def __init__(self, arm: str, seed: int, pred_dir: Path = PRED_DIR) -> None:
        self.arm, self.seed = arm, seed
        self.path = pred_dir / f"{arm}_seed{seed}.npz"
        with np.load(self.path, allow_pickle=False) as z:
            self._z = {k: z[k] for k in z.files if not k.startswith("val_id_") and not k.endswith("generated_text")}
        self.t_star = float(self._z["temperature_star"])
        self.meta = json.loads((pred_dir / f"{arm}_seed{seed}_meta.json").read_text(encoding="utf-8"))

    @property
    def is_ar(self) -> bool:
        return self.arm == AR_ARM

    def temperature(self, variant: str) -> float:
        return 1.0 if variant == "raw" else self.t_star

    def logits(self, split: str) -> np.ndarray:
        return self._z[f"{split}_logits"]

    def view(self, split: str, variant: str) -> SplitView:
        labels = self._z[f"{split}_labels"].astype(np.int64)
        if self.is_ar:
            conf = self._z[f"{split}_seq_conf_{variant}"].astype(np.float64)
            rank = self._z[f"{split}_seq_logprob_sum"].astype(np.float64) / self._z[f"{split}_seq_len"].astype(np.float64)
            pred = self._z[f"{split}_pred_id"].astype(np.int64)
            valid = self._z[f"{split}_schema_valid"].astype(bool)
        else:
            log_p = log_probs(self.logits(split), self.temperature(variant))
            pred = np.argmax(log_p, axis=1).astype(np.int64)
            conf = np.exp(log_p[np.arange(len(pred)), pred])
            rank = conf
            valid = np.ones(len(pred), dtype=bool)
        correct = ((pred == labels) & (labels >= 0)).astype(np.float64)
        return SplitView(conf=conf, rank=rank, pred=pred, labels=labels, correct=correct, valid=valid)

    def scoring_functions(self, split: str, variant: str) -> dict[str, np.ndarray]:
        """Ablation 2 scores for Arms 1-3 (higher = more ID)."""
        t = self.temperature(variant)
        log_p = log_probs(self.logits(split), t)
        return {
            "msp": np.exp(log_p.max(axis=1)),
            "neg_entropy": neg_entropy(log_p),
            "neg_free_energy": neg_free_energy(self.logits(split), t),
        }

    def first_token_scores(self, split: str) -> dict[str, np.ndarray]:
        """Arm 4 auxiliary first-token scores (higher = more ID; cached energy is -logsumexp)."""
        return {
            "neg_first_tok_entropy": -self._z[f"{split}_first_tok_entropy"].astype(np.float64),
            "neg_first_tok_energy": -self._z[f"{split}_first_tok_energy"].astype(np.float64),
        }


def load_rows(split: str) -> list[dict[str, Any]]:
    with (DATA_DIR / f"{split}.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_tie_keys() -> dict[str, np.ndarray]:
    return {sp: fixed_hash_keys(r["example_id"] for r in load_rows(sp)) for sp in TEST_SPLITS}


def load_all_runs() -> dict[tuple[str, int], CachedRun]:
    return {(arm, seed): CachedRun(arm, seed) for arm in ALL_ARMS for seed in SEEDS}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    """Strict JSON (raises on NaN/Inf), LF newlines, stable key order as constructed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
