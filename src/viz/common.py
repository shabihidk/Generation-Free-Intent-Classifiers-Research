"""Shared inputs, arm styling and number formatting for Phase 5 tables and figures."""

from __future__ import annotations

from typing import Any

from src.eval.cache import LATENCY_PATH, MASTER_PATH, REPO_ROOT, STATS_PATH, read_json

ERROR_PATH = REPO_ROOT / "results/error_analysis.json"
GENERATED_DIR = REPO_ROOT / "paper/generated"
RESULT_FIG_DIR = REPO_ROOT / "results/figures"
PAPER_FIG_DIR = REPO_ROOT / "paper/figures"

ARMS = ["arm1_modernbert", "arm2_qwen_head", "arm3_qwen_typed", "arm4_qwen_ar"]
ARM_WORD = dict(zip(ARMS, ["ArmOne", "ArmTwo", "ArmThree", "ArmFour"]))
ARM_NAME = dict(zip(ARMS, ["Arm 1: ModernBERT", "Arm 2: Qwen fixed head", "Arm 3: Qwen typed readout", "Arm 4: Qwen autoregressive"]))
ARM_SHORT = dict(zip(ARMS, ["Arm 1", "Arm 2", "Arm 3", "Arm 4"]))
# Okabe-Ito colours with at least 3:1 contrast on white; marker and line style repeat the coding.
ARM_COLOR = dict(zip(ARMS, ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]))
ARM_MARKER = dict(zip(ARMS, ["o", "s", "D", "^"]))
ARM_LINE = dict(zip(ARMS, ["-", "--", "-.", ":"]))

MATCHED_PAIRS = [("arm3_qwen_typed", "arm2_qwen_head"), ("arm3_qwen_typed", "arm4_qwen_ar"), ("arm2_qwen_head", "arm4_qwen_ar")]
ENCODER_PAIRS = [("arm3_qwen_typed", "arm1_modernbert"), ("arm2_qwen_head", "arm1_modernbert"), ("arm4_qwen_ar", "arm1_modernbert")]
SCOPE = "pooled_clustered"
NEAR, FAR = "id_plus_near_ood", "id_plus_far_ood"


def load_inputs() -> dict[str, Any]:
    return {
        "master": read_json(MASTER_PATH),
        "stats": read_json(STATS_PATH),
        "latency": read_json(LATENCY_PATH),
        "errors": read_json(ERROR_PATH),
    }


def holm_key(pair: tuple[str, str]) -> str:
    """Preregistered 3-pair family for matched-backbone pairs, 6-pair family for encoder pairs."""
    return "p_holm_matched3" if pair in MATCHED_PAIRS else "p_holm_family6"


def test_cell(stats: dict[str, Any], metric: str, regime: str, variant: str, pair: tuple[str, str]) -> dict[str, float]:
    """Utterance-clustered test for one pair: DeLong for AUROC, paired bootstrap otherwise."""
    name = f"{pair[0]}_vs_{pair[1]}"
    if metric == "auroc":
        cell = stats["delong_auroc"][regime][variant][SCOPE][name]
    else:
        cell = stats["paired_bootstrap"][regime][variant][metric][SCOPE][name]
    return {"delta": cell["delta"], "p": cell["p"], "p_holm": cell[holm_key(pair)]}
