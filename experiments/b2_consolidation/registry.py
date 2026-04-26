"""Shared registry for B2 hypotheses.

Lives in its own module so `python -m harness` does not create a duplicate
namespace via __main__ (same pattern as b1_reinforcement/registry.py).

The registry stores callables of signature `classify(case, openrouter)`,
where `case` is a dict produced by dataset_generator.py and `openrouter` is an
already-constructed `OpenRouterAdapter`. Approaches return a `Prediction` dict
described below.
"""

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

# Five Phase-3 actions. Order matters for confusion-matrix display.
LABELS: list[str] = ["ADD", "REINFORCE", "UPDATE", "DELETE", "SKIP"]

# Memory types from src/brainai_core/domain/types.py — used to validate
# `predicted_memory_type` and to build prompts.
MEMORY_TYPES: list[str] = [
    "episodic", "semantic", "procedural", "strategy", "guardrail", "prospective",
]


@dataclass
class Prediction:
    """Output of an approach's `classify(case, openrouter)` call."""

    case_id: str
    predicted_action: str            # one of LABELS
    predicted_target_index: int | None    # 1..n existing facts (or None for ADD/SKIP)
    predicted_new_content: str | None     # for ADD / UPDATE
    predicted_memory_type: str | None     # one of MEMORY_TYPES, or None
    raw_response: str                # full LLM text or "rule:..." when skipped
    parse_failed: bool               # True if JSON could not be parsed
    cost_usd: float                  # cost of this single classify (LLM + embed)
    latency_ms: float                # wall-clock for the classify call
    error: str | None = None         # set on hard failure (network, etc.)


# Approach signature: takes a case dict + an OpenRouterAdapter instance.
# Returns a Prediction. Latency may be filled in by harness if 0.0.
ClassifyFunc = Callable[[dict[str, Any], Any], Awaitable[Prediction]]

HYPOTHESES: dict[str, tuple[str, ClassifyFunc]] = {}


def register(hypothesis_id: str, description: str):
    """Decorator: registers a classify function under a hypothesis id."""

    def deco(func: ClassifyFunc) -> ClassifyFunc:
        HYPOTHESES[hypothesis_id] = (description, func)
        return func

    return deco


# ── Thresholds (locked in HYPOTHESES.md §"Метрика и winning criteria") ────────

THRESHOLDS: dict[str, dict[str, float]] = {
    "macro_f1":            {"good": 0.80, "ok": 0.70},
    "update_recall":       {"good": 0.85, "ok": 0.75},
    "delete_recall":       {"good": 0.85, "ok": 0.75},
    "reinforce_precision": {"good": 0.90, "ok": 0.85},
    "cost_per_cluster":    {"good": 0.001, "ok": 0.005},
    "latency_p95_ms":      {"good": 3000, "ok": 8000},
}
LOWER_IS_BETTER: set[str] = {"cost_per_cluster", "latency_p95_ms"}


def metric_status(name: str, value: float) -> str:
    """Return 'GOOD' | 'OK' | 'POOR' for a metric value vs locked thresholds."""
    t = THRESHOLDS[name]
    lower_better = name in LOWER_IS_BETTER
    if lower_better:
        if value <= t["good"]:
            return "GOOD"
        if value <= t["ok"]:
            return "OK"
        return "POOR"
    if value >= t["good"]:
        return "GOOD"
    if value >= t["ok"]:
        return "OK"
    return "POOR"
