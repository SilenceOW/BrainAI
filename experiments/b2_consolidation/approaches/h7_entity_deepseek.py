"""H7: entity normalizer Haiku → DeepSeek V3.2 (5× cheaper).

This approach runs on a SEPARATE mini-dataset (entity_dataset.jsonl). It's
not registered in the main HYPOTHESES registry — instead, the harness has a
dedicated `--entity-run` mode that loads entity_dataset.jsonl and dispatches
to two side-by-side runners (Haiku baseline + DeepSeek challenger).

Each runner:
1. Reads {content} from the case.
2. Calls the model with the verbatim ENTITY_NORMALIZER_PROMPT from Phase-3 §4.2.
3. Parses {canonical, variants[]} from the response.
4. Returns scoring inputs to the harness:
   - predicted_canonical (str|None)
   - predicted_variants (list[str])
   - parse_failed
   - cost_usd, latency_ms

Scoring (computed by harness, not here):
- entity_precision/recall against gold_canonical
- variants_f1: |pred ∩ gold| / max(|pred|, |gold|, 1)  (Jaccard-style)
- entity_f1: harmonic mean of canonical match (0/1) and variants_f1
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from brainai_core.adapters.openrouter import OpenRouterAdapter

from experiments.b2_consolidation.approaches._common import (
    DEEPSEEK_MODEL,
    ENTITY_NORMALIZER_PROMPT,
    HAIKU_MODEL,
    chat_call,
    parse_json_response,
)


@dataclass
class EntityPrediction:
    case_id: str
    model: str
    predicted_canonical: str | None
    predicted_variants: list[str]
    raw_response: str
    parse_failed: bool
    cost_usd: float
    latency_ms: float
    error: str | None = None


def _normalize_canonical(raw: Any) -> str | None:
    """Map JSON 'canonical' value to a clean str|None.

    Accepts None / "null" / "" → None (model said "no entity"), else lowercase
    stripped string."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        return None
    val = raw.strip()
    if not val or val.lower() in ("null", "none"):
        return None
    return val.lower()


def _normalize_variants(raw: Any) -> list[str]:
    """Map JSON 'variants' to list[str], dropping empty / non-string entries."""
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for v in raw:
        if isinstance(v, str) and v.strip():
            out.append(v.strip())
    return out


async def _normalize_one(case: dict[str, Any], model: str,
                         openrouter: OpenRouterAdapter) -> EntityPrediction:
    content = str(case.get("content") or "")
    prompt = ENTITY_NORMALIZER_PROMPT.format(content=content)
    t0 = time.perf_counter()
    try:
        text, cost, _, _, latency = await chat_call(
            openrouter, model, prompt, max_tokens=200, temperature=0.0,
        )
    except Exception as e:
        return EntityPrediction(
            case_id=case["id"],
            model=model,
            predicted_canonical=None,
            predicted_variants=[],
            raw_response="",
            parse_failed=True,
            cost_usd=0.0,
            latency_ms=(time.perf_counter() - t0) * 1000,
            error=f"chat_call_failed: {e}",
        )

    parsed, parse_failed = parse_json_response(text)
    if parse_failed or parsed is None:
        return EntityPrediction(
            case_id=case["id"],
            model=model,
            predicted_canonical=None,
            predicted_variants=[],
            raw_response=text,
            parse_failed=True,
            cost_usd=cost,
            latency_ms=latency,
        )

    return EntityPrediction(
        case_id=case["id"],
        model=model,
        predicted_canonical=_normalize_canonical(parsed.get("canonical")),
        predicted_variants=_normalize_variants(parsed.get("variants")),
        raw_response=text,
        parse_failed=False,
        cost_usd=cost,
        latency_ms=latency,
    )


async def normalize_with_haiku(case: dict[str, Any],
                               openrouter: OpenRouterAdapter) -> EntityPrediction:
    """Phase-3 baseline runner — Haiku 4.5."""
    return await _normalize_one(case, HAIKU_MODEL, openrouter)


async def normalize_with_deepseek(case: dict[str, Any],
                                  openrouter: OpenRouterAdapter) -> EntityPrediction:
    """H7 challenger — DeepSeek V3.2."""
    return await _normalize_one(case, DEEPSEEK_MODEL, openrouter)


# Scoring helpers — harness uses them directly. Kept here so the entity-
# specific scoring lives next to the prediction code.

def score_canonical(pred: str | None, gold: str | None) -> bool:
    """1 if both None or both lowercase-equal, else 0.

    A None gold (category=none) demands a None prediction to score 1.
    """
    if gold is None:
        return pred is None
    if pred is None:
        return False
    return pred.lower() == gold.lower()


def score_variants(pred: list[str], gold: list[str]) -> tuple[float, float, float]:
    """Return (precision, recall, f1) on case-insensitive set match.

    Precision = |pred ∩ gold| / max(|pred|, 1)
    Recall    = |pred ∩ gold| / max(|gold|, 1)
    F1        = harmonic mean
    Both empty → (1.0, 1.0, 1.0) (perfect agreement on "no variants").
    """
    p_set = {v.lower() for v in pred}
    g_set = {v.lower() for v in gold}
    if not p_set and not g_set:
        return 1.0, 1.0, 1.0
    inter = p_set & g_set
    precision = len(inter) / max(len(p_set), 1)
    recall = len(inter) / max(len(g_set), 1)
    if precision + recall == 0:
        return precision, recall, 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1
