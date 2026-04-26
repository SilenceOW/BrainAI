"""H0: Sonnet 4.5 baseline + full Phase-3 5-action prompt.

This is the model that the Phase-3 spec currently mandates. All other
hypotheses are measured against this baseline.
"""

from __future__ import annotations

from typing import Any

from brainai_core.adapters.openrouter import OpenRouterAdapter

from experiments.b2_consolidation.approaches._common import (
    SONNET_MODEL,
    build_5action_prompt,
    chat_call,
    normalize_action,
    normalize_target_index,
    parse_json_response,
)
from experiments.b2_consolidation.registry import LABELS, Prediction, register


@register("h0_sonnet", "Phase-3 baseline: Sonnet 4.5 + 5-action prompt")
async def classify(case: dict[str, Any], openrouter: OpenRouterAdapter) -> Prediction:
    prompt, n_facts = build_5action_prompt(case, top_n=15)
    try:
        text, cost, _, _, latency = await chat_call(
            openrouter, SONNET_MODEL, prompt, max_tokens=400, temperature=0.0,
        )
    except Exception as e:
        return Prediction(
            case_id=case["id"],
            predicted_action="SKIP",
            predicted_target_index=None,
            predicted_new_content=None,
            predicted_memory_type=None,
            raw_response="",
            parse_failed=True,
            cost_usd=0.0,
            latency_ms=0.0,
            error=f"chat_call_failed: {e}",
        )

    parsed, parse_failed = parse_json_response(text)
    if parse_failed or parsed is None:
        return Prediction(
            case_id=case["id"],
            predicted_action="SKIP",
            predicted_target_index=None,
            predicted_new_content=None,
            predicted_memory_type=None,
            raw_response=text,
            parse_failed=True,
            cost_usd=cost,
            latency_ms=latency,
        )

    action = normalize_action(parsed.get("action"), LABELS)
    target_idx = normalize_target_index(parsed.get("target_index"), n_facts) \
        if action in ("REINFORCE", "UPDATE", "DELETE") else None
    new_content = parsed.get("new_content")
    if not isinstance(new_content, str):
        new_content = None
    memory_type = parsed.get("memory_type")
    if not isinstance(memory_type, str):
        memory_type = None

    return Prediction(
        case_id=case["id"],
        predicted_action=action,
        predicted_target_index=target_idx,
        predicted_new_content=new_content,
        predicted_memory_type=memory_type,
        raw_response=text,
        parse_failed=False,
        cost_usd=cost,
        latency_ms=latency,
    )
