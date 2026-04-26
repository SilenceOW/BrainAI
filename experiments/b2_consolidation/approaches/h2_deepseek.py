"""H2: DeepSeek V3.2 + full Phase-3 5-action prompt (15× cheaper than Sonnet).

DeepSeek's JSON output is less reliable than Anthropic on multi-turn, but our
single-turn cluster classification should be safe. The harness tracks
parse_failure_rate as a secondary metric specifically to validate this.

Note: OpenRouter routes "deepseek/deepseek-chat" to the latest V3.2 weights as
of 2026-04 (verified in PRICING table — see _common.PRICING).
"""

from __future__ import annotations

from typing import Any

from brainai_core.adapters.openrouter import OpenRouterAdapter

from experiments.b2_consolidation.approaches._common import (
    DEEPSEEK_MODEL,
    build_5action_prompt,
    chat_call,
    normalize_action,
    normalize_target_index,
    parse_json_response,
)
from experiments.b2_consolidation.registry import LABELS, Prediction, register


@register("h2_deepseek", "DeepSeek V3.2 + 5-action prompt (15x cheaper)")
async def classify(case: dict[str, Any], openrouter: OpenRouterAdapter) -> Prediction:
    prompt, n_facts = build_5action_prompt(case, top_n=15)
    try:
        text, cost, _, _, latency = await chat_call(
            openrouter, DEEPSEEK_MODEL, prompt, max_tokens=400, temperature=0.0,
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
