"""H3: rule-based SKIP pre-filter + Haiku 4-action prompt.

Rule-based SKIP detector (HYPOTHESES.md §H3):
    avg_confidence < 0.5
    OR (any item is hedged AND total_emotional_weight < 0.2)

If the rule says SKIP, no LLM call is made (cost_usd = 0). Otherwise, the
cluster is classified by Haiku using the 4-action prompt (REINFORCE / ADD /
UPDATE / DELETE) — SKIP is no longer a valid output.

The hypothesis is that:
- The rule covers >= 30% of all cases (cost saving via avoided LLM calls).
- 4-action LLM is more accurate than 5-action because the model never has to
  make the "is this worth storing?" judgement.
"""

from __future__ import annotations

from typing import Any

from brainai_core.adapters.openrouter import OpenRouterAdapter

from experiments.b2_consolidation.approaches._common import (
    HAIKU_MODEL,
    build_4action_prompt,
    chat_call,
    is_hedged,
    normalize_action,
    normalize_target_index,
    parse_json_response,
)
from experiments.b2_consolidation.registry import Prediction, register


# 4-action label set (no SKIP)
LABELS_4 = ["ADD", "REINFORCE", "UPDATE", "DELETE"]


def rule_says_skip(case: dict[str, Any]) -> tuple[bool, str]:
    """Return (should_skip, reason). The reason is logged in raw_response."""
    cluster = case.get("cluster") or {}
    avg_conf = float(cluster.get("avg_confidence") or 0.0)
    if avg_conf < 0.5:
        return True, f"rule:avg_confidence={avg_conf:.2f}<0.5"

    emot = float(cluster.get("total_emotional_weight") or 0.0)
    items = cluster.get("items") or []
    any_hedged = any(is_hedged(str(it.get("content") or "")) for it in items)
    if any_hedged and emot < 0.2:
        return True, f"rule:hedged+emotional_weight={emot:.2f}<0.2"

    return False, ""


@register("h3_rule_skip_4action", "Rule-based SKIP pre-filter + Haiku 4-action prompt")
async def classify(case: dict[str, Any], openrouter: OpenRouterAdapter) -> Prediction:
    skip, reason = rule_says_skip(case)
    if skip:
        return Prediction(
            case_id=case["id"],
            predicted_action="SKIP",
            predicted_target_index=None,
            predicted_new_content=None,
            predicted_memory_type=None,
            raw_response=reason,
            parse_failed=False,
            cost_usd=0.0,  # no LLM call
            latency_ms=0.0,
        )

    prompt, n_facts = build_4action_prompt(case, top_n=15)
    try:
        text, cost, _, _, latency = await chat_call(
            openrouter, HAIKU_MODEL, prompt, max_tokens=400, temperature=0.0,
        )
    except Exception as e:
        # Hard failure → fall back to ADD (preserves recall on borderline).
        return Prediction(
            case_id=case["id"],
            predicted_action="ADD",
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
        # Parse failure: pick ADD as the safest default for the 4-action set.
        return Prediction(
            case_id=case["id"],
            predicted_action="ADD",
            predicted_target_index=None,
            predicted_new_content=None,
            predicted_memory_type=None,
            raw_response=text,
            parse_failed=True,
            cost_usd=cost,
            latency_ms=latency,
        )

    action = normalize_action(parsed.get("action"), LABELS_4)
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
