"""R3.H5: combined "best pipeline" candidate.

Pipeline (per case):
  1. Expanded SKIP rule (R3.H2): strong-hedge OR (low conf + soft hedge) → SKIP.
  2. Negation regex (R3.H3) on cluster.representative_content + items →
     route to Sonnet 4.5 (RETRACT prompt). Else Haiku 4.5 (RETRACT prompt).
  3. RETRACT → DELETE mapping for evaluation.

This combines: best rule-SKIP coverage + cheap-default LLM with Sonnet
escalation only on negation cues.

Expected metrics on dataset.jsonl (estimated, will run to confirm):
  - macro_f1 ≥ 0.85 (matches R3.H3)
  - cost_per_cluster ~ $0.0014 (between R3.H1 $0.0011 and R3.H3 $0.0016)
  - SKIP recall: 1.000 (in-distribution)

Caveat: the v2 SKIP rule has FP rate ~25% on adversarial cases (R3.H2 result),
so for production we may want to relax it (per-case). Tested as-is here.
"""

from __future__ import annotations

from typing import Any

from brainai_core.adapters.openrouter import OpenRouterAdapter

from experiments.b2_consolidation.approaches._common import (
    HAIKU_MODEL,
    SONNET_MODEL,
    chat_call,
    normalize_action,
    normalize_target_index,
    parse_json_response,
)
from experiments.b2_consolidation.approaches.r3_h2_expanded_skip import rule_says_skip_v2
from experiments.b2_consolidation.approaches.r3_h3_cascade_regex import cluster_has_negation
from experiments.b2_consolidation.approaches.r3_h1_haiku_retract import (
    LABELS_RETRACT_4,
    build_prompt as build_retract_prompt,
)
from experiments.b2_consolidation.registry import Prediction, register


@register(
    "r3_h5_combined",
    "R3.H5: expanded-SKIP + negation-regex cascade (Sonnet on neg, Haiku else, RETRACT)",
)
async def classify(case: dict[str, Any], openrouter: OpenRouterAdapter) -> Prediction:
    # Step 1: expanded SKIP rule (free)
    skip, reason = rule_says_skip_v2(case)
    if skip:
        return Prediction(
            case_id=case["id"],
            predicted_action="SKIP",
            predicted_target_index=None,
            predicted_new_content=None,
            predicted_memory_type=None,
            raw_response=f"v2_{reason}",
            parse_failed=False,
            cost_usd=0.0,
            latency_ms=0.0,
        )

    # Step 2: negation regex → choose model
    has_neg, neg_match = cluster_has_negation(case)
    target_model = SONNET_MODEL if has_neg else HAIKU_MODEL

    prompt, n_facts = build_retract_prompt(case, top_n=15)
    try:
        text, cost, _, _, latency = await chat_call(
            openrouter, target_model, prompt, max_tokens=400, temperature=0.0,
        )
    except Exception as e:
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
            error=f"chat_call_failed[{target_model}]: {e}",
        )

    parsed, parse_failed = parse_json_response(text)
    if parse_failed or parsed is None:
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

    raw_action = normalize_action(parsed.get("action"), LABELS_RETRACT_4)
    action = "DELETE" if raw_action == "RETRACT" else raw_action

    target_idx = normalize_target_index(parsed.get("target_index"), n_facts) \
        if action in ("REINFORCE", "UPDATE", "DELETE") else None
    new_content = parsed.get("new_content")
    if not isinstance(new_content, str):
        new_content = None
    memory_type = parsed.get("memory_type")
    if not isinstance(memory_type, str):
        memory_type = None

    route_tag = f"[{'sonnet@neg' if has_neg else 'haiku'}|neg={neg_match}]"
    return Prediction(
        case_id=case["id"],
        predicted_action=action,
        predicted_target_index=target_idx,
        predicted_new_content=new_content,
        predicted_memory_type=memory_type,
        raw_response=f"{route_tag} {text}",
        parse_failed=False,
        cost_usd=cost,
        latency_ms=latency,
    )
