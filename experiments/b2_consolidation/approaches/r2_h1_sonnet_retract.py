"""R2.H1: Sonnet 4.5 + 5-action prompt with DELETE renamed to RETRACT.

Hypothesis: the systematic DELETE→UPDATE confusion in Round 1 is a vocabulary
issue, not a prompt-clarity or semantic-blur issue. If we rename DELETE →
RETRACT (preserving the same definition), Sonnet's delete_recall should rise
materially. If the rename does NOT move the metric, vocabulary is exonerated
and the cause is either (a) prompt clarity (needs more examples) or (b)
semantic blur (cessation truly is an UPDATE in user-helpful semantics).

Sonnet 4.5 is chosen because in R1 it was the *only* model with delete_recall
> 0 (0.10) — the most willing to pick the action. If renaming alone fixes
that model, it's a strong vocab signal. If renaming doesn't help even Sonnet,
the issue lives elsewhere.

Same 100-case dataset as R1. Compared head-to-head against R1 H0 numbers.
"""

from __future__ import annotations

from typing import Any

from brainai_core.adapters.openrouter import OpenRouterAdapter

from experiments.b2_consolidation.approaches._common import (
    SONNET_MODEL,
    build_existing_facts_block,
    build_cluster_block,
    chat_call,
    normalize_action,
    normalize_target_index,
    parse_json_response,
)
from experiments.b2_consolidation.registry import Prediction, register


# Vocabulary rename: DELETE → RETRACT in both the action enum and the rules.
# Only the *label* changes — definition is identical to the R1 prompt.
PHASE3_5ACTION_RETRACT_TEMPLATE = """You are consolidating chat-extracted memory candidates into long-term memory for a user. Decide ONE action for the entire candidate cluster.

USER PROFILE — top {n} existing memories about this user that may be relevant (numbered):
{existing_facts_block}

CANDIDATE CLUSTER — {m} similar L2 items extracted from recent chat (the cluster is one fact rephrased multiple times):
{candidates_block}

CLUSTER STATS:
  representative_text: {representative_content}
  memory_type:         {cluster_memory_type}
  avg_confidence:      {avg_confidence:.2f}
  max_reinforcement:   {max_reinforcement}
  total_emotional:     {total_emotional_weight:.2f}
  any_correction:      {any_correction}

For this cluster, decide ONE of these actions:
  REINFORCE - same fact as existing memory #N (confirms an already-known fact)
  ADD       - new fact that does not overlap any existing memory
  UPDATE    - supersedes existing memory #N (the old fact stops being true; new fact takes its place)
  RETRACT   - cancels existing memory #N (the old fact was wrong, retracted, ended, or no longer true; no replacement)
  SKIP      - too low quality / hedged / not worth long-term storage

RULES (READ CAREFULLY):
  1. People can have parallel jobs, projects, hobbies, relationships - do NOT use UPDATE just because the cluster mentions a different one. Only UPDATE if the cluster explicitly says the old one ended ("уволился", "left", "stopped", "больше не").
  2. Temporal cues - "now", "currently", "started", "стал", "теперь" - typically signal UPDATE *if* a clear predecessor exists in USER PROFILE.
  3. End-of-state cues - "больше не", "перестал", "stopped", "не работаю", "закончил", "уволился", "расстался" - typically signal RETRACT (the existing fact is no longer true and there is no clear replacement).
  4. Hedged statements - "I think", "maybe", "might", "наверное" - should usually be SKIP.
  5. If REINFORCE: target #N must be the closest semantic match in USER PROFILE. If no good match exists, prefer ADD over a low-confidence REINFORCE.
  6. If ADD: do NOT include any reference to existing facts in new_content. New_content must be a single self-contained third-person phrase about the user.
  7. The cluster's memory_type is {cluster_memory_type} - but you may override in your output if the candidates clearly fit a different type.

Output ONLY this JSON object (no preamble, no markdown fence):
{{
  "action": "REINFORCE|ADD|UPDATE|RETRACT|SKIP",
  "target_index": <integer 1..{n} for REINFORCE/UPDATE/RETRACT; null for ADD/SKIP>,
  "new_content": "<short third-person phrase, <= 200 chars; null for REINFORCE/RETRACT/SKIP>",
  "memory_type": "<episodic|semantic|procedural|strategy|guardrail|prospective; null for REINFORCE/RETRACT/SKIP>",
  "reasoning": "<1 short sentence>"
}}"""


# 5-action labels with renamed DELETE
LABELS_RETRACT = ["ADD", "REINFORCE", "UPDATE", "RETRACT", "SKIP"]


def build_retract_prompt(case: dict[str, Any], top_n: int = 15) -> tuple[str, int]:
    cluster = case.get("cluster", {})
    existing = case.get("existing_facts", [])[:top_n]
    n_facts = len(existing)
    items = cluster.get("items", [])
    return PHASE3_5ACTION_RETRACT_TEMPLATE.format(
        n=n_facts,
        existing_facts_block=build_existing_facts_block(existing, top_n=top_n),
        m=len(items),
        candidates_block=build_cluster_block(cluster),
        representative_content=cluster.get("representative_content", ""),
        cluster_memory_type=cluster.get("memory_type", "semantic"),
        avg_confidence=float(cluster.get("avg_confidence", 0.0)),
        max_reinforcement=int(cluster.get("max_reinforcement", 0)),
        total_emotional_weight=float(cluster.get("total_emotional_weight", 0.0)),
        any_correction=bool(cluster.get("any_correction", False)),
    ), n_facts


@register("r2_h1_sonnet_retract", "R2.H1: Sonnet 4.5 + DELETE→RETRACT rename")
async def classify(case: dict[str, Any], openrouter: OpenRouterAdapter) -> Prediction:
    prompt, n_facts = build_retract_prompt(case, top_n=15)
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

    raw_action = normalize_action(parsed.get("action"), LABELS_RETRACT)
    # Map RETRACT → DELETE for evaluation against the gold-labelled dataset
    # (gold uses the original DELETE label). This isolates the *vocabulary*
    # change as the only difference vs R1 H0.
    action = "DELETE" if raw_action == "RETRACT" else raw_action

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
