"""R2.H3: Haiku 4-action with Sonnet escalation cascade.

Pipeline (per case):
  1. Rule-based SKIP pre-filter (same as R1 H3) — short-circuit if matches.
  2. Haiku 4.5 with the 4-action prompt (R1 H3 winner). Includes a
     'self_confidence' field in the requested JSON output (0..1).
  3. If self_confidence < ESCALATE_THRESHOLD, retry the same case with
     Sonnet 4.5 using the 4-action prompt. Sonnet's answer overrides.

Two threshold variants are exposed:
  r2_h3_escalation_05  → escalate when conf < 0.5
  r2_h3_escalation_07  → escalate when conf < 0.7

Each variant is registered as its own classify() so the harness can run
both side-by-side and compare cost/quality on the same dataset.

Cost model (per case):
  - Rule SKIP match (~20% of cases, R1 number): $0
  - Haiku-only (Haiku self_conf >= threshold): ~$0.0014 (R1 H3 cost)
  - Escalated (Haiku + Sonnet): ~$0.0014 + ~$0.005 = ~$0.0064
The cascade pays off only when escalation rate is low (<10%) AND escalation
flips a real Haiku error.
"""

from __future__ import annotations

from typing import Any

from brainai_core.adapters.openrouter import OpenRouterAdapter

from experiments.b2_consolidation.approaches._common import (
    HAIKU_MODEL,
    SONNET_MODEL,
    PHASE3_4ACTION_PROMPT_TEMPLATE,
    build_existing_facts_block,
    build_cluster_block,
    chat_call,
    normalize_action,
    normalize_target_index,
    parse_json_response,
)
from experiments.b2_consolidation.approaches.h3_rule_skip_4action import rule_says_skip
from experiments.b2_consolidation.registry import Prediction, register


LABELS_4 = ["ADD", "REINFORCE", "UPDATE", "DELETE"]


# Same 4-action prompt as R1 H3 but augmented to ask for self_confidence.
# Caller can still parse the original fields plus self_confidence.
PROMPT_4ACTION_WITH_CONF = """You are consolidating chat-extracted memory candidates into long-term memory for a user. Decide ONE action for the entire candidate cluster.

This cluster has already been verified by a rule-based pre-filter as worth storing (confidence high enough, not over-hedged). You only need to choose AMONG REINFORCE / ADD / UPDATE / DELETE.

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
  DELETE    - cancels existing memory #N (the old fact was wrong or was retracted, no replacement)

RULES (READ CAREFULLY):
  1. People can have parallel jobs, projects, hobbies, relationships - do NOT use UPDATE just because the cluster mentions a different one. Only UPDATE if the cluster explicitly says the old one ended ("уволился", "left", "stopped", "больше не").
  2. Temporal cues - "now", "currently", "started", "стал", "теперь" - typically signal UPDATE *if* a clear predecessor exists in USER PROFILE.
  3. Negation cues - "больше не", "перестал", "stopped", "не работаю" - typically signal DELETE.
  4. If REINFORCE: target #N must be the closest semantic match in USER PROFILE. If no good match exists, prefer ADD over a low-confidence REINFORCE.
  5. If ADD: do NOT include any reference to existing facts in new_content. New_content must be a single self-contained third-person phrase about the user.
  6. The cluster's memory_type is {cluster_memory_type} - but you may override in your output if the candidates clearly fit a different type.

In addition to the action, output your *self_confidence* in [0..1] reflecting how sure you are. Use < 0.7 if the cluster is ambiguous (e.g. could be UPDATE or DELETE, target_index unclear, ADD vs REINFORCE borderline). Use >= 0.85 only when the answer is unambiguous.

Output ONLY this JSON object (no preamble, no markdown fence):
{{
  "action": "REINFORCE|ADD|UPDATE|DELETE",
  "target_index": <integer 1..{n} for REINFORCE/UPDATE/DELETE; null for ADD>,
  "new_content": "<short third-person phrase, <= 200 chars; null for REINFORCE/DELETE>",
  "memory_type": "<episodic|semantic|procedural|strategy|guardrail|prospective; null for REINFORCE/DELETE>",
  "self_confidence": <float 0..1>,
  "reasoning": "<1 short sentence>"
}}"""


def _build_prompt_with_conf(case: dict[str, Any], top_n: int = 15) -> tuple[str, int]:
    cluster = case.get("cluster", {})
    existing = case.get("existing_facts", [])[:top_n]
    n_facts = len(existing)
    items = cluster.get("items", [])
    return PROMPT_4ACTION_WITH_CONF.format(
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


def _parse_action_response(text: str, n_facts: int) -> tuple[dict | None, str | None, int | None, str | None, str | None, float | None, bool]:
    """Parse a 4-action response that may include self_confidence.

    Returns (parsed, action, target_idx, new_content, memory_type, self_confidence, parse_failed)
    """
    parsed, parse_failed = parse_json_response(text)
    if parse_failed or parsed is None:
        return None, None, None, None, None, None, True
    action = normalize_action(parsed.get("action"), LABELS_4)
    target_idx = normalize_target_index(parsed.get("target_index"), n_facts) \
        if action in ("REINFORCE", "UPDATE", "DELETE") else None
    new_content = parsed.get("new_content")
    if not isinstance(new_content, str):
        new_content = None
    memory_type = parsed.get("memory_type")
    if not isinstance(memory_type, str):
        memory_type = None
    raw_conf = parsed.get("self_confidence")
    try:
        self_confidence = float(raw_conf) if raw_conf is not None else None
    except Exception:
        self_confidence = None
    return parsed, action, target_idx, new_content, memory_type, self_confidence, False


async def _classify_with_threshold(
    case: dict[str, Any],
    openrouter: OpenRouterAdapter,
    threshold: float,
) -> Prediction:
    """Run the cascade with a configurable escalation threshold."""

    # Step 1: rule-based SKIP pre-filter (free)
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
            cost_usd=0.0,
            latency_ms=0.0,
        )

    # Step 2: Haiku 4-action with self_confidence
    prompt, n_facts = _build_prompt_with_conf(case, top_n=15)
    try:
        text, cost, _, _, latency = await chat_call(
            openrouter, HAIKU_MODEL, prompt, max_tokens=400, temperature=0.0,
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
            error=f"haiku_failed: {e}",
        )

    parsed, action, target_idx, new_content, memory_type, self_conf, parse_failed = \
        _parse_action_response(text, n_facts)

    # Treat parse failure as low-confidence → also escalate
    needs_escalation = parse_failed or (self_conf is None) or (self_conf < threshold)

    if not needs_escalation:
        return Prediction(
            case_id=case["id"],
            predicted_action=action or "ADD",
            predicted_target_index=target_idx,
            predicted_new_content=new_content,
            predicted_memory_type=memory_type,
            raw_response=f"haiku@{self_conf:.2f}: {text}",
            parse_failed=False,
            cost_usd=cost,
            latency_ms=latency,
        )

    # Step 3: escalate to Sonnet (4-action, no self_conf needed)
    sonnet_prompt = PHASE3_4ACTION_PROMPT_TEMPLATE.format(
        n=n_facts,
        existing_facts_block=build_existing_facts_block(case.get("existing_facts", [])[:15], top_n=15),
        m=len(case.get("cluster", {}).get("items", [])),
        candidates_block=build_cluster_block(case.get("cluster", {})),
        representative_content=case.get("cluster", {}).get("representative_content", ""),
        cluster_memory_type=case.get("cluster", {}).get("memory_type", "semantic"),
        avg_confidence=float(case.get("cluster", {}).get("avg_confidence", 0.0)),
        max_reinforcement=int(case.get("cluster", {}).get("max_reinforcement", 0)),
        total_emotional_weight=float(case.get("cluster", {}).get("total_emotional_weight", 0.0)),
        any_correction=bool(case.get("cluster", {}).get("any_correction", False)),
    )

    try:
        sonnet_text, sonnet_cost, _, _, sonnet_latency = await chat_call(
            openrouter, SONNET_MODEL, sonnet_prompt, max_tokens=400, temperature=0.0,
        )
    except Exception as e:
        # Sonnet failure → fall back to Haiku's answer (or ADD if that also failed)
        return Prediction(
            case_id=case["id"],
            predicted_action=action or "ADD",
            predicted_target_index=target_idx,
            predicted_new_content=new_content,
            predicted_memory_type=memory_type,
            raw_response=f"haiku@{self_conf}: {text}\n[sonnet_failed: {e}]",
            parse_failed=parse_failed,
            cost_usd=cost,
            latency_ms=latency,
            error=f"sonnet_failed: {e}",
        )

    s_parsed, s_parse_failed = parse_json_response(sonnet_text)
    if s_parse_failed or s_parsed is None:
        # Sonnet output unparseable → keep Haiku answer
        return Prediction(
            case_id=case["id"],
            predicted_action=action or "ADD",
            predicted_target_index=target_idx,
            predicted_new_content=new_content,
            predicted_memory_type=memory_type,
            raw_response=f"haiku@{self_conf}: {text}\n[sonnet_unparseable: {sonnet_text[:200]}]",
            parse_failed=parse_failed,
            cost_usd=cost + sonnet_cost,
            latency_ms=latency + sonnet_latency,
        )

    s_action = normalize_action(s_parsed.get("action"), LABELS_4)
    s_target = normalize_target_index(s_parsed.get("target_index"), n_facts) \
        if s_action in ("REINFORCE", "UPDATE", "DELETE") else None
    s_content = s_parsed.get("new_content")
    if not isinstance(s_content, str):
        s_content = None
    s_mt = s_parsed.get("memory_type")
    if not isinstance(s_mt, str):
        s_mt = None

    return Prediction(
        case_id=case["id"],
        predicted_action=s_action,
        predicted_target_index=s_target,
        predicted_new_content=s_content,
        predicted_memory_type=s_mt,
        raw_response=f"haiku@{self_conf}->sonnet: {sonnet_text}",
        parse_failed=False,
        cost_usd=cost + sonnet_cost,
        latency_ms=latency + sonnet_latency,
    )


@register("r2_h3_escalation_05",
          "R2.H3: Haiku 4-action → Sonnet escalate when self_conf<0.5")
async def classify_05(case: dict[str, Any], openrouter: OpenRouterAdapter) -> Prediction:
    return await _classify_with_threshold(case, openrouter, threshold=0.5)


@register("r2_h3_escalation_07",
          "R2.H3: Haiku 4-action → Sonnet escalate when self_conf<0.7")
async def classify_07(case: dict[str, Any], openrouter: OpenRouterAdapter) -> Prediction:
    return await _classify_with_threshold(case, openrouter, threshold=0.7)
