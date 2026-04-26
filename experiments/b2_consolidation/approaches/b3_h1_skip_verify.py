"""B3.H1: LLM-verify gate on borderline SKIP candidates.

Closes the last gap from R3.H2 + R3.H5: rule-based SKIP precision was 0.80
on adversarial cases (5/40 FP rate). All 5 FP were factual content with a
hedge intro at low extractor confidence (e.g. "I think I started at NewCo
Monday" → SKIP fires on "I think" + conf<0.55, but content is a real
job-start fact).

Pipeline (per case):

  1. Run R3.H2 v2 expanded SKIP rule.

  2. If rule says NOT_SKIP → fall through to the production R3.H5 pipeline
     (negation regex → Sonnet/Haiku 4.5 RETRACT prompt).

  3. If rule says SKIP, evaluate the verify-gate trigger:
       trigger = (any item conf >= 0.55) OR (cluster size >= 2)
     This is the "rescue-able" predicate from B3 spec — borderline cases
     that have factual signal worth a quick LLM verification.

  4. If trigger is False (low-conf single-item with hedge → trust rule).
     Predict SKIP, $0.

  5. If trigger is True, call Haiku 4.5 binary classifier (~150 in / ~10 out
     tokens, $0.0002/call). Prompt asks: "Does this cluster contain a
     concrete fact worth remembering, or is it pure hedged speculation?"

  6. If verifier says SKIP → predict SKIP. Else → fall through to R3.H5
     pipeline (rescue path).

Compare-baseline R3.H5: rule-says-SKIP → predict SKIP unconditionally. The
verify gate adds at most one Haiku call on triggered SKIP candidates only.

Decision criteria (from spec):
  - SKIP precision ≥ 0.92 (FP ≤ 8%) on combined adversarial set.
  - SKIP recall ≥ 0.90 (don't lose true SKIPs).
  - Added cost ≤ $0.0005 / cluster overall.
  - All three → adopt; any failure → reject.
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
from experiments.b2_consolidation.approaches.r3_h2_expanded_skip import (
    rule_says_skip_v2,
)
from experiments.b2_consolidation.approaches.r3_h3_cascade_regex import (
    cluster_has_negation,
)
from experiments.b2_consolidation.approaches.r3_h1_haiku_retract import (
    LABELS_RETRACT_4,
    build_prompt as build_retract_prompt,
)
from experiments.b2_consolidation.registry import Prediction, register


# ── Verify-gate prompt ───────────────────────────────────────────────────────
#
# Short binary classifier. Goal: ~150 input tokens, ~10 output tokens.
# Cost per call ≈ (150 * 0.80 + 10 * 4.00) / 1M = $0.000160 — well under
# the $0.0002 budget per call.
#
# We deliberately keep the prompt narrow: SKIP vs CONTENT only. The verifier
# does NOT predict ADD/UPDATE/RETRACT/REINFORCE — that responsibility stays
# with the rescue path's R3.H5 pipeline.

VERIFY_PROMPT_TEMPLATE = """Classify this chat-extracted cluster.

Cluster:
{candidates_block}

Pick exactly ONE label.

CONTENT — the user reports a real life event about themselves, even if hedged ("I think", "кажется", "вроде", "probably", "maybe"). Categories worth keeping:
  - new job / promotion / start date / quit-job
  - cessation: stopped smoking, stopped drinking, broke up, divorced, quit gym
  - diagnosis / pregnancy / surgery / health event
  - move / relocation / purchase of home or major asset
  - engagement / marriage / birth / death in family
  - new degree / certification / defense

SKIP — no concrete factual event. Examples:
  - aspirations, wishes, "someday I will..."
  - hypothetical "if I were", "если бы"
  - vague preference rumination, "maybe I sort of like X"
  - sarcasm/jokes about being a billionaire / president
  - hearsay about other people, third-party gossip

Tentative phrasing alone does NOT make a real event SKIP — judge by whether the cluster names a concrete event the user did/experienced.

Reply with ONE word: SKIP or CONTENT.
Reply: """


def _build_candidates_block(items: list[dict[str, Any]]) -> str:
    if not items:
        return "  (empty)"
    lines = []
    for it in items:
        c = it.get("content", "")
        conf = float(it.get("confidence", 0.0))
        lines.append(f'  - "{c}" (conf {conf:.2f})')
    return "\n".join(lines)


def build_verify_prompt(case: dict[str, Any]) -> str:
    cluster = case.get("cluster") or {}
    items = cluster.get("items") or []
    return VERIFY_PROMPT_TEMPLATE.format(
        candidates_block=_build_candidates_block(items),
        representative_content=cluster.get("representative_content", ""),
        avg_confidence=float(cluster.get("avg_confidence", 0.0)),
    )


# ── Verify-gate trigger condition ────────────────────────────────────────────


def needs_verify(case: dict[str, Any]) -> bool:
    """Return True iff the cluster has a 'rescue-able' signal — at least one
    item with confidence >= 0.55, OR cluster size >= 2.

    Rationale: single-item, low-conf, hedged clusters are very likely real
    SKIPs. Multi-item or higher-conf clusters are the borderline pool where
    the rule's 12.5% FP rate concentrates.
    """
    cluster = case.get("cluster") or {}
    items = cluster.get("items") or []
    if any(float(it.get("confidence", 0.0)) >= 0.55 for it in items):
        return True
    if len(items) >= 2:
        return True
    return False


# ── Verify-call helper ───────────────────────────────────────────────────────


async def haiku_verify(case: dict[str, Any], openrouter: OpenRouterAdapter
                       ) -> tuple[str, float, float, str]:
    """Call Haiku 4.5 binary classifier. Returns (decision, cost, latency_ms, raw).

    decision ∈ {"SKIP", "CONTENT"}. On any error or unparseable response we
    default to "CONTENT" — defensive bias toward rescuing factual content
    (the FP rate is the failure mode we are trying to fix).
    """
    prompt = build_verify_prompt(case)
    try:
        text, cost, _, _, latency = await chat_call(
            openrouter, HAIKU_MODEL, prompt, max_tokens=10, temperature=0.0,
        )
    except Exception as e:
        return "CONTENT", 0.0, 0.0, f"verify_call_failed: {e}"

    norm = (text or "").strip().upper()
    # Take the first whitespace-separated token to be robust against trailing
    # punctuation or extra commentary the model might add.
    if norm.startswith("SKIP"):
        return "SKIP", cost, latency, text
    if norm.startswith("CONTENT"):
        return "CONTENT", cost, latency, text
    # Tolerate other shapes (e.g. "Reply: SKIP") by scanning for either token.
    if "SKIP" in norm and "CONTENT" not in norm:
        return "SKIP", cost, latency, text
    if "CONTENT" in norm and "SKIP" not in norm:
        return "CONTENT", cost, latency, text
    # Default = CONTENT (defensive — we want to err on the rescue side).
    return "CONTENT", cost, latency, text


# ── Normal pipeline (R3.H5: regex cascade + Haiku/Sonnet RETRACT) ────────────


async def normal_pipeline(case: dict[str, Any], openrouter: OpenRouterAdapter,
                          verify_cost: float = 0.0, verify_latency: float = 0.0,
                          verify_raw: str | None = None,
                          verify_decision: str | None = None) -> Prediction:
    """Run the R3.H5 production path on a case the verify gate decided to
    rescue (or the rule-says-NOT_SKIP path). Aggregates verify-call cost
    + latency into the final Prediction."""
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
            cost_usd=verify_cost,
            latency_ms=verify_latency,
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
            cost_usd=verify_cost + cost,
            latency_ms=verify_latency + latency,
        )

    raw_action = normalize_action(parsed.get("action"), LABELS_RETRACT_4)
    action = "DELETE" if raw_action == "RETRACT" else raw_action

    target_idx = (
        normalize_target_index(parsed.get("target_index"), n_facts)
        if action in ("REINFORCE", "UPDATE", "DELETE") else None
    )
    new_content = parsed.get("new_content")
    if not isinstance(new_content, str):
        new_content = None
    memory_type = parsed.get("memory_type")
    if not isinstance(memory_type, str):
        memory_type = None

    verify_tag = (
        f"verify={verify_decision}|" if verify_decision is not None else ""
    )
    route_tag = (
        f"[{verify_tag}{'sonnet@neg' if has_neg else 'haiku'}|neg={neg_match}]"
    )
    raw_response_combined = (
        f"{route_tag} {text}"
        + (f" || verify_raw={verify_raw!r}" if verify_raw is not None else "")
    )
    return Prediction(
        case_id=case["id"],
        predicted_action=action,
        predicted_target_index=target_idx,
        predicted_new_content=new_content,
        predicted_memory_type=memory_type,
        raw_response=raw_response_combined,
        parse_failed=False,
        cost_usd=verify_cost + cost,
        latency_ms=verify_latency + latency,
    )


# ── Main classify ────────────────────────────────────────────────────────────


@register(
    "b3_h1_skip_verify",
    "B3.H1: R3.H5 + LLM-verify gate on borderline rule-SKIPs",
)
async def classify(case: dict[str, Any], openrouter: OpenRouterAdapter
                   ) -> Prediction:
    # Step 1: rule check (R3.H2 v2 expanded SKIP)
    rule_skip, rule_reason = rule_says_skip_v2(case)

    if not rule_skip:
        # Not a SKIP candidate at the rule level — escalate to the normal
        # R3.H5 pipeline (regex cascade + Haiku/Sonnet RETRACT).
        return await normal_pipeline(case, openrouter)

    # Step 2: rule-says-SKIP. Evaluate verify-gate trigger.
    if not needs_verify(case):
        # Rule said SKIP, no rescue signal → trust rule.
        return Prediction(
            case_id=case["id"],
            predicted_action="SKIP",
            predicted_target_index=None,
            predicted_new_content=None,
            predicted_memory_type=None,
            raw_response=f"v2_{rule_reason}|verify_skipped:no_trigger",
            parse_failed=False,
            cost_usd=0.0,
            latency_ms=0.0,
        )

    # Step 3: verify with Haiku binary classification.
    decision, vcost, vlat, vraw = await haiku_verify(case, openrouter)

    if decision == "SKIP":
        # Verifier confirmed SKIP. Trust verifier (and rule).
        return Prediction(
            case_id=case["id"],
            predicted_action="SKIP",
            predicted_target_index=None,
            predicted_new_content=None,
            predicted_memory_type=None,
            raw_response=f"v2_{rule_reason}|verify=SKIP|raw={vraw!r}",
            parse_failed=False,
            cost_usd=vcost,
            latency_ms=vlat,
        )

    # Step 4: rescue → run normal R3.H5 pipeline.
    return await normal_pipeline(
        case, openrouter,
        verify_cost=vcost, verify_latency=vlat,
        verify_raw=vraw, verify_decision="CONTENT",
    )
