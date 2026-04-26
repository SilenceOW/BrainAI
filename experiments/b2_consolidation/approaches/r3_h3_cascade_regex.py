"""R3.H3: external-trigger cascade.

Pipeline (per case):
  1. Rule-based SKIP pre-filter (R1 logic) → SKIP (cost 0).
  2. Otherwise, scan cluster.representative_content + each item.content for a
     negation/cessation regex. If matched → escalate the case to Sonnet 4.5
     (RETRACT prompt). If not matched → run Haiku 4.5 (RETRACT prompt).
  3. Output uses the same RETRACT→DELETE mapping as R3.H1 / R2.H1.

Why: R2.H3 (self-conf cascade) failed because Haiku is overconfident even on
DELETE cases. An *external* deterministic trigger on negation cues bypasses
the model's self-assessment.

Estimated cost (with R1 distribution: 10 DELETE cases out of 80 LLM-routed):
  - Rule SKIP: ~20 cases × $0 = $0
  - Negation-triggered Sonnet: ~10 cases × $0.005 = $0.05
  - Haiku for the rest: ~70 cases × $0.0014 = $0.10
  - Total ≈ $0.15
The point of this cascade is to fix delete_recall at Sonnet quality without
paying Sonnet for everything. If regex_trigger_rate stays around 10-15% and
flips the DELETE classification reliably, this is the cheapest pipeline that
hits ≥0.85 macro_f1 with ≥0.85 delete_recall.
"""

from __future__ import annotations

import re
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
from experiments.b2_consolidation.approaches.h3_rule_skip_4action import rule_says_skip
from experiments.b2_consolidation.approaches.r3_h1_haiku_retract import (
    PROMPT_4ACTION_RETRACT_TEMPLATE,
    LABELS_RETRACT_4,
    build_prompt as build_retract_prompt,
)
from experiments.b2_consolidation.registry import Prediction, register


# ── Negation/cessation cue regex ─────────────────────────────────────────────
#
# Matches patterns that almost always indicate "previously-true fact is
# no longer true":
#   - "перестал X" / "больше не X" / "уже не X"
#   - "no longer", "stopped", "quit", "ended", "abandoned", "terminated"
#   - "уволил(ся|и)" / "закрыл" / "удалил" / "разлюбил" / "расстался"
#   - "cancelled" / "broke up" / "разошлись" / "разлад"
#
# These are NOT signals for UPDATE — UPDATE patterns ("now at NewCo", "стал
# X") are excluded. We want only the cessation half.

NEGATION_CESSATION_PATTERNS = [
    # Russian
    r"\bпереста(л|ла|ли|ло|ть)\b",
    r"\bбольше не\b",
    r"\bуже не\b",
    r"\bне работа(ю|ет|ют|л|ла)\b",
    r"\bзакрыл(а)?\b",
    r"\bудалил(а)?\b",
    r"\bотписался\b",
    r"\bуволил(ся|ась|и)\b",
    r"\bотменил(а|и)\b",
    r"\bрасстал(ся|ась|ись)\b",
    r"\bразошл(ись|ас)\b",
    r"\bразлюбил(а)?\b",
    r"\bотказал(ся|ась|ись)\b",
    r"\bбросил(а|и)?\b",
    r"\bне (хожу|играю|занимаюсь|пью|курю|ем|читаю|изучаю)\b",
    # English
    r"\bno longer\b",
    r"\bstopped\b",
    r"\bquit\b",
    r"\bdisabled\b",
    r"\bcancelled\b",
    r"\babandoned\b",
    r"\bterminated\b",
    r"\bunsubscribed\b",
    r"\bbroke up\b",
    r"\bdivorced\b",
    r"\bgave up\b",
    r"\bdoesn't .* (anymore|any more)\b",
    r"\bI don't .* (anymore|any more)\b",
    r"\bnot (working|dating|using|playing) .* (anymore|any more)\b",
    r"\bretracted\b",
    r"\bI was wrong\b",
    r"\bnot true\b",
]
NEGATION_RE = re.compile("|".join(NEGATION_CESSATION_PATTERNS), re.IGNORECASE)


def cluster_has_negation(case: dict[str, Any]) -> tuple[bool, str]:
    """Return (matched, matched_text). Scan representative_content + every
    item.content. The first matching substring is returned for logging."""
    cluster = case.get("cluster") or {}
    rep = str(cluster.get("representative_content") or "")
    if rep:
        m = NEGATION_RE.search(rep)
        if m:
            return True, f"rep:{m.group(0)}"
    for it in cluster.get("items") or []:
        text = str(it.get("content") or "")
        m = NEGATION_RE.search(text)
        if m:
            return True, f"item:{m.group(0)}"
    return False, ""


# ── Cascade classify ─────────────────────────────────────────────────────────


@register(
    "r3_h3_cascade_regex",
    "R3.H3: rule-SKIP → negation-regex routes to Sonnet, else Haiku (RETRACT)",
)
async def classify(case: dict[str, Any], openrouter: OpenRouterAdapter) -> Prediction:
    # Step 1: rule SKIP pre-filter (free)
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

    # Step 2: external negation regex → Sonnet escalation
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

    # Tag the route into raw_response for analysis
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
