"""ActionClassifier — Stage 4 of the classifier sub-pipeline.

Routes between Haiku 4.5 (base) and Sonnet 4.5 (escalation) based on
the NegationCascadeRouter decision (Stage 3). Uses the 4-action RETRACT
prompt (no SKIP — that's Stage 1/2's job).

Validated by B2 R3.H5 + B3.H1:
  - macro_F1 = 0.914 in-dist, 0.875 holdout.
  - update_recall = 0.933 / 0.857.
  - delete_recall = 0.700 / 0.600 (delete = LLM RETRACT mapped at dispatch).
  - cost_per_cluster = $0.0016 in-dist, $0.0019 holdout.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any
from uuid import UUID

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.domain.types import (
    ActionDecision, Cluster, ConsolidationAction, Memory, MemoryType,
    SkipDecision,
)
from brainai_core.services.consolidation.skip_rule import ExpandedSkipRule
from brainai_core.services.consolidation.skip_verify import SkipVerifyGate
from brainai_core.services.consolidation.negation_regex import NegationCascadeRouter

BASE_MODEL = os.environ.get(
    "BRAINAI_CLASSIFIER_BASE_MODEL", "anthropic/claude-haiku-4.5",
)
ESCALATION_MODEL = os.environ.get(
    "BRAINAI_CLASSIFIER_ESCALATION_MODEL", "anthropic/claude-sonnet-4.5",
)


# 4-action RETRACT prompt — verbatim from
#   experiments/b2_consolidation/approaches/r3_h1_haiku_retract.py
# (same as _common.py::PHASE3_4ACTION_PROMPT_TEMPLATE with DELETE→RETRACT,
# which raised Sonnet del_recall +0.70 and Haiku del_recall +0.60 single-axis.)

PROMPT_TEMPLATE = """You are consolidating chat-extracted memory candidates into long-term memory for a user. Decide ONE action for the entire candidate cluster.

This cluster has already been verified by a rule-based pre-filter as worth storing (confidence high enough, not over-hedged). You only need to choose AMONG REINFORCE / ADD / UPDATE / RETRACT.

USER PROFILE — top {n} existing memories about this user that may be relevant (numbered):
{existing_facts_block}

CANDIDATE CLUSTER — {m} similar L2 items extracted from recent chat (the cluster is one fact rephrased multiple times):
{candidates_block}

CLUSTER STATS:
  representative_text: {representative_content}
  memory_type:         {memory_type}
  avg_confidence:      {avg_confidence:.2f}
  max_reinforcement:   {max_reinforcement}
  total_emotional:     {total_emotional_weight:.2f}
  any_correction:      {any_correction}

For this cluster, decide ONE of these actions:
  REINFORCE - same fact as existing memory #N (confirms an already-known fact)
  ADD       - new fact that does not overlap any existing memory
  UPDATE    - supersedes existing memory #N (the old fact stops being true; new fact takes its place)
  RETRACT   - cancels existing memory #N (the old fact was wrong, retracted, ended, or no longer true; no replacement)

RULES (READ CAREFULLY):
  1. People can have parallel jobs, projects, hobbies, relationships - do NOT use UPDATE just because the cluster mentions a different one. Only UPDATE if the cluster explicitly says the old one ended ("уволился", "left", "stopped", "больше не").
  2. Temporal cues - "now", "currently", "started", "стал", "теперь" - typically signal UPDATE *if* a clear predecessor exists in USER PROFILE.
  3. End-of-state cues - "больше не", "перестал", "stopped", "не работаю", "закончил", "уволился", "расстался" - typically signal RETRACT (the existing fact is no longer true and there is no clear replacement).
  4. If REINFORCE: target #N must be the closest semantic match in USER PROFILE. If no good match exists, prefer ADD over a low-confidence REINFORCE.
  5. If ADD: do NOT include any reference to existing facts in new_content. New_content must be a single self-contained third-person phrase about the user.
  6. The cluster's memory_type is {memory_type} - but you may override in your output if the candidates clearly fit a different type.

Output ONLY this JSON object (no preamble, no markdown fence):
{{"action": "REINFORCE|ADD|UPDATE|RETRACT", "target_index": <integer 1..{n} for REINFORCE/UPDATE/RETRACT; null for ADD>, "new_content": "<short third-person phrase, <= 200 chars; null for REINFORCE/RETRACT>", "memory_type": "<episodic|semantic|procedural|strategy|guardrail|prospective; null for REINFORCE/RETRACT>", "reasoning": "<1 short sentence>"}}"""


class ActionClassifier:
    """4-stage classifier sub-pipeline orchestrator (see spec §4.6).

    Stages:
      1. ExpandedSkipRule (regex)        → SKIP candidate or pass-through
      2. SkipVerifyGate (Haiku binary)   → confirm SKIP or rescue to CONTENT
      3. NegationCascadeRouter (regex)   → Sonnet escalation or Haiku base
      4. 4-action RETRACT LLM call       → ActionDecision

    Composed from the four stage services so the orchestrator can wire
    each independently for testing.
    """

    def __init__(self, openrouter: OpenRouterAdapter,
                 skip_rule: ExpandedSkipRule,
                 skip_verify: SkipVerifyGate,
                 negation_router: NegationCascadeRouter,
                 base_model: str = BASE_MODEL,
                 escalation_model: str = ESCALATION_MODEL):
        self.o = openrouter
        self.skip_rule = skip_rule
        self.skip_verify = skip_verify
        self.negation_router = negation_router
        self.base_model = base_model
        self.escalation_model = escalation_model

    def build_prompt(self, cluster: Cluster, existing_facts: list[Memory]) -> str:
        if existing_facts:
            existing_block = "\n".join(
                f"[{i+1}] ({m.memory_type.value}, "
                f"valid {self._fmt_dt(m.valid_at)}..{self._fmt_dt(m.invalid_at) or 'now'}, "
                f"conf {m.confidence:.2f}) {m.content}"
                for i, m in enumerate(existing_facts)
            )
        else:
            existing_block = "(none)"

        candidates_block = "\n".join(
            f"- {item.content!r} (conf {item.current_confidence:.2f}, reinforced {item.reinforcement_count}x)"
            for item in cluster.items
        )

        return PROMPT_TEMPLATE.format(
            n=len(existing_facts),
            m=len(cluster.items),
            existing_facts_block=existing_block,
            candidates_block=candidates_block,
            representative_content=cluster.representative_content,
            memory_type=cluster.memory_type.value,
            avg_confidence=cluster.avg_confidence,
            max_reinforcement=cluster.max_reinforcement,
            total_emotional_weight=cluster.total_emotional_weight,
            any_correction=cluster.any_correction,
        )

    @staticmethod
    def _fmt_dt(dt) -> str | None:
        if not dt:
            return None
        try:
            return dt.strftime("%Y-%m-%d")
        except Exception:
            return str(dt)[:10]

    # 4-action enum that the LLM is allowed to emit (no SKIP, no DELETE).
    _LLM_ACTIONS = {
        ConsolidationAction.REINFORCE,
        ConsolidationAction.ADD,
        ConsolidationAction.UPDATE,
        ConsolidationAction.RETRACT,
    }

    def parse_response(self, text: str, existing_facts: list[Memory]
                        ) -> ActionDecision | None:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return None
        try:
            data: dict[str, Any] = json.loads(m.group(0))
        except Exception:
            return None

        action_str = data.get("action")
        # Only the 4 LLM-emittable actions are valid here. SKIP from the
        # LLM is treated as a parse error (Stage 1/2 produce SKIP, not LLM).
        try:
            action = ConsolidationAction(action_str)
        except ValueError:
            return None
        if action not in self._LLM_ACTIONS:
            return None

        target_index = data.get("target_index")
        new_content = data.get("new_content")
        memory_type_str = data.get("memory_type")
        reasoning = str(data.get("reasoning") or "").strip()

        # target_index required for REINFORCE / UPDATE / RETRACT
        target_id: UUID | None = None
        if action in (ConsolidationAction.REINFORCE,
                      ConsolidationAction.UPDATE,
                      ConsolidationAction.RETRACT):
            if not isinstance(target_index, int):
                return None
            if target_index < 1 or target_index > len(existing_facts):
                return None
            target_id = existing_facts[target_index - 1].id

        # new_content required for ADD / UPDATE
        if action in (ConsolidationAction.ADD, ConsolidationAction.UPDATE):
            if not isinstance(new_content, str) or not new_content.strip():
                return None

        # memory_type if present
        memory_type: MemoryType | None = None
        if memory_type_str:
            try:
                memory_type = MemoryType(memory_type_str)
            except ValueError:
                return None
        if action in (ConsolidationAction.ADD, ConsolidationAction.UPDATE):
            if memory_type is None:
                return None

        return ActionDecision(
            action=action, target_id=target_id,
            new_content=new_content if new_content else None,
            memory_type=memory_type, reasoning=reasoning,
            raw_response=text,
            cascade_route="haiku",  # caller overrides for sonnet route
        )

    async def classify(self, cluster: Cluster, existing_facts: list[Memory]
                        ) -> tuple[ActionDecision, float]:
        """4-stage pipeline (see spec §4.6)."""
        # Stage 1: ExpandedSkipRule
        rule_skip, rule_reason = self.skip_rule.matches(cluster)

        if rule_skip:
            # Strong hedges are definitive SKIPs (hypothetical / aspirational
            # / sarcasm / hearsay) — bypass the verify gate to save the cost.
            # The verify gate is designed for soft-hedge / low-conf rescue.
            if "strong_hedge" in rule_reason:
                return ActionDecision(
                    action=ConsolidationAction.SKIP, target_id=None,
                    new_content=None, memory_type=None,
                    reasoning=rule_reason, raw_response="",
                    cascade_route="skip_rule",
                ), 0.0
            # Stage 2: SkipVerifyGate (rescue or confirm SKIP)
            if self.skip_verify.needs_verify(cluster):
                verify_decision, verify_cost, _ = await self.skip_verify.verify(cluster)
                if verify_decision == "SKIP":
                    return ActionDecision(
                        action=ConsolidationAction.SKIP, target_id=None,
                        new_content=None, memory_type=None,
                        reasoning=f"verify_gate:{rule_reason}",
                        raw_response="", cascade_route="verify_gate",
                    ), verify_cost
                # CONTENT → fall through to Stage 3 with verify cost carried.
                accumulated_cost = verify_cost
            else:
                # Rule said SKIP, no rescue trigger → trust rule.
                return ActionDecision(
                    action=ConsolidationAction.SKIP, target_id=None,
                    new_content=None, memory_type=None,
                    reasoning=rule_reason, raw_response="",
                    cascade_route="skip_rule",
                ), 0.0
        else:
            accumulated_cost = 0.0

        # Stage 3: NegationCascadeRouter
        has_neg, neg_match = self.negation_router.matches(cluster)
        target_model = self.escalation_model if has_neg else self.base_model
        route_tag: Any = "sonnet" if has_neg else "haiku"

        # Stage 4: 4-action LLM call with retry
        prompt = self.build_prompt(cluster, existing_facts)
        last_text = ""
        for attempt in range(2):
            try:
                text, usage = await self.o.chat_completion(
                    model=target_model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=400,
                    temperature=0.0,
                )
                accumulated_cost += self._estimate_cost(target_model, usage)
                last_text = text
                decision = self.parse_response(text, existing_facts)
                if decision is not None:
                    return ActionDecision(
                        action=decision.action,
                        target_id=decision.target_id,
                        new_content=decision.new_content,
                        memory_type=decision.memory_type,
                        reasoning=decision.reasoning,
                        raw_response=decision.raw_response,
                        cascade_route=route_tag,
                    ), accumulated_cost
            except Exception as e:
                last_text = f"exception: {e}"

        # Both attempts failed → SKIP fallback
        return ActionDecision(
            action=ConsolidationAction.SKIP, target_id=None,
            new_content=None, memory_type=None,
            reasoning="parse_failed after retries",
            raw_response=last_text[:1000],
            cascade_route=route_tag,
        ), accumulated_cost

    @staticmethod
    def _estimate_cost(model: str, usage: dict) -> float:
        # Haiku 4.5: $0.80/M input, $4.00/M output
        # Sonnet 4.5: $3.00/M input, $15.00/M output
        if "sonnet" in model.lower():
            return (usage.get("prompt_tokens", 0) * 3.00
                    + usage.get("completion_tokens", 0) * 15.00) / 1_000_000
        return (usage.get("prompt_tokens", 0) * 0.80
                + usage.get("completion_tokens", 0) * 4.00) / 1_000_000
