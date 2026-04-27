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

    def parse_response(self, text: str, existing_facts: list[Memory]
                        ) -> ActionDecision | None:
        """See Task 9 — returns None on parse failure (caller retries)."""
        raise NotImplementedError("Implemented in Task 9")

    async def classify(self, cluster: Cluster, existing_facts: list[Memory]
                        ) -> tuple[ActionDecision, float]:
        """See Task 9 — full 4-stage pipeline."""
        raise NotImplementedError("Implemented in Task 9")
