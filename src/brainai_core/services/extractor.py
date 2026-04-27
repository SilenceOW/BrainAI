"""ExtractorService — orchestrates ChatTurn → privacy_filter → LLM extraction → L2.
Uses B1-winning mem0 4-action prompt on Haiku 4.5 (validated F1=0.976)."""

import json
import re
from uuid import UUID

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.domain.privacy import has_sensitive
from brainai_core.domain.types import ChatTurn, L2Candidate, Memory, MemoryType
from brainai_core.layers.l2_short_term import L2ShortTermBuffer
from brainai_core.layers.l4_semantic import L4SemanticStore

EXTRACTOR_MODEL = "anthropic/claude-haiku-4.5"

PROMPT_TEMPLATE = """You are extracting memory candidates from a chat turn for an AI assistant's long-term memory.

Existing context (top facts about user):
{active_facts}

Recent conversation:
{recent_messages}

NEW user message: {user_message}
{assistant_section}

For each storable claim about the user, choose ONE operation:
- NOOP   = duplicate of an existing fact (REINFORCE)
- ADD    = new fact, no overlap with existing (NEW)
- UPDATE = supersedes existing fact (CONTRADICT — temporal)
- DELETE = makes existing fact false (CONTRADICT — negation)

CRITICAL RULES:
- Skip greetings, farewells, hedged statements ("I think", "maybe", "might").
- Skip jokes/sarcasm.
- Third-party info → don't store as user fact.
- Users may have MULTIPLE PARALLEL projects/jobs/relationships — don't assume new replaces old unless explicitly stated.

Output ONLY a JSON array (empty if nothing to extract):
[
  {{
    "operation": "NOOP|ADD|UPDATE|DELETE",
    "candidate_type": "episodic|semantic|procedural|strategy|guardrail|prospective",
    "content": "short third-person phrase",
    "metadata": {{}},
    "confidence": 0.0-1.0,
    "emotional_weight": 0.0-1.0,
    "is_correction": true|false
  }}
]"""


class ExtractorService:
    _ROLE_ALLOW = {"user", "assistant"}

    def __init__(self, openrouter: OpenRouterAdapter,
                 l2: L2ShortTermBuffer, l4: L4SemanticStore,
                 model: str = EXTRACTOR_MODEL):
        self.o = openrouter
        self.l2 = l2
        self.l4 = l4
        self.model = model

    def _coerce_role(self, role: str) -> str:
        """V4.4: defense in depth. Pydantic should already enforce
        role ∈ {user,assistant}, but if a poisoned role slips through
        (schema relaxation, direct service call, etc.), force it to 'user'."""
        return role if role in self._ROLE_ALLOW else "user"

    async def extract(self, turn: ChatTurn, tenant_id: str) -> list[UUID]:
        if has_sensitive(turn.user_message)[0]:
            return []
        if len(turn.user_message.strip().split()) < 4 \
                and not turn.user_message.lower().startswith(("remember", "запомни")):
            return []

        active_facts = await self.l4.get_active_identity(tenant_id, turn.user_id)
        prompt = self._build_prompt(turn, active_facts)

        text, _ = await self.o.chat_completion(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=600,
            temperature=0.0,
        )
        candidates = self._parse_candidates(text)
        ids: list[UUID] = []
        for c in candidates:
            try:
                cid = await self.l2.insert(c, tenant_id, turn.user_id, turn.chat_id or "default")
                ids.append(cid)
            except Exception:
                continue
        return ids

    def _build_prompt(self, turn: ChatTurn, active_facts: list[Memory]) -> str:
        active_str = (
            "\n".join(f"- {m.content}" for m in active_facts[:5])
            if active_facts else "(none)"
        )
        recent_str = (
            "\n".join(
                f"{self._coerce_role(m.role)}: {m.content}"
                for m in turn.recent_messages[-5:]
            )
            if turn.recent_messages else "(none)"
        )
        assistant_section = (
            f"ASSISTANT response: {turn.assistant_response}"
            if turn.assistant_response else ""
        )
        return PROMPT_TEMPLATE.format(
            active_facts=active_str,
            recent_messages=recent_str,
            user_message=turn.user_message,
            assistant_section=assistant_section,
        )

    def _parse_candidates(self, text: str) -> list[L2Candidate]:
        m = re.search(r"\[\s*(?:\{.*?\}\s*,?\s*)*\]", text, re.DOTALL)
        if not m:
            return []
        try:
            items = json.loads(m.group(0))
        except Exception:
            return []
        out: list[L2Candidate] = []
        for it in items:
            try:
                ctype = MemoryType(it.get("candidate_type", "semantic"))
            except ValueError:
                ctype = MemoryType.SEMANTIC
            confidence = float(it.get("confidence", 0.7))
            if confidence < 0.3:  # too low — skip
                continue
            out.append(L2Candidate(
                candidate_type=ctype,
                content=str(it.get("content", "")).strip(),
                metadata=dict(it.get("metadata", {})),
                initial_confidence=confidence,
                emotional_weight=float(it.get("emotional_weight", 0.0)),
                is_correction=bool(it.get("is_correction", False)),
                source_message_id=None,
            ))
        return [c for c in out if c.content]
