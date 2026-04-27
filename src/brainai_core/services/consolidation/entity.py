"""EntityNormalizer — Haiku 4.5-based extraction of canonical_entity + variants.
Validated by B-graph V3 experiment (+32% retrieval precision)."""

import json
import re

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.domain.types import EntityNormalization

DEFAULT_MODEL = "anthropic/claude-haiku-4.5"

PROMPT_TEMPLATE = """Extract the canonical entity from this fact about a user.

Fact: {content}

Rules:
- "Canonical entity" = the proper noun the fact is ABOUT (a company, project, person, place, product). Lowercase exact form.
- If the fact has no nameable entity (e.g. "enjoys running"), return canonical=null.
- "Variants" = other surface forms of the same entity that may appear in user text. Include declensions, transliterations, abbreviations.

Output ONLY JSON:
{{"canonical": "<lowercase entity or null>", "variants": ["<surface 1>", "<surface 2>", ...]}}"""


class EntityNormalizer:
    def __init__(self, openrouter: OpenRouterAdapter, model: str = DEFAULT_MODEL):
        self.o = openrouter
        self.model = model

    async def normalize(self, content: str) -> EntityNormalization:
        prompt = PROMPT_TEMPLATE.format(content=content)
        try:
            text, usage = await self.o.chat_completion(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.0,
            )
        except Exception:
            return EntityNormalization(
                canonical_entity=None, entity_variants=[], cost_usd=0.0,
            )

        cost = self._estimate_cost(usage)
        canonical, variants = self._parse(text)
        return EntityNormalization(
            canonical_entity=canonical, entity_variants=variants, cost_usd=cost,
        )

    def _parse(self, text: str) -> tuple[str | None, list[str]]:
        m = re.search(r"\{.*?\}", text, re.DOTALL)
        if not m:
            return None, []
        try:
            data = json.loads(m.group(0))
        except Exception:
            return None, []
        canonical = data.get("canonical")
        variants_raw = data.get("variants", [])
        if canonical in ("null", ""):
            canonical = None
        if not isinstance(variants_raw, list):
            variants_raw = []
        variants = [str(v).strip() for v in variants_raw if str(v).strip()]
        return canonical, variants

    @staticmethod
    def _estimate_cost(usage: dict) -> float:
        # Haiku 4.5: $1.00 / 1M input, $5.00 / 1M output
        return (usage.get("prompt_tokens", 0) * 1.0
                + usage.get("completion_tokens", 0) * 5.0) / 1_000_000
