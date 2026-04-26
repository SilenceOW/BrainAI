"""DeepSeekReranker — reranks top-15 → top-5. B-graph winner: equal quality
to Sonnet at ~7× lower cost ($0.0008/query)."""

import json
import re

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.domain.types import Memory

DEFAULT_MODEL = "deepseek/deepseek-chat"


class DeepSeekReranker:
    def __init__(self, openrouter: OpenRouterAdapter, model: str = DEFAULT_MODEL):
        self.o = openrouter
        self.model = model

    async def rerank(self, query: str, candidates: list[Memory], k: int
                     ) -> tuple[list[Memory], float]:
        if not candidates:
            return [], 0.0
        if len(candidates) <= k:
            return candidates, 0.0

        prompt = self._build_prompt(query, candidates, k)
        try:
            text, usage = await self.o.chat_completion(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0.0,
            )
            cost = self._estimate_cost(usage)
            ordered = self._parse_top_ids(text, candidates, k)
            return ordered, cost
        except Exception:
            return candidates[:k], 0.0  # fallback to vector order

    def _build_prompt(self, query: str, cands: list[Memory], k: int) -> str:
        lines = [f"Query: {query}", "", "Candidates:"]
        for i, c in enumerate(cands):
            lines.append(
                f"  [{i+1}] id={c.id}, content={c.content!r}, "
                f"valid_at={c.valid_at}, invalid_at={c.invalid_at}, "
                f"is_active={c.is_active}"
            )
        lines.append("")
        lines.append(
            f"Pick top {k} ids most useful for answering. Prefer current facts "
            f"(invalid_at=null). Output ONLY JSON: "
            f"{{'top_ids': ['<uuid>', ...]}}"
        )
        return "\n".join(lines)

    def _parse_top_ids(self, text: str, cands: list[Memory], k: int
                        ) -> list[Memory]:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return cands[:k]
        try:
            data = json.loads(m.group(0))
            wanted = data.get("top_ids", [])
            by_id = {str(c.id): c for c in cands}
            ordered = [by_id[wid] for wid in wanted if wid in by_id][:k]
            rest = [c for c in cands if str(c.id) not in {str(o.id) for o in ordered}]
            return (ordered + rest)[:k]
        except Exception:
            return cands[:k]

    def _estimate_cost(self, usage: dict) -> float:
        # DeepSeek-V3 paid: $0.27 / 1M input, $1.10 / 1M output
        return (usage.get("prompt_tokens", 0) * 0.27 +
                usage.get("completion_tokens", 0) * 1.10) / 1_000_000
