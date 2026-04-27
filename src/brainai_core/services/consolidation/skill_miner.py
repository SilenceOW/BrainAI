"""SkillMiner — heuristic procedural-memory mining (Phase 3 MVP).
LLM-based mining → Phase 4."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from uuid import uuid4

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import Memory, MemoryType
from brainai_core.layers.l3_episodic import L3EpisodicStore
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore

DEFAULT_KEYWORDS = [
    "typescript", "react", "python", "yaml", "markdown", "sql", "docker",
]
PREFERENCE_RE = re.compile(
    r"\b(prefers|любит)\s+([A-Za-zА-Яа-я0-9_+#\.\-]+)",
    re.IGNORECASE,
)


class SkillMiner:
    def __init__(self, l3: L3EpisodicStore, l4: L4SemanticStore,
                 l5: L5SkillsStore, embedder: OpenRouterAdapter,
                 keywords: list[str] | None = None):
        self.l3 = l3
        self.l4 = l4
        self.l5 = l5
        self.embedder = embedder
        self.keywords = [k.lower() for k in (keywords or DEFAULT_KEYWORDS)]

    async def run(self, tenant_id: str, user_id: str, days: int = 7
                   ) -> list[Memory]:
        proposed: list[Memory] = []
        # Read current L5 procedural memories so we can dedupe
        existing = await self._load_existing_l5(tenant_id, user_id)
        existing_lower = {m.content.lower() for m in existing}

        try:
            preferences = await self._mine_preferences(
                tenant_id, user_id, existing_lower, days,
            )
            proposed.extend(preferences)
            existing_lower |= {m.content.lower() for m in preferences}
        except Exception:  # pragma: no cover
            pass

        try:
            workflow = await self._mine_workflow_keywords(
                tenant_id, user_id, existing_lower, days,
            )
            proposed.extend(workflow)
        except Exception:  # pragma: no cover
            pass

        return proposed

    async def _load_existing_l5(self, tenant_id: str, user_id: str
                                  ) -> list[Memory]:
        rows = await self.l5.db.fetch(
            """
            SELECT * FROM memories
            WHERE tenant_id = $1 AND user_id = $2
              AND memory_type IN ('procedural', 'strategy', 'guardrail')
              AND is_active
            """,
            tenant_id, user_id,
        )
        from brainai_core.layers.l3_episodic import _row_to_memory
        return [_row_to_memory(r) for r in rows]

    async def _mine_preferences(self, tenant_id: str, user_id: str,
                                  existing_lower: set[str], days: int
                                  ) -> list[Memory]:
        cutoff = datetime.utcnow() - timedelta(days=days)
        rows = await self.l4.db.fetch(
            """
            SELECT content FROM memories
            WHERE tenant_id = $1 AND user_id = $2
              AND memory_type = 'semantic'
              AND is_active AND created_at >= $3
              AND content ~* '(prefers|любит)\\s'
            """,
            tenant_id, user_id, cutoff,
        )
        # Group preferences by extracted target token
        targets: dict[str, int] = {}
        for r in rows:
            m = PREFERENCE_RE.search(r["content"])
            if not m:
                continue
            tgt = m.group(2).lower()
            targets[tgt] = targets.get(tgt, 0) + 1

        proposed: list[Memory] = []
        for tgt, cnt in targets.items():
            if cnt < 3:
                continue
            content = f"User has shown a consistent preference for {tgt}"
            if content.lower() in existing_lower:
                continue
            mem = await self._insert_procedural(
                content=content, tenant_id=tenant_id, user_id=user_id,
                metadata={"pattern": "preference", "target": tgt, "evidence_count": cnt},
            )
            proposed.append(mem)
        return proposed

    async def _mine_workflow_keywords(self, tenant_id: str, user_id: str,
                                        existing_lower: set[str], days: int
                                        ) -> list[Memory]:
        cutoff = datetime.utcnow() - timedelta(days=days * 2)  # episodic looks further
        rows = await self.l3.db.fetch(
            """
            SELECT content, metadata FROM memories
            WHERE tenant_id = $1 AND user_id = $2
              AND memory_type = 'episodic'
              AND is_active AND created_at >= $3
            """,
            tenant_id, user_id, cutoff,
        )

        keyword_counts: dict[str, int] = {kw: 0 for kw in self.keywords}
        for r in rows:
            text = (r["content"] or "").lower()
            md = r["metadata"]
            if isinstance(md, str):
                try:
                    md = json.loads(md)
                except Exception:
                    md = {}
            md_keywords = [str(k).lower() for k in (md or {}).get("keywords", [])]
            for kw in self.keywords:
                if kw in text or kw in md_keywords:
                    keyword_counts[kw] += 1

        proposed: list[Memory] = []
        for kw, cnt in keyword_counts.items():
            if cnt < 3:
                continue
            content = f"User typically works with {kw}"
            if content.lower() in existing_lower:
                continue
            mem = await self._insert_procedural(
                content=content, tenant_id=tenant_id, user_id=user_id,
                metadata={"pattern": "workflow_keyword", "keyword": kw,
                          "evidence_count": cnt},
            )
            proposed.append(mem)
        return proposed

    async def _insert_procedural(self, content: str, tenant_id: str,
                                   user_id: str, metadata: dict) -> Memory:
        emb = await self.embedder.embed(content)
        emb_str = "[" + ",".join(str(x) for x in emb) + "]"
        new_id = uuid4()
        await self.l5.db.execute(
            """
            INSERT INTO memories
                (id, tenant_id, user_id, memory_type, content, embedding,
                 confidence, significance, source, metadata, source_l2_ids)
            VALUES ($1, $2, $3, 'procedural', $4, $5::vector,
                    0.6, 0.5, 'inferred', $6::jsonb, $7)
            """,
            new_id, tenant_id, user_id, content, emb_str,
            json.dumps(metadata), [],
        )
        return Memory(
            id=new_id, tenant_id=tenant_id, user_id=user_id,
            memory_type=MemoryType.PROCEDURAL, content=content,
            embedding=list(emb),
            confidence=0.6, significance=0.5, source="inferred",
            created_at=datetime.utcnow(), valid_at=None, invalid_at=None,
            expired_at=None, updated_at=datetime.utcnow(),
            canonical_entity=None, entity_variants=[],
            metadata=metadata,
            last_referenced=None, reference_count=0, is_active=True,
            source_l2_ids=[],
        )
