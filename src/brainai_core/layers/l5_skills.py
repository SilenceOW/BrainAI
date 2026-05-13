"""L5 — procedural / strategy / guardrail. Phase 2: scaffold; skill_miner — Phase 4."""

import json
from uuid import UUID

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import Memory, MemoryType
from brainai_core.layers.l3_episodic import _row_to_memory


class L5SkillsStore:
    def __init__(self, db: PostgresAdapter):
        self.db = db

    async def insert(self, memory: Memory, client_id: str | None = None) -> UUID:
        emb_str = "[" + ",".join(str(x) for x in memory.embedding) + "]"
        r = await self.db.fetchrow(
            """
            INSERT INTO memories
                (id, tenant_id, user_id, memory_type, content, embedding,
                 confidence, significance, source, metadata, source_l2_ids,
                 client_id)
            VALUES ($1, $2, $3, $4, $5, $6::vector, $7, $8, $9, $10::jsonb, $11,
                    $12)
            RETURNING id
            """,
            memory.id, memory.tenant_id, memory.user_id, memory.memory_type.value,
            memory.content, emb_str, memory.confidence, memory.significance,
            memory.source, json.dumps(memory.metadata), memory.source_l2_ids,
            client_id,
        )
        return r["id"]

    async def soft_delete(self, memory_id: UUID, tenant_id: str) -> None:
        await self.db.execute(
            "UPDATE memories SET is_active=FALSE WHERE id=$1 AND tenant_id=$2",
            memory_id, tenant_id,
        )

    async def skill_miner_run(self, tenant_id: str, user_id: str,
                              days: int = 7) -> list[Memory]:
        """Phase 4 — empty list returned in Phase 2."""
        return []
