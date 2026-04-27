"""L6 — prospective (intentions / goals with triggers). Phase 2: scaffold;
trigger_engine — Phase 4."""

import json
from datetime import datetime
from uuid import UUID

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import Memory, MemoryType
from brainai_core.layers.l3_episodic import _row_to_memory


class L6ProspectiveStore:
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
            VALUES ($1, $2, $3, 'prospective', $4, $5::vector, $6, $7, $8, $9::jsonb, $10,
                    $11)
            RETURNING id
            """,
            memory.id, memory.tenant_id, memory.user_id, memory.content, emb_str,
            memory.confidence, memory.significance, memory.source,
            json.dumps(memory.metadata), memory.source_l2_ids,
            client_id,
        )
        return r["id"]

    async def retrieve_by_vector(self, query_emb: list[float], tenant_id: str,
                                  user_id: str, k: int = 15,
                                  ref_date: datetime | None = None) -> list[Memory]:
        emb_str = "[" + ",".join(str(x) for x in query_emb) + "]"
        rows = await self.db.fetch(
            """
            SELECT * FROM memories
            WHERE tenant_id=$1 AND user_id=$2 AND memory_type='prospective'
              AND is_active AND expired_at IS NULL
            ORDER BY embedding <=> $3::vector LIMIT $4
            """,
            tenant_id, user_id, emb_str, k,
        )
        return [_row_to_memory(r) for r in rows]

    async def get_active_goals(self, tenant_id: str, user_id: str) -> list[Memory]:
        rows = await self.db.fetch(
            """
            SELECT * FROM memories
            WHERE tenant_id=$1 AND user_id=$2 AND memory_type='prospective'
              AND is_active AND expired_at IS NULL
            """,
            tenant_id, user_id,
        )
        return [_row_to_memory(r) for r in rows]

    async def soft_delete(self, memory_id: UUID, tenant_id: str) -> None:
        await self.db.execute(
            "UPDATE memories SET is_active=FALSE WHERE id=$1 AND tenant_id=$2",
            memory_id, tenant_id,
        )

    async def evaluate_triggers(self, tenant_id: str, user_id: str,
                                now: datetime) -> list[Memory]:
        """Phase 4 — empty list returned in Phase 2."""
        return []
