"""L3 — long-term episodic memory. Phase 2: basic insert/retrieve scaffold.
Real population by ConsolidatorService in Phase 3."""

import json
from datetime import datetime
from uuid import UUID

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import L2Status, Memory, MemoryType


def _row_to_memory(r) -> Memory:
    emb = r["embedding"]
    if isinstance(emb, str):
        emb = [float(x) for x in emb.strip("[]").split(",")]
    md = r["metadata"]
    if isinstance(md, str):
        md = json.loads(md)
    return Memory(
        id=r["id"], tenant_id=r["tenant_id"], user_id=r["user_id"],
        memory_type=MemoryType(r["memory_type"]),
        content=r["content"], embedding=list(emb),
        confidence=r["confidence"], significance=r["significance"],
        source=r["source"],
        created_at=r["created_at"], valid_at=r["valid_at"],
        invalid_at=r["invalid_at"], expired_at=r["expired_at"],
        updated_at=r["updated_at"],
        canonical_entity=r["canonical_entity"],
        entity_variants=list(r["entity_variants"] or []),
        metadata=dict(md or {}),
        last_referenced=r["last_referenced"],
        reference_count=r["reference_count"],
        is_active=r["is_active"],
        source_l2_ids=list(r["source_l2_ids"] or []),
    )


class L3EpisodicStore:
    def __init__(self, db: PostgresAdapter):
        self.db = db

    async def insert(self, memory: Memory, client_id: str | None = None) -> UUID:
        emb_str = "[" + ",".join(str(x) for x in memory.embedding) + "]"
        r = await self.db.fetchrow(
            """
            INSERT INTO memories
                (id, tenant_id, user_id, memory_type, content, embedding,
                 confidence, significance, source, valid_at, invalid_at,
                 canonical_entity, entity_variants, metadata, source_l2_ids,
                 client_id)
            VALUES ($1, $2, $3, 'episodic', $4, $5::vector, $6, $7, $8, $9,
                    $10, $11, $12, $13::jsonb, $14, $15)
            RETURNING id
            """,
            memory.id, memory.tenant_id, memory.user_id, memory.content, emb_str,
            memory.confidence, memory.significance, memory.source,
            memory.valid_at, memory.invalid_at,
            memory.canonical_entity, memory.entity_variants, json.dumps(memory.metadata),
            memory.source_l2_ids,
            client_id,
        )
        return r["id"]

    async def retrieve_by_vector(self, query_emb: list[float], tenant_id: str,
                                  user_id: str, k: int = 15,
                                  ref_date: datetime | None = None) -> list[Memory]:
        emb_str = "[" + ",".join(str(x) for x in query_emb) + "]"
        if ref_date:
            rows = await self.db.fetch(
                """
                SELECT * FROM memories
                WHERE tenant_id=$1 AND user_id=$2 AND memory_type='episodic'
                  AND is_active AND expired_at IS NULL
                  AND (valid_at IS NULL OR valid_at <= $4)
                  AND (invalid_at IS NULL OR invalid_at > $4)
                ORDER BY embedding <=> $3::vector
                LIMIT $5
                """,
                tenant_id, user_id, emb_str, ref_date, k,
            )
        else:
            rows = await self.db.fetch(
                """
                SELECT * FROM memories
                WHERE tenant_id=$1 AND user_id=$2 AND memory_type='episodic'
                  AND is_active AND expired_at IS NULL
                  AND (invalid_at IS NULL OR invalid_at > NOW())
                ORDER BY embedding <=> $3::vector
                LIMIT $4
                """,
                tenant_id, user_id, emb_str, k,
            )
        return [_row_to_memory(r) for r in rows]

    async def soft_delete(self, memory_id: UUID, tenant_id: str) -> None:
        await self.db.execute(
            "UPDATE memories SET is_active=FALSE WHERE id=$1 AND tenant_id=$2",
            memory_id, tenant_id,
        )
