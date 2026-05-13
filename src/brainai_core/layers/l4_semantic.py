"""L4 — semantic facts. Phase 2: scaffold + entity_normalize stub.
Real entity_normalize impl in Phase 3 (ConsolidatorService entity normalization step)."""

import json
from datetime import datetime
from uuid import UUID

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import Memory, MemoryType
from brainai_core.layers.l3_episodic import _row_to_memory


class L4SemanticStore:
    def __init__(self, db: PostgresAdapter, openrouter: OpenRouterAdapter):
        self.db = db
        self.openrouter = openrouter

    async def insert(self, memory: Memory, client_id: str | None = None) -> UUID:
        emb_str = "[" + ",".join(str(x) for x in memory.embedding) + "]"
        r = await self.db.fetchrow(
            """
            INSERT INTO memories
                (id, tenant_id, user_id, memory_type, content, embedding,
                 confidence, significance, source, valid_at, invalid_at,
                 canonical_entity, entity_variants, metadata, source_l2_ids,
                 client_id)
            VALUES ($1, $2, $3, 'semantic', $4, $5::vector, $6, $7, $8, $9,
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
                WHERE tenant_id=$1 AND user_id=$2 AND memory_type='semantic'
                  AND is_active AND expired_at IS NULL
                  AND (valid_at IS NULL OR valid_at <= $4)
                  AND (invalid_at IS NULL OR invalid_at > $4)
                ORDER BY embedding <=> $3::vector LIMIT $5
                """,
                tenant_id, user_id, emb_str, ref_date, k,
            )
        else:
            rows = await self.db.fetch(
                """
                SELECT * FROM memories
                WHERE tenant_id=$1 AND user_id=$2 AND memory_type='semantic'
                  AND is_active AND expired_at IS NULL
                  AND (invalid_at IS NULL OR invalid_at > NOW())
                ORDER BY embedding <=> $3::vector LIMIT $4
                """,
                tenant_id, user_id, emb_str, k,
            )
        return [_row_to_memory(r) for r in rows]

    async def find_by_canonical_entity(
        self, entity: str, tenant_id: str, user_id: str,
        as_of: "datetime | None" = None,
        include_invalidated: bool = False,
    ) -> list[Memory]:
        from brainai_core.services._bitemporal import bitemporal_clause

        bit_sql, bit_params, _ = bitemporal_clause(
            as_of, include_invalidated, start_param=4,
        )
        sql = f"""
            SELECT * FROM memories
            WHERE tenant_id=$1 AND user_id=$2 AND memory_type='semantic'
              AND canonical_entity = $3 AND is_active
              {bit_sql}
        """
        rows = await self.db.fetch(sql, tenant_id, user_id, entity, *bit_params)
        return [_row_to_memory(r) for r in rows]

    async def get_active_identity(
        self, tenant_id: str, user_id: str,
        as_of: "datetime | None" = None,
        include_invalidated: bool = False,
    ) -> list[Memory]:
        from brainai_core.services._bitemporal import bitemporal_clause

        bit_sql, bit_params, _ = bitemporal_clause(
            as_of, include_invalidated, start_param=3,
        )
        sql = f"""
            SELECT * FROM memories
            WHERE tenant_id=$1 AND user_id=$2 AND memory_type='semantic'
              AND is_active AND metadata->>'fact_type' = 'identity'
              {bit_sql}
        """
        rows = await self.db.fetch(sql, tenant_id, user_id, *bit_params)
        return [_row_to_memory(r) for r in rows]

    async def soft_delete(self, memory_id: UUID, tenant_id: str) -> None:
        await self.db.execute(
            "UPDATE memories SET is_active=FALSE WHERE id=$1 AND tenant_id=$2",
            memory_id, tenant_id,
        )

    async def entity_normalize(self, content: str, tenant_id: str,
                               user_id: str) -> tuple[str, list[str]]:
        """Phase 2 stub: returns (first_significant_token, [first_token]).
        Real impl in Phase 3 uses Haiku to extract canonical entity + variants."""
        words = [w for w in content.split() if len(w) >= 3 and w.isalpha()]
        canonical = words[0] if words else content[:30]
        return canonical, [canonical]
