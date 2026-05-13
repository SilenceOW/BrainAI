"""RetrieverService — orchestrates query → bitemporal vector → entity boost
→ DeepSeek rerank → graph expand → top-k. B-graph V1+V3+rerank validated."""

import time
from datetime import datetime

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import Memory, MemoryType, RetrieveRequest, RetrievalResult
from brainai_core.layers.l2_short_term import L2ShortTermBuffer
from brainai_core.layers.l3_episodic import L3EpisodicStore, _row_to_memory
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore
from brainai_core.layers.l6_prospective import L6ProspectiveStore
from brainai_core.services._bitemporal import bitemporal_clause
from brainai_core.services.rerank import DeepSeekReranker

ENTITY_BOOST = 0.2


class RetrieverService:
    def __init__(self, l2: L2ShortTermBuffer, l3: L3EpisodicStore,
                 l4: L4SemanticStore, l5: L5SkillsStore, l6: L6ProspectiveStore,
                 reranker: DeepSeekReranker, openrouter: OpenRouterAdapter,
                 db: PostgresAdapter):
        self.l2 = l2
        self.l3 = l3
        self.l4 = l4
        self.l5 = l5
        self.l6 = l6
        self.reranker = reranker
        self.o = openrouter
        self.db = db

    async def retrieve(self, req: RetrieveRequest) -> RetrievalResult:
        t0 = time.perf_counter()
        cost = 0.0

        q_emb = await self.o.embed(req.query)

        # Step 1: bitemporal vector search across L3-L6 (combined)
        types_filter = req.memory_types or [
            MemoryType.SEMANTIC, MemoryType.EPISODIC,
            MemoryType.PROCEDURAL, MemoryType.STRATEGY,
            MemoryType.GUARDRAIL, MemoryType.PROSPECTIVE,
        ]
        candidates = await self._vector_search(
            q_emb, req.tenant_id, req.user_id, types_filter,
            req.as_of, req.include_invalidated, req.pool_k,
        )

        # Step 2: entity boost
        candidates = await self._entity_boost(
            req.query, req.tenant_id, req.user_id, candidates,
            req.as_of, req.include_invalidated,
        )

        # Step 3: always-include
        identity = await self.l4.get_active_identity(
            req.tenant_id, req.user_id,
            as_of=req.as_of, include_invalidated=req.include_invalidated,
        )
        goals = await self.l6.get_active_goals(
            req.tenant_id, req.user_id,
            as_of=req.as_of, include_invalidated=req.include_invalidated,
        )
        recent_l2 = await self.l2.get_recent_for_retrieval(req.tenant_id, req.user_id)
        included = self._merge_and_dedupe(candidates, identity + goals)

        # Step 4: rerank
        if len(included) > req.k:
            top_k, rerank_cost = await self.reranker.rerank(req.query, included, req.k)
            cost += rerank_cost
        else:
            top_k = included[:req.k]

        # Step 5: graph expand 1-hop (top-3)
        expanded = await self._graph_expand(
            [str(m.id) for m in top_k[:3]], req.tenant_id,
            req.as_of, req.include_invalidated,
        )
        final = self._merge_and_dedupe(top_k, expanded)[:req.k]

        latency_ms = (time.perf_counter() - t0) * 1000
        return RetrievalResult(
            memories=final, cost_usd=cost, latency_ms=latency_ms,
            debug={"pool_size": len(candidates),
                   "always_included": len(identity) + len(goals),
                   "recent_l2": len(recent_l2),
                   "graph_expanded": len(expanded)},
        )

    async def _vector_search(self, q_emb, tenant_id, user_id, types,
                              as_of, include_invalidated, k) -> list[Memory]:
        bit_sql, bit_params, next_idx = bitemporal_clause(
            as_of, include_invalidated, start_param=5,
        )
        emb_str = "[" + ",".join(str(x) for x in q_emb) + "]"
        type_values = [t.value for t in types]
        sql = f"""
            SELECT * FROM memories
            WHERE tenant_id=$1 AND user_id=$2 AND memory_type = ANY($3::memory_type[])
              AND is_active AND expired_at IS NULL AND confidence >= 0.4
              {bit_sql}
            ORDER BY embedding <=> $4::vector LIMIT ${next_idx}
        """
        rows = await self.db.fetch(
            sql,
            tenant_id, user_id, type_values, emb_str, *bit_params, k,
        )
        return [_row_to_memory(r) for r in rows]

    async def _entity_boost(self, query, tenant_id, user_id, candidates,
                            as_of, include_invalidated):
        q_low = query.lower()
        boost_canon: str | None = None
        best_len = 0
        for c in candidates:
            for v in [c.canonical_entity, *c.entity_variants]:
                if v and v.lower() in q_low and len(v) > best_len:
                    boost_canon = c.canonical_entity
                    best_len = len(v)
        if not boost_canon:
            return candidates
        extra = await self.l4.find_by_canonical_entity(
            boost_canon, tenant_id, user_id,
            as_of=as_of, include_invalidated=include_invalidated,
        )
        return self._merge_and_dedupe(candidates, extra)

    async def _graph_expand(
        self, top_ids: list[str], tenant_id: str,
        as_of: datetime | None, include_invalidated: bool,
    ) -> list[Memory]:
        if not top_ids:
            return []
        bit_sql, bit_params, _ = bitemporal_clause(
            as_of, include_invalidated, start_param=3,
            column_prefix="m.",
        )
        sql = f"""
            SELECT m.* FROM memories m
            JOIN memory_edges e ON e.to_id = m.id
            WHERE e.from_id = ANY($1::uuid[])
              AND e.edge_type IN ('evolved_from', 'instance_of', 'related_to')
              AND m.tenant_id = $2 AND m.is_active
              {bit_sql}
            LIMIT 10
        """
        rows = await self.db.fetch(sql, top_ids, tenant_id, *bit_params)
        return [_row_to_memory(r) for r in rows]

    def _merge_and_dedupe(self, a: list[Memory], b: list[Memory]) -> list[Memory]:
        seen = set()
        out: list[Memory] = []
        for m in a + b:
            if m.id in seen:
                continue
            seen.add(m.id)
            out.append(m)
        return out

    async def list_timeline(
        self, tenant_id: str, user_id: str,
        from_dt: "datetime | None",
        to_dt: "datetime | None",
        memory_types: list[MemoryType] | None,
        include_invalidated: bool = True,
        limit: int = 100,
        cursor_created_at: "datetime | None" = None,
        cursor_id=None,
    ) -> list[Memory]:
        """Timeline view for Control Panel. No embedding, no rerank.
        Sorted by created_at DESC. Keyset pagination via (created_at, id).
        """
        types_filter = memory_types or [
            MemoryType.SEMANTIC, MemoryType.EPISODIC,
            MemoryType.PROCEDURAL, MemoryType.STRATEGY,
            MemoryType.GUARDRAIL, MemoryType.PROSPECTIVE,
        ]
        type_values = [t.value for t in types_filter]

        bit_sql, bit_params, next_idx = bitemporal_clause(
            as_of=None, include_invalidated=include_invalidated,
            start_param=4,
        )

        params: list = [tenant_id, user_id, type_values]
        params.extend(bit_params)

        where_extra = []
        if from_dt is not None:
            where_extra.append(f"AND created_at >= ${next_idx}")
            params.append(from_dt)
            next_idx += 1
        if to_dt is not None:
            where_extra.append(f"AND created_at <= ${next_idx}")
            params.append(to_dt)
            next_idx += 1
        if cursor_created_at is not None and cursor_id is not None:
            where_extra.append(
                f"AND (created_at, id) < (${next_idx}, ${next_idx + 1})"
            )
            params.extend([cursor_created_at, cursor_id])
            next_idx += 2

        params.append(limit)
        sql = f"""
            SELECT * FROM memories
            WHERE tenant_id=$1 AND user_id=$2
              AND memory_type = ANY($3::memory_type[])
              AND is_active
              {bit_sql}
              {' '.join(where_extra)}
            ORDER BY created_at DESC, id DESC
            LIMIT ${next_idx}
        """
        rows = await self.db.fetch(sql, *params)
        return [_row_to_memory(r) for r in rows]
