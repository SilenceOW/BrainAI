"""ActionDispatcher — applies ActionDecision to long-term layers + memory_edges.
ADD goes through Phase 2.5's LayerRouter; UPDATE/RETRACT/REINFORCE use direct
SQL on the unified `memories` table (the row's owning layer is irrelevant for
target_id-based writes, and UPDATE/RETRACT need atomic multi-statement tx)."""

from __future__ import annotations

import json
from datetime import datetime
from uuid import UUID, uuid4

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import (
    ActionDecision, Cluster, ConsolidationAction, Memory, MemoryType,
)
from brainai_core.services.consolidation.entity import EntityNormalizer
from brainai_core.services.layer_router import LayerRouter


def compute_significance(cluster: Cluster) -> float:
    base = 0.5
    if cluster.max_reinforcement >= 2:
        base += 0.2
    if cluster.total_emotional_weight >= 0.5:
        base += 0.2
    if cluster.any_correction:
        base += 0.1
    return min(1.0, base)


class ActionDispatcher:
    def __init__(self,
                 layer_router: LayerRouter,
                 db: PostgresAdapter,
                 embedder: OpenRouterAdapter,
                 normalizer: EntityNormalizer):
        self.layer_router = layer_router
        self.db = db
        self.embedder = embedder
        self.normalizer = normalizer

    async def apply(self, decision: ActionDecision, cluster: Cluster,
                     tenant_id: str, user_id: str
                     ) -> tuple[Memory | None, ConsolidationAction]:
        if decision.action == ConsolidationAction.SKIP:
            return None, ConsolidationAction.SKIP
        if decision.action == ConsolidationAction.REINFORCE:
            await self._reinforce(decision, cluster)
            return None, ConsolidationAction.REINFORCE
        if decision.action == ConsolidationAction.ADD:
            mem = await self._add(decision, cluster, tenant_id, user_id)
            return mem, ConsolidationAction.ADD
        if decision.action == ConsolidationAction.UPDATE:
            mem = await self._update(decision, cluster, tenant_id, user_id)
            return mem, ConsolidationAction.UPDATE
        if decision.action == ConsolidationAction.RETRACT:
            await self._retract(decision, cluster, tenant_id)
            # External API surface still uses DELETE for backwards compat.
            return None, ConsolidationAction.DELETE
        raise ValueError(f"Unknown action {decision.action}")

    # ─── REINFORCE ────────────────────────────────────────────────────

    async def _reinforce(self, decision: ActionDecision, cluster: Cluster) -> None:
        assert decision.target_id is not None
        cluster_l2_ids = [it.id for it in cluster.items]
        await self.db.execute(
            """
            UPDATE memories
            SET reference_count = reference_count + 1,
                confidence      = LEAST(1.0, confidence + 0.05),
                last_referenced = NOW(),
                source_l2_ids   = source_l2_ids || $2::uuid[]
            WHERE id = $1
            """,
            decision.target_id, cluster_l2_ids,
        )

    # ─── ADD ──────────────────────────────────────────────────────────

    async def _add(self, decision: ActionDecision, cluster: Cluster,
                    tenant_id: str, user_id: str) -> Memory:
        assert decision.new_content is not None
        assert decision.memory_type is not None

        norm = await self.normalizer.normalize(decision.new_content)
        emb = await self.embedder.embed(decision.new_content)
        cluster_l2_ids = [it.id for it in cluster.items]
        significance = compute_significance(cluster)
        confidence = max(cluster.avg_confidence, 0.7)
        now = datetime.utcnow()

        memory = Memory(
            id=uuid4(), tenant_id=tenant_id, user_id=user_id,
            memory_type=decision.memory_type,
            content=decision.new_content,
            embedding=list(emb),
            confidence=confidence, significance=significance,
            source="inferred",
            created_at=now, valid_at=now, invalid_at=None,
            expired_at=None, updated_at=now,
            canonical_entity=norm.canonical_entity,
            entity_variants=list(norm.entity_variants),
            metadata={"reasoning": decision.reasoning[:200]},
            last_referenced=None, reference_count=0, is_active=True,
            source_l2_ids=list(cluster_l2_ids),
        )
        # Phase 2.5 reuse: LayerRouter dispatches memory_type → owning store.
        # Consolidator-created memories pass client_id=None (the partial unique
        # index `(tenant_id, client_id) WHERE client_id IS NOT NULL` ignores
        # them — see spec §17).
        store = self.layer_router.route(decision.memory_type)
        await store.insert(memory)
        return memory

    # ─── UPDATE / RETRACT ──────────────────────────────────────────────
    # Bitemporal writes: content preserved on the old row (only invalid_at
    # is set); evolved_from edge in memory_edges threads UPDATE chains
    # (weight=1.0) and RETRACT self-markers (weight=0.0). Direct SQL in
    # tx — LayerRouter.insert() can't share the transaction.

    async def _update(self, decision: ActionDecision, cluster: Cluster,
                       tenant_id: str, user_id: str) -> Memory:
        assert decision.target_id is not None
        assert decision.new_content is not None
        assert decision.memory_type is not None

        norm = await self.normalizer.normalize(decision.new_content)
        emb = await self.embedder.embed(decision.new_content)
        new_id = uuid4()
        emb_str = "[" + ",".join(str(x) for x in emb) + "]"
        cluster_l2_ids = [it.id for it in cluster.items]
        significance = compute_significance(cluster)
        confidence = max(cluster.avg_confidence, 0.7)

        async with self.db.transaction() as tx:
            # Mark old memory's invalid_at without is_active=FALSE
            # (so bitemporal historical queries can still see it)
            await tx.execute(
                "UPDATE memories SET invalid_at = NOW() WHERE id = $1 AND tenant_id = $2",
                decision.target_id, tenant_id,
            )
            # Insert new memory
            await tx.execute(
                """
                INSERT INTO memories
                    (id, tenant_id, user_id, memory_type, content, embedding,
                     confidence, significance, source, valid_at, invalid_at,
                     canonical_entity, entity_variants, metadata, source_l2_ids)
                VALUES ($1, $2, $3, $4, $5, $6::vector, $7, $8, 'inferred',
                        NOW(), NULL, $9, $10, $11::jsonb, $12)
                """,
                new_id, tenant_id, user_id, decision.memory_type.value,
                decision.new_content, emb_str,
                confidence, significance,
                norm.canonical_entity, norm.entity_variants,
                json.dumps({"reasoning": decision.reasoning[:200],
                             "evolved_from": str(decision.target_id)}),
                cluster_l2_ids,
            )
            # Insert evolved_from edge: new → old (weight=1.0 for UPDATE)
            await tx.execute(
                """
                INSERT INTO memory_edges (from_id, to_id, edge_type, weight, tenant_id)
                VALUES ($1, $2, 'evolved_from', 1.0, $3)
                ON CONFLICT (from_id, to_id, edge_type) DO NOTHING
                """,
                new_id, decision.target_id, tenant_id,
            )

        return Memory(
            id=new_id, tenant_id=tenant_id, user_id=user_id,
            memory_type=decision.memory_type, content=decision.new_content,
            embedding=list(emb),
            confidence=confidence, significance=significance, source="inferred",
            created_at=datetime.utcnow(), valid_at=datetime.utcnow(),
            invalid_at=None, expired_at=None, updated_at=datetime.utcnow(),
            canonical_entity=norm.canonical_entity,
            entity_variants=list(norm.entity_variants),
            metadata={"reasoning": decision.reasoning[:200],
                      "evolved_from": str(decision.target_id)},
            last_referenced=None, reference_count=0, is_active=True,
            source_l2_ids=list(cluster_l2_ids),
        )

    async def _retract(self, decision: ActionDecision, cluster: Cluster,
                        tenant_id: str) -> None:
        """RETRACT semantics (validated by B2 R2.H1 RETRACT-vocab fix):
          1. Set invalid_at = NOW() on the target memory.
          2. PRESERVE the content row for audit (no DELETE FROM).
          3. Insert retraction-marker self-edge in memory_edges:
                (from_id=target, to_id=target, type='evolved_from', weight=0)
             — weight=0 differentiates RETRACT from UPDATE chains so
             bitemporal recall can suppress retracted memories.
        """
        assert decision.target_id is not None
        async with self.db.transaction() as tx:
            await tx.execute(
                "UPDATE memories SET invalid_at = NOW() WHERE id = $1 AND tenant_id = $2",
                decision.target_id, tenant_id,
            )
            await tx.execute(
                """
                INSERT INTO memory_edges (from_id, to_id, edge_type, weight, tenant_id)
                VALUES ($1, $1, 'evolved_from', 0.0, $2)
                ON CONFLICT (from_id, to_id, edge_type) DO NOTHING
                """,
                decision.target_id, tenant_id,
            )
