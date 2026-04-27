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
    # See Task 11

    async def _update(self, decision: ActionDecision, cluster: Cluster,
                       tenant_id: str, user_id: str) -> Memory:
        raise NotImplementedError("Implemented in Task 11")

    async def _retract(self, decision: ActionDecision, cluster: Cluster,
                        tenant_id: str) -> None:
        raise NotImplementedError("Implemented in Task 11")
