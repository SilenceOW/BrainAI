import os
from unittest.mock import AsyncMock

import pytest

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import (
    ActionDecision, ConsolidationAction, L2Candidate, MemoryType,
)
from brainai_core.layers.l2_short_term import L2ShortTermBuffer
from brainai_core.layers.l3_episodic import L3EpisodicStore
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore
from brainai_core.layers.l6_prospective import L6ProspectiveStore
from brainai_core.services.consolidation.classifier import ActionClassifier
from brainai_core.services.consolidation.clustering import ClusteringService
from brainai_core.services.consolidation.dispatcher import ActionDispatcher
from brainai_core.services.consolidation.entity import EntityNormalizer
from brainai_core.services.consolidation.skill_miner import SkillMiner
from brainai_core.services.consolidator import ConsolidatorService
from brainai_core.services.layer_router import LayerRouter

DATABASE_URL = os.environ["DATABASE_URL"]
OPENROUTER_KEY = os.environ["OPENROUTER_API_KEY"]


@pytest.mark.asyncio
async def test_tenant_a_run_does_not_touch_tenant_b():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=OPENROUTER_KEY)
    try:
        l2 = L2ShortTermBuffer(pg, o)
        l3 = L3EpisodicStore(pg)
        l4 = L4SemanticStore(pg, o)
        l5 = L5SkillsStore(pg)
        l6 = L6ProspectiveStore(pg)
        norm = EntityNormalizer(o)
        from brainai_core.services.consolidation.skip_rule import ExpandedSkipRule
        from brainai_core.services.consolidation.skip_verify import SkipVerifyGate
        from brainai_core.services.consolidation.negation_regex import NegationCascadeRouter
        classifier = ActionClassifier(
            openrouter=o,
            skip_rule=ExpandedSkipRule(),
            skip_verify=SkipVerifyGate(o),
            negation_router=NegationCascadeRouter(),
        )
        layer_router = LayerRouter(l3=l3, l4=l4, l5=l5, l6=l6)
        service = ConsolidatorService(
            l2=l2,
            clusterer=ClusteringService(),
            classifier=classifier,
            dispatcher=ActionDispatcher(layer_router, pg, o, norm),
            skill_miner=SkillMiner(l3, l4, l5, o),
            db=pg, embedder=o,
        )
        # Cleanup
        for table in ("memory_edges", "memories", "l2_buffer", "consolidation_runs"):
            for tid in ("mt_a", "mt_b"):
                await pg.execute(f"DELETE FROM {table} WHERE tenant_id=$1", tid)

        # Insert L2 into BOTH tenants for the same user_id "u1"
        cand_a = L2Candidate(
            candidate_type=MemoryType.SEMANTIC, content="works at TenantA Co",
            metadata={}, initial_confidence=0.9, emotional_weight=0.0,
            is_correction=False, source_message_id=None,
        )
        cand_b = L2Candidate(
            candidate_type=MemoryType.SEMANTIC, content="works at TenantB Co",
            metadata={}, initial_confidence=0.9, emotional_weight=0.0,
            is_correction=False, source_message_id=None,
        )
        await l2.insert(cand_a, "mt_a", "u1", "c")
        await l2.insert(cand_b, "mt_b", "u1", "c")

        # Mock: ADD for whatever cluster comes through
        classifier.classify = AsyncMock(side_effect=lambda cluster, _ex: (
            ActionDecision(
                action=ConsolidationAction.ADD, target_id=None,
                new_content=cluster.representative_content,
                memory_type=MemoryType.SEMANTIC,
                reasoning="new", raw_response="{}",
            ),
            0.005,
        ))

        # Run for tenant A only
        result = await service.run("mt_a", "u1")
        assert result.counts.add == 1

        # Tenant B's L2 untouched
        b_l2 = await pg.fetch(
            "SELECT status FROM l2_buffer WHERE tenant_id='mt_b' AND user_id='u1'"
        )
        assert all(r["status"] == "pending" for r in b_l2)

        # Tenant B has no memories
        b_mem = await pg.fetch(
            "SELECT id FROM memories WHERE tenant_id='mt_b' AND user_id='u1'"
        )
        assert len(b_mem) == 0

        # Tenant A has exactly one
        a_mem = await pg.fetch(
            "SELECT content FROM memories WHERE tenant_id='mt_a' AND user_id='u1'"
        )
        assert len(a_mem) == 1
        assert "TenantA" in a_mem[0]["content"]
    finally:
        for table in ("memory_edges", "memories", "l2_buffer", "consolidation_runs"):
            for tid in ("mt_a", "mt_b"):
                await pg.execute(f"DELETE FROM {table} WHERE tenant_id=$1", tid)
        await pg.close()
        await o.close()
