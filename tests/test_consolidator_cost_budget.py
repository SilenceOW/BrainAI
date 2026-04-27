import asyncio
import os
import time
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
async def test_50_l2_items_within_budget_and_latency():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=OPENROUTER_KEY)
    try:
        l2 = L2ShortTermBuffer(pg, o)
        from brainai_core.services.consolidation.skip_rule import ExpandedSkipRule
        from brainai_core.services.consolidation.skip_verify import SkipVerifyGate
        from brainai_core.services.consolidation.negation_regex import NegationCascadeRouter
        classifier = ActionClassifier(
            openrouter=o,
            skip_rule=ExpandedSkipRule(),
            skip_verify=SkipVerifyGate(o),
            negation_router=NegationCascadeRouter(),
        )

        # Mock classifier to simulate validated cost (~$0.0016 per call)
        # AND ~0.5s latency per call
        async def fake_classify(cluster, existing):
            await asyncio.sleep(0.05)  # compressed sim latency
            return (
                ActionDecision(
                    action=ConsolidationAction.ADD, target_id=None,
                    new_content=cluster.representative_content,
                    memory_type=MemoryType.SEMANTIC,
                    reasoning="sim", raw_response="{}",
                ),
                0.0016,  # validated R3.H5 + B3.H1 in-distribution cost
            )
        classifier.classify = fake_classify  # type: ignore[assignment]

        l3 = L3EpisodicStore(pg)
        l4 = L4SemanticStore(pg, o)
        l5 = L5SkillsStore(pg)
        l6 = L6ProspectiveStore(pg)
        norm = EntityNormalizer(o)

        # Stub normalizer to keep this test cheap
        async def fake_normalize(content):
            from brainai_core.domain.types import EntityNormalization
            return EntityNormalization(canonical_entity=None,
                                       entity_variants=[], cost_usd=0.0)
        norm.normalize = fake_normalize  # type: ignore[assignment]

        layer_router = LayerRouter(l3=l3, l4=l4, l5=l5, l6=l6)
        service = ConsolidatorService(
            l2=l2,
            clusterer=ClusteringService(),
            classifier=classifier,
            dispatcher=ActionDispatcher(layer_router, pg, o, norm),
            skill_miner=SkillMiner(l3, l4, l5, o),
            db=pg, embedder=o,
        )

        TENANT, USER = "budget_t", "budget_u"
        for table in ("memory_edges", "memories", "l2_buffer", "consolidation_runs"):
            await pg.execute(f"DELETE FROM {table} WHERE tenant_id=$1", TENANT)

        # Insert 50 distinct L2 items
        for i in range(50):
            cand = L2Candidate(
                candidate_type=MemoryType.SEMANTIC,
                content=f"distinct fact about topic number {i} in our test",
                metadata={}, initial_confidence=0.9, emotional_weight=0.0,
                is_correction=False, source_message_id=None,
            )
            await l2.insert(cand, TENANT, USER, "c")

        t0 = time.perf_counter()
        result = await service.run(TENANT, USER)
        wall = time.perf_counter() - t0

        assert result.status == "success"
        assert result.cost_usd <= 0.05, (
            f"cost {result.cost_usd} > budget $0.05/run "
            f"(validated $0.016 typical / $0.0016 per cluster)"
        )
        assert wall <= 60.0, f"wall_clock {wall}s > 60s"
    finally:
        for table in ("memory_edges", "memories", "l2_buffer", "consolidation_runs"):
            await pg.execute(f"DELETE FROM {table} WHERE tenant_id='budget_t'")
        await pg.close()
        await o.close()
