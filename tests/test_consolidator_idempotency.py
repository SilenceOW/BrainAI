import json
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


@pytest.fixture
async def setup():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=OPENROUTER_KEY)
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
    dispatcher = ActionDispatcher(layer_router, pg, o, norm)
    miner = SkillMiner(l3, l4, l5, o)
    service = ConsolidatorService(
        l2=l2,
        clusterer=ClusteringService(),
        classifier=classifier,
        dispatcher=dispatcher,
        skill_miner=miner,
        db=pg, embedder=o,
    )
    for table in ("memory_edges", "memories", "l2_buffer", "consolidation_runs"):
        await pg.execute(f"DELETE FROM {table} WHERE tenant_id='idem_t'")
    yield service, classifier, pg, o, l2
    for table in ("memory_edges", "memories", "l2_buffer", "consolidation_runs"):
        await pg.execute(f"DELETE FROM {table} WHERE tenant_id='idem_t'")
    await pg.close()
    await o.close()


@pytest.mark.asyncio
async def test_two_runs_back_to_back_second_is_zero(setup):
    service, classifier, pg, o, l2 = setup
    cand = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="works at TestCo",
        metadata={}, initial_confidence=0.9, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    await l2.insert(cand, "idem_t", "idem_u", "c")
    classifier.classify = AsyncMock(return_value=(
        ActionDecision(
            action=ConsolidationAction.ADD, target_id=None,
            new_content="works at TestCo", memory_type=MemoryType.SEMANTIC,
            reasoning="new", raw_response="{}",
        ),
        0.005,
    ))

    first = await service.run("idem_t", "idem_u")
    assert first.counts.add == 1

    # No new L2 inserted
    second = await service.run("idem_t", "idem_u")
    assert second.status == "success"
    assert second.items_classified == 0
    assert second.counts.add == 0


@pytest.mark.asyncio
async def test_classifier_exception_increments_l2_retry_counter(setup):
    service, classifier, pg, o, l2 = setup
    cand = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="something problematic",
        metadata={}, initial_confidence=0.9, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    cid = await l2.insert(cand, "idem_t", "idem_u", "c")
    classifier.classify = AsyncMock(side_effect=RuntimeError("boom"))

    result = await service.run("idem_t", "idem_u")
    assert result.counts.failed >= 1

    row = await pg.fetchrow(
        "SELECT status, metadata FROM l2_buffer WHERE id=$1", cid,
    )
    assert row["status"] == "pending"  # still pending — retry < 3
    md = row["metadata"]
    if isinstance(md, str):
        md = json.loads(md)
    assert md.get("consolidation_retry_count") == 1


@pytest.mark.asyncio
async def test_three_failures_mark_l2_discarded(setup):
    service, classifier, pg, o, l2 = setup
    cand = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="bad fact",
        metadata={}, initial_confidence=0.9, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    cid = await l2.insert(cand, "idem_t", "idem_u", "c")
    classifier.classify = AsyncMock(side_effect=RuntimeError("boom"))

    for _ in range(3):
        await service.run("idem_t", "idem_u")

    row = await pg.fetchrow(
        "SELECT status FROM l2_buffer WHERE id=$1", cid,
    )
    assert row["status"] == "discarded"
