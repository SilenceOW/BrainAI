import json
import os
from datetime import datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import (
    ActionDecision, ConsolidationAction, EntityNormalization,
    L2Candidate, Memory, MemoryType,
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

    # Mock classifier — bypass LLM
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
    # cleanup
    for table in ("memory_edges", "memories", "l2_buffer", "consolidation_runs"):
        await pg.execute(f"DELETE FROM {table} WHERE tenant_id='run_t'")
    yield service, classifier, pg, o, l2
    for table in ("memory_edges", "memories", "l2_buffer", "consolidation_runs"):
        await pg.execute(f"DELETE FROM {table} WHERE tenant_id='run_t'")
    await pg.close()
    await o.close()


@pytest.mark.asyncio
async def test_run_empty_buffer_returns_success_zero_counts(setup):
    service, classifier, pg, o, l2 = setup
    result = await service.run("run_t", "run_u")
    assert result.status == "success"
    assert result.items_classified == 0
    assert result.counts.add == 0


@pytest.mark.asyncio
async def test_run_with_3_clusters_dispatches_each(setup):
    service, classifier, pg, o, l2 = setup
    # Insert 3 distinct facts into L2
    for content in ["works at TestCo", "lives in Berlin", "studies at MIT"]:
        cand = L2Candidate(
            candidate_type=MemoryType.SEMANTIC, content=content, metadata={},
            initial_confidence=0.9, emotional_weight=0.0, is_correction=False,
            source_message_id=None,
        )
        await l2.insert(cand, "run_t", "run_u", "c")

    # Mock classifier to return ADD for all 3
    add_response = lambda content: ActionDecision(
        action=ConsolidationAction.ADD, target_id=None,
        new_content=content, memory_type=MemoryType.SEMANTIC,
        reasoning="new", raw_response="{}",
    )
    classifier.classify = AsyncMock(side_effect=[
        (add_response("works at TestCo"), 0.005),
        (add_response("lives in Berlin"), 0.005),
        (add_response("studies at MIT"), 0.005),
    ])

    result = await service.run("run_t", "run_u")
    assert result.status == "success"
    assert result.counts.add == 3
    assert result.cost_usd > 0

    rows = await pg.fetch("SELECT content FROM memories WHERE tenant_id='run_t'")
    assert len(rows) == 3
    contents = sorted(r["content"] for r in rows)
    assert contents == ["lives in Berlin", "studies at MIT", "works at TestCo"]


@pytest.mark.asyncio
async def test_run_marks_l2_consolidated(setup):
    service, classifier, pg, o, l2 = setup
    cand = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="works at TestCo",
        metadata={}, initial_confidence=0.9, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    await l2.insert(cand, "run_t", "run_u", "c")

    classifier.classify = AsyncMock(return_value=(
        ActionDecision(
            action=ConsolidationAction.ADD, target_id=None,
            new_content="works at TestCo", memory_type=MemoryType.SEMANTIC,
            reasoning="new", raw_response="{}",
        ),
        0.005,
    ))

    await service.run("run_t", "run_u")
    rows = await pg.fetch(
        "SELECT status FROM l2_buffer WHERE tenant_id='run_t'"
    )
    assert all(r["status"] == "consolidated" for r in rows)


@pytest.mark.asyncio
async def test_run_skip_marks_l2_discarded(setup):
    service, classifier, pg, o, l2 = setup
    cand = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="hedged maybe possibly",
        metadata={}, initial_confidence=0.5, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    await l2.insert(cand, "run_t", "run_u", "c")
    classifier.classify = AsyncMock(return_value=(
        ActionDecision(
            action=ConsolidationAction.SKIP, target_id=None,
            new_content=None, memory_type=None,
            reasoning="hedged", raw_response="{}",
        ),
        0.001,
    ))
    result = await service.run("run_t", "run_u")
    assert result.counts.skip == 1
    rows = await pg.fetch(
        "SELECT status FROM l2_buffer WHERE tenant_id='run_t'"
    )
    assert all(r["status"] == "discarded" for r in rows)


@pytest.mark.asyncio
async def test_run_records_consolidation_runs_row(setup):
    service, classifier, pg, o, l2 = setup
    cand = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="something",
        metadata={}, initial_confidence=0.9, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    await l2.insert(cand, "run_t", "run_u", "c")
    classifier.classify = AsyncMock(return_value=(
        ActionDecision(
            action=ConsolidationAction.SKIP, target_id=None,
            new_content=None, memory_type=None,
            reasoning="x", raw_response="{}",
        ),
        0.001,
    ))
    result = await service.run("run_t", "run_u")
    rows = await pg.fetch(
        "SELECT * FROM consolidation_runs WHERE tenant_id='run_t' AND user_id='run_u'"
    )
    assert len(rows) == 1
    assert rows[0]["status"] == "success"
    assert rows[0]["skip_count"] == 1
    assert rows[0]["l2_processed"] == 1
