import json
import os
from datetime import datetime
from uuid import uuid4

import pytest

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import (
    ActionDecision, Cluster, ConsolidationAction, EntityNormalization,
    L2Item, L2Status, Memory, MemoryType,
)
from brainai_core.layers.l3_episodic import L3EpisodicStore
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore
from brainai_core.layers.l6_prospective import L6ProspectiveStore
from brainai_core.services.consolidation.dispatcher import ActionDispatcher
from brainai_core.services.consolidation.entity import EntityNormalizer
from brainai_core.services.layer_router import LayerRouter

DATABASE_URL = os.environ["DATABASE_URL"]
OPENROUTER_KEY = os.environ["OPENROUTER_API_KEY"]


class _StubNormalizer:
    async def normalize(self, content: str) -> EntityNormalization:
        return EntityNormalization(
            canonical_entity="testent",
            entity_variants=["TestEnt"],
            cost_usd=0.0,
        )


@pytest.fixture
async def dispatcher_fixture():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=OPENROUTER_KEY)
    # Layer stores still constructed locally — they're inputs to LayerRouter.
    l3 = L3EpisodicStore(pg)
    l4 = L4SemanticStore(pg, o)
    l5 = L5SkillsStore(pg)
    l6 = L6ProspectiveStore(pg)
    norm = _StubNormalizer()  # type: ignore[assignment]
    layer_router = LayerRouter(l3=l3, l4=l4, l5=l5, l6=l6)
    d = ActionDispatcher(layer_router, pg, o, norm)
    # cleanup
    await pg.execute("DELETE FROM memory_edges WHERE tenant_id='disp_t' OR from_id IN (SELECT id FROM memories WHERE tenant_id='disp_t')")
    await pg.execute("DELETE FROM memories WHERE tenant_id='disp_t'")
    await pg.execute("DELETE FROM l2_buffer WHERE tenant_id='disp_t'")
    yield d, pg, o
    await pg.execute("DELETE FROM memory_edges WHERE tenant_id='disp_t' OR from_id IN (SELECT id FROM memories WHERE tenant_id='disp_t')")
    await pg.execute("DELETE FROM memories WHERE tenant_id='disp_t'")
    await pg.execute("DELETE FROM l2_buffer WHERE tenant_id='disp_t'")
    await pg.close()
    await o.close()


def _make_cluster(content: str, mtype: MemoryType = MemoryType.SEMANTIC) -> Cluster:
    item = L2Item(
        id=uuid4(), tenant_id="disp_t", user_id="disp_u", chat_id="c",
        candidate_type=mtype, content=content,
        embedding=[0.0] * 1536, metadata={}, emotional_weight=0.0,
        initial_confidence=0.9, current_confidence=0.9,
        reinforcement_count=0, is_correction=False,
        created_at=datetime.utcnow(), last_reinforced_at=None,
        expires_at=datetime.utcnow(), status=L2Status.PENDING,
    )
    return Cluster(items=[item], centroid=[0.0] * 1536,
                   memory_type=mtype, max_reinforcement=0)


@pytest.mark.asyncio
async def test_add_inserts_semantic_memory(dispatcher_fixture):
    d, pg, o = dispatcher_fixture
    cluster = _make_cluster("works at TestEnt as CTO")
    decision = ActionDecision(
        action=ConsolidationAction.ADD, target_id=None,
        new_content="works at TestEnt as CTO",
        memory_type=MemoryType.SEMANTIC, reasoning="new",
        raw_response="{}",
    )
    new_mem, action = await d.apply(decision, cluster, "disp_t", "disp_u")
    assert action == ConsolidationAction.ADD
    assert new_mem is not None
    assert new_mem.canonical_entity == "testent"
    assert "TestEnt" in new_mem.entity_variants

    rows = await pg.fetch(
        "SELECT * FROM memories WHERE tenant_id='disp_t' AND user_id='disp_u'"
    )
    assert len(rows) == 1
    assert rows[0]["memory_type"] == "semantic"
    assert rows[0]["content"] == "works at TestEnt as CTO"
    assert rows[0]["valid_at"] is not None
    assert rows[0]["invalid_at"] is None


@pytest.mark.asyncio
async def test_reinforce_bumps_confidence_and_count(dispatcher_fixture):
    d, pg, o = dispatcher_fixture
    # Pre-seed an existing memory
    existing_id = uuid4()
    emb = await o.embed("works at TestEnt")
    emb_str = "[" + ",".join(str(x) for x in emb) + "]"
    await pg.execute(
        """INSERT INTO memories (id, tenant_id, user_id, memory_type, content, embedding,
                                 confidence, significance, source, valid_at, canonical_entity)
           VALUES ($1, 'disp_t', 'disp_u', 'semantic', 'works at TestEnt', $2::vector,
                   0.8, 0.7, 'direct', NOW(), 'testent')""",
        existing_id, emb_str,
    )
    cluster = _make_cluster("works at TestEnt")
    decision = ActionDecision(
        action=ConsolidationAction.REINFORCE, target_id=existing_id,
        new_content=None, memory_type=None,
        reasoning="duplicate", raw_response="{}",
    )
    new_mem, action = await d.apply(decision, cluster, "disp_t", "disp_u")
    assert action == ConsolidationAction.REINFORCE
    assert new_mem is None  # no new row

    row = await pg.fetchrow("SELECT confidence, reference_count, source_l2_ids FROM memories WHERE id=$1", existing_id)
    assert row["reference_count"] == 1
    assert row["confidence"] == pytest.approx(0.85, abs=1e-4)
    assert len(row["source_l2_ids"]) >= 1
