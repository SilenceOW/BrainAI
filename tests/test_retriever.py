import os
import pytest
import pytest_asyncio
from datetime import datetime
from uuid import uuid4

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import (
    L2Candidate, Memory, MemoryType, RetrieveRequest,
)
from brainai_core.layers.l2_short_term import L2ShortTermBuffer
from brainai_core.layers.l3_episodic import L3EpisodicStore
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore
from brainai_core.layers.l6_prospective import L6ProspectiveStore
from brainai_core.services.rerank import DeepSeekReranker
from brainai_core.services.retriever import RetrieverService

DATABASE_URL = os.environ["DATABASE_URL"]
OPENROUTER_KEY = os.environ["OPENROUTER_API_KEY"]


@pytest_asyncio.fixture
async def retriever_setup():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=OPENROUTER_KEY)
    await pg.execute("DELETE FROM memories WHERE tenant_id='test_t'")
    await pg.execute("DELETE FROM l2_buffer WHERE tenant_id='test_t'")
    l2 = L2ShortTermBuffer(pg, o)
    l3 = L3EpisodicStore(pg)
    l4 = L4SemanticStore(pg, o)
    l5 = L5SkillsStore(pg)
    l6 = L6ProspectiveStore(pg)
    rer = DeepSeekReranker(o)
    retriever = RetrieverService(l2, l3, l4, l5, l6, rer, o, pg)

    # Pre-seed: a current job fact
    emb = await o.embed("works at Alles as CTO")
    mem = Memory(
        id=uuid4(), tenant_id="test_t", user_id="test_u",
        memory_type=MemoryType.SEMANTIC,
        content="works at Alles as CTO", embedding=emb,
        confidence=0.95, significance=0.85, source="direct",
        created_at=datetime.utcnow(),
        valid_at=datetime(2025, 4, 1), invalid_at=None, expired_at=None,
        updated_at=datetime.utcnow(),
        canonical_entity="Alles", entity_variants=["Alles", "Alles Inc", "Алес"],
        metadata={"fact_type": "project"},
        last_referenced=None, reference_count=0, is_active=True, source_l2_ids=[],
    )
    await l4.insert(mem)

    yield {
        "retriever": retriever, "pg": pg, "o": o,
    }
    await pg.execute("DELETE FROM memories WHERE tenant_id='test_t'")
    await pg.execute("DELETE FROM l2_buffer WHERE tenant_id='test_t'")
    await pg.close()
    await o.close()


@pytest.mark.asyncio
async def test_retrieve_returns_seeded_fact(retriever_setup):
    req = RetrieveRequest(
        tenant_id="test_t", user_id="test_u",
        query="where do I work",
        k=5,
    )
    result = await retriever_setup["retriever"].retrieve(req)
    assert len(result.memories) >= 1
    contents = [m.content for m in result.memories]
    assert any("Alles" in c for c in contents)
    assert result.cost_usd >= 0
    assert result.latency_ms > 0


@pytest.mark.asyncio
async def test_retrieve_cold_start_returns_empty(retriever_setup):
    req = RetrieveRequest(
        tenant_id="test_t", user_id="cold_user_no_data",
        query="anything",
        k=5,
    )
    result = await retriever_setup["retriever"].retrieve(req)
    assert result.memories == []


@pytest.mark.asyncio
async def test_retrieve_entity_variant_query(retriever_setup):
    req = RetrieveRequest(
        tenant_id="test_t", user_id="test_u",
        query="чем занимается Алес",
        k=5,
    )
    result = await retriever_setup["retriever"].retrieve(req)
    contents = [m.content for m in result.memories]
    assert any("Alles" in c for c in contents)
