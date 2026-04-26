import os
import pytest
import pytest_asyncio
from datetime import datetime
from uuid import uuid4

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import L2Candidate, MemoryType
from brainai_core.layers.l2_short_term import L2ShortTermBuffer

DATABASE_URL = os.environ["DATABASE_URL"]
OPENROUTER_KEY = os.environ["OPENROUTER_API_KEY"]


@pytest_asyncio.fixture
async def buffer():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=OPENROUTER_KEY)
    # Cleanup test data
    await pg.execute("DELETE FROM l2_buffer WHERE tenant_id = 'test_t' AND user_id = 'test_u'")
    yield L2ShortTermBuffer(pg, o)
    await pg.execute("DELETE FROM l2_buffer WHERE tenant_id = 'test_t' AND user_id = 'test_u'")
    await pg.close()
    await o.close()


@pytest.mark.asyncio
async def test_insert_creates_row(buffer):
    cand = L2Candidate(
        candidate_type=MemoryType.SEMANTIC,
        content="works at Alles",
        metadata={},
        initial_confidence=0.9,
        emotional_weight=0.3,
        is_correction=False,
        source_message_id=None,
    )
    l2_id = await buffer.insert(cand, "test_t", "test_u", "test_chat")
    items = await buffer.get_pending("test_t", "test_u")
    assert len(items) == 1
    assert items[0].id == l2_id
    assert items[0].content == "works at Alles"
    assert items[0].current_confidence == pytest.approx(0.9)
    assert items[0].reinforcement_count == 0


@pytest.mark.asyncio
async def test_reinforce_increments_counter(buffer):
    cand = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="works at Alles",
        metadata={}, initial_confidence=0.8, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    l2_id = await buffer.insert(cand, "test_t", "test_u", "test_chat")
    await buffer.reinforce(l2_id)
    items = await buffer.get_pending("test_t", "test_u")
    assert len(items) == 1
    assert items[0].reinforcement_count == 1
    assert items[0].current_confidence == pytest.approx(0.85)


@pytest.mark.asyncio
async def test_insert_reinforces_near_duplicate(buffer):
    """High cosine similarity (>= 0.95) → reinforces existing instead of new INSERT."""
    cand1 = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="works at Alles as CTO",
        metadata={}, initial_confidence=0.9, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    id1 = await buffer.insert(cand1, "test_t", "test_u", "test_chat")
    cand2 = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="works at Alles as CTO",  # exact dup
        metadata={}, initial_confidence=0.9, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    id2 = await buffer.insert(cand2, "test_t", "test_u", "test_chat")
    assert id1 == id2  # same row reinforced
    items = await buffer.get_pending("test_t", "test_u")
    assert len(items) == 1
    assert items[0].reinforcement_count >= 1


@pytest.mark.asyncio
async def test_insert_creates_new_for_distinct_content(buffer):
    """Low cosine (< 0.75) → independent rows."""
    c1 = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="works at Alles as CTO",
        metadata={}, initial_confidence=0.9, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    c2 = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="lives in Berlin since 2020",
        metadata={}, initial_confidence=0.9, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    id1 = await buffer.insert(c1, "test_t", "test_u", "test_chat")
    id2 = await buffer.insert(c2, "test_t", "test_u", "test_chat")
    assert id1 != id2
    items = await buffer.get_pending("test_t", "test_u")
    assert len(items) == 2
