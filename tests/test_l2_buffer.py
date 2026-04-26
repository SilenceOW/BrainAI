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


import asyncio


@pytest.mark.asyncio
async def test_get_recent_for_retrieval(buffer):
    c = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="works at Alles",
        metadata={}, initial_confidence=0.9, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    l2_id = await buffer.insert(c, "test_t", "test_u", "test_chat")
    await buffer.reinforce(l2_id)
    recent = await buffer.get_recent_for_retrieval("test_t", "test_u", hours=6)
    assert len(recent) == 1
    assert recent[0].id == l2_id


@pytest.mark.asyncio
async def test_mark_consolidated_changes_status(buffer):
    c = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="works at Alles",
        metadata={}, initial_confidence=0.9, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    l2_id = await buffer.insert(c, "test_t", "test_u", "test_chat")
    await buffer.mark_consolidated([l2_id])
    pending = await buffer.get_pending("test_t", "test_u")
    assert len(pending) == 0


@pytest.mark.asyncio
async def test_apply_hourly_decay_lowers_confidence(buffer):
    c = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="works at Alles",
        metadata={}, initial_confidence=0.5, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    l2_id = await buffer.insert(c, "test_t", "test_u", "test_chat")
    # Manually backdate created_at to simulate 5h ago
    await buffer.db.execute(
        "UPDATE l2_buffer SET last_reinforced_at = NOW() - INTERVAL '5 hours' WHERE id = $1",
        l2_id,
    )
    n = await buffer.apply_hourly_decay()
    assert n >= 1
    items = await buffer.get_pending("test_t", "test_u")
    if items:
        assert items[0].current_confidence < 0.5
    # if confidence dropped below 0.2 → status='discarded' → not pending


@pytest.mark.asyncio
async def test_expire_due_marks_expired(buffer):
    c = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="forgettable fact",
        metadata={}, initial_confidence=0.3, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    l2_id = await buffer.insert(c, "test_t", "test_u", "test_chat")
    await buffer.db.execute(
        "UPDATE l2_buffer SET expires_at = NOW() - INTERVAL '1 hour' WHERE id = $1",
        l2_id,
    )
    n = await buffer.expire_due()
    assert n >= 1
    pending = await buffer.get_pending("test_t", "test_u")
    assert len(pending) == 0


@pytest.mark.asyncio
async def test_capacity_cap_raises(buffer):
    buffer.capacity = 2
    for i in range(2):
        c = L2Candidate(
            candidate_type=MemoryType.SEMANTIC, content=f"unique fact {i}",
            metadata={}, initial_confidence=0.9, emotional_weight=0.0,
            is_correction=False, source_message_id=None,
        )
        await buffer.insert(c, "test_t", "test_u", "test_chat")
    c3 = L2Candidate(
        candidate_type=MemoryType.SEMANTIC, content="a totally different third fact",
        metadata={}, initial_confidence=0.9, emotional_weight=0.0,
        is_correction=False, source_message_id=None,
    )
    from brainai_core.layers.l2_short_term import L2BufferCapacityError
    with pytest.raises(L2BufferCapacityError):
        await buffer.insert(c3, "test_t", "test_u", "test_chat")
