"""Full bitemporal scenarios across 5 leak paths.
Scenarios:
  A — Default (None, False): invalidated excluded
  B — include_invalidated=True: full history returned
  C — as_of=T: snapshot at time T
"""

import os
from datetime import datetime
from uuid import uuid4

import pytest
import pytest_asyncio

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import (
    Memory, MemoryStatus, MemoryType, RetrieveRequest,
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

TENANT = "test_bitemp"
USER = "test_u"


def _make_memory(content, emb, *, valid_at=None, invalid_at=None,
                 canonical_entity=None, entity_variants=None,
                 memory_type=MemoryType.SEMANTIC,
                 metadata=None) -> Memory:
    return Memory(
        id=uuid4(), tenant_id=TENANT, user_id=USER,
        memory_type=memory_type,
        content=content, embedding=emb,
        confidence=0.9, significance=0.7, source="direct",
        created_at=datetime.utcnow(),
        valid_at=valid_at, invalid_at=invalid_at, expired_at=None,
        updated_at=datetime.utcnow(),
        canonical_entity=canonical_entity,
        entity_variants=entity_variants or [],
        metadata=metadata or {},
        last_referenced=None, reference_count=0, is_active=True,
        source_l2_ids=[],
    )


@pytest_asyncio.fixture
async def bitemp_setup():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=OPENROUTER_KEY)
    await pg.execute(f"DELETE FROM memories WHERE tenant_id='{TENANT}'")
    l2 = L2ShortTermBuffer(pg, o)
    l3 = L3EpisodicStore(pg)
    l4 = L4SemanticStore(pg, o)
    l5 = L5SkillsStore(pg)
    l6 = L6ProspectiveStore(pg)
    rer = DeepSeekReranker(o)
    retriever = RetrieverService(l2, l3, l4, l5, l6, rer, o, pg)
    yield {"retriever": retriever, "pg": pg, "o": o, "l4": l4, "l6": l6}
    await pg.execute(f"DELETE FROM memories WHERE tenant_id='{TENANT}'")
    await pg.close()
    await o.close()


@pytest.mark.asyncio
async def test_entity_boost_excludes_invalidated_by_default(bitemp_setup):
    """Scenario A: entity-boost path must filter invalidated facts.

    The entity_boost leak requires:
    1. An ACTIVE record with canonical_entity="ОГЭ" → makes it into
       _vector_search candidates → _entity_boost detects "ОГЭ" variant → calls
       find_by_canonical_entity("ОГЭ", ...).
    2. An INVALIDATED record ALSO with canonical_entity="ОГЭ" → without
       bitemporal filtering in find_by_canonical_entity, the invalidated record
       leaks into the results.
    """
    o = bitemp_setup["o"]
    l4 = bitemp_setup["l4"]

    emb = await o.embed("готовится к ОГЭ")
    # Active record with canonical_entity="ОГЭ": will appear in candidates,
    # triggering entity_boost for "ОГЭ".
    active = _make_memory(
        "Маша сдала ОГЭ успешно", emb,
        valid_at=datetime(2026, 4, 1), invalid_at=None,
        canonical_entity="ОГЭ", entity_variants=["ОГЭ", "OGE"],
    )
    # Invalidated record with SAME canonical_entity="ОГЭ" — ghost fact.
    invalidated = _make_memory(
        "Маша готовится к ОГЭ (устарело)", emb,
        valid_at=datetime(2026, 3, 1),
        invalid_at=datetime(2026, 4, 1),
        canonical_entity="ОГЭ", entity_variants=["ОГЭ", "OGE"],
    )
    await l4.insert(active)
    await l4.insert(invalidated)

    req = RetrieveRequest(
        tenant_id=TENANT, user_id=USER,
        query="готовится к ОГЭ",
        k=10,
    )
    result = await bitemp_setup["retriever"].retrieve(req)
    contents = [m.content for m in result.memories]
    assert "Маша готовится к ОГЭ (устарело)" not in contents, \
        "Invalidated fact leaked via entity_boost path"


@pytest.mark.asyncio
async def test_graph_expand_excludes_invalidated_by_default(bitemp_setup):
    """Scenario A: graph_expand must not surface invalidated facts via edges."""
    o = bitemp_setup["o"]
    l4 = bitemp_setup["l4"]
    pg = bitemp_setup["pg"]

    emb = await o.embed("works at company X")
    old = _make_memory(
        "Andrey works at Alles", emb,
        valid_at=datetime(2026, 1, 1),
        invalid_at=datetime(2026, 4, 1),
        canonical_entity="Alles",
    )
    new = _make_memory(
        "Andrey works at NewCo", emb,
        valid_at=datetime(2026, 4, 1), invalid_at=None,
        canonical_entity="NewCo",
    )
    await l4.insert(old)
    await l4.insert(new)
    # Edge: new evolved_from old
    await pg.execute(
        """
        INSERT INTO memory_edges (from_id, to_id, edge_type, tenant_id, created_at)
        VALUES ($1, $2, 'evolved_from', $3, NOW())
        """,
        new.id, old.id, TENANT,
    )

    req = RetrieveRequest(
        tenant_id=TENANT, user_id=USER, query="where does Andrey work", k=10,
    )
    result = await bitemp_setup["retriever"].retrieve(req)
    contents = [m.content for m in result.memories]
    assert "Andrey works at Alles" not in contents, \
        "Invalidated fact leaked via _graph_expand path"


@pytest.mark.asyncio
async def test_get_active_goals_excludes_retracted(bitemp_setup):
    """Scenario A: L6.get_active_goals must filter invalidated prospective goals."""
    o = bitemp_setup["o"]
    l6 = bitemp_setup["l6"]
    pg = bitemp_setup["pg"]

    emb = await o.embed("planning to do X")
    active_goal = _make_memory(
        "сдать ЕГЭ по математике", emb,
        memory_type=MemoryType.PROSPECTIVE,
        valid_at=datetime(2026, 4, 1), invalid_at=None,
    )
    retracted_goal = _make_memory(
        "сдать ОГЭ", emb,
        memory_type=MemoryType.PROSPECTIVE,
        valid_at=datetime(2026, 3, 1),
        invalid_at=datetime(2026, 4, 1),
    )
    for m in (active_goal, retracted_goal):
        emb_str = "[" + ",".join(str(x) for x in m.embedding) + "]"
        await pg.execute(
            """
            INSERT INTO memories (id, tenant_id, user_id, memory_type, content,
                embedding, confidence, significance, source, created_at,
                valid_at, invalid_at, updated_at, is_active)
            VALUES ($1, $2, $3, 'prospective', $4, $5::vector,
                    $6, $7, $8, $9, $10, $11, $12, TRUE)
            """,
            m.id, TENANT, USER, m.content, emb_str,
            m.confidence, m.significance, m.source, m.created_at,
            m.valid_at, m.invalid_at, m.updated_at,
        )

    goals = await l6.get_active_goals(TENANT, USER)
    contents = [g.content for g in goals]
    assert "сдать ЕГЭ по математике" in contents
    assert "сдать ОГЭ" not in contents, \
        "Retracted prospective goal leaked"


@pytest.mark.asyncio
async def test_include_invalidated_returns_all_with_correct_status(bitemp_setup):
    """Scenario B: include_invalidated=True returns active AND invalidated.
    Each memory must have correct .status property."""
    o = bitemp_setup["o"]
    l4 = bitemp_setup["l4"]

    emb = await o.embed("test fact")
    active = _make_memory(
        "active fact A", emb,
        valid_at=datetime(2026, 4, 1), invalid_at=None,
        canonical_entity="X",
    )
    invalidated = _make_memory(
        "invalidated fact B", emb,
        valid_at=datetime(2026, 3, 1),
        invalid_at=datetime(2026, 4, 1),
        canonical_entity="X",
    )
    await l4.insert(active)
    await l4.insert(invalidated)

    req = RetrieveRequest(
        tenant_id=TENANT, user_id=USER,
        query="fact about X", k=10,
        include_invalidated=True,
    )
    result = await bitemp_setup["retriever"].retrieve(req)
    statuses = {m.content: m.status for m in result.memories}
    assert "active fact A" in statuses
    assert "invalidated fact B" in statuses
    assert statuses["active fact A"] == MemoryStatus.ACTIVE
    assert statuses["invalidated fact B"] == MemoryStatus.INVALIDATED


@pytest.mark.asyncio
async def test_as_of_returns_state_at_timestamp(bitemp_setup):
    """Scenario C: as_of=T returns facts that were active at T."""
    o = bitemp_setup["o"]
    l4 = bitemp_setup["l4"]

    emb = await o.embed("temporal fact")
    m = _make_memory(
        "fact valid Jan to mid-March", emb,
        valid_at=datetime(2026, 1, 1),
        invalid_at=datetime(2026, 3, 15),
        canonical_entity="temporal",
    )
    await l4.insert(m)

    # Query as_of inside the valid window
    req_inside = RetrieveRequest(
        tenant_id=TENANT, user_id=USER,
        query="temporal", k=10,
        as_of=datetime(2026, 2, 1),
    )
    result_inside = await bitemp_setup["retriever"].retrieve(req_inside)
    contents = [m.content for m in result_inside.memories]
    assert "fact valid Jan to mid-March" in contents, \
        "as_of inside valid window should return the fact"

    # Query as_of after the valid window
    req_after = RetrieveRequest(
        tenant_id=TENANT, user_id=USER,
        query="temporal", k=10,
        as_of=datetime(2026, 4, 1),
    )
    result_after = await bitemp_setup["retriever"].retrieve(req_after)
    contents_after = [m.content for m in result_after.memories]
    assert "fact valid Jan to mid-March" not in contents_after, \
        "as_of after invalidation should exclude the fact"


@pytest.mark.asyncio
async def test_list_timeline_returns_chronological_history(bitemp_setup):
    """list_timeline returns memories ordered created_at DESC, includes invalidated by default."""
    import asyncio
    o = bitemp_setup["o"]
    l4 = bitemp_setup["l4"]

    emb = await o.embed("timeline test")
    inserted = []
    for i, content in enumerate(["fact 1", "fact 2", "fact 3"]):
        m = _make_memory(
            content, emb,
            valid_at=datetime(2026, 4, i + 1),
            invalid_at=None if i < 2 else datetime(2026, 5, 1),
        )
        await l4.insert(m)
        inserted.append(m)
        await asyncio.sleep(0.01)  # ensure distinct created_at

    retriever = bitemp_setup["retriever"]
    result = await retriever.list_timeline(
        tenant_id=TENANT, user_id=USER,
        from_dt=datetime(2026, 1, 1),
        to_dt=datetime(2026, 12, 31),
        memory_types=None,
        include_invalidated=True,
        limit=100,
    )
    assert len(result) == 3
    # Sorted DESC by created_at (most recent first)
    timestamps = [m.created_at for m in result]
    assert timestamps == sorted(timestamps, reverse=True)
    # Mix of statuses
    statuses = {m.status for m in result}
    assert MemoryStatus.ACTIVE in statuses
    assert MemoryStatus.INVALIDATED in statuses


@pytest.mark.asyncio
async def test_list_timeline_cross_tenant_isolation(bitemp_setup):
    """Timeline service must not return data from other tenants."""
    o = bitemp_setup["o"]
    l4 = bitemp_setup["l4"]
    pg = bitemp_setup["pg"]
    retriever = bitemp_setup["retriever"]

    emb = await o.embed("isolation test")
    mine = _make_memory(
        "my fact", emb,
        valid_at=datetime(2026, 4, 1), invalid_at=None,
    )
    await l4.insert(mine)

    other_id = uuid4()
    other_emb_str = "[" + ",".join(str(x) for x in emb) + "]"
    await pg.execute(
        """
        INSERT INTO memories (id, tenant_id, user_id, memory_type, content,
            embedding, confidence, significance, source, created_at,
            valid_at, invalid_at, updated_at, is_active)
        VALUES ($1, 'other_tenant', $2, 'semantic', $3, $4::vector,
                0.9, 0.7, 'direct', NOW(),
                '2026-04-01'::timestamptz, NULL, NOW(), TRUE)
        """,
        other_id, USER, "OTHER tenant fact", other_emb_str,
    )

    result = await retriever.list_timeline(
        tenant_id=TENANT, user_id=USER,
        from_dt=None, to_dt=None, memory_types=None,
        include_invalidated=True, limit=100,
    )
    contents = [m.content for m in result]
    assert "my fact" in contents
    assert "OTHER tenant fact" not in contents

    await pg.execute("DELETE FROM memories WHERE tenant_id='other_tenant'")


@pytest.mark.asyncio
async def test_list_timeline_pagination(bitemp_setup):
    """Cursor-based pagination returns disjoint pages."""
    import asyncio
    o = bitemp_setup["o"]
    l4 = bitemp_setup["l4"]
    retriever = bitemp_setup["retriever"]

    emb = await o.embed("pagination test")
    for i in range(5):
        m = _make_memory(
            f"fact {i}", emb,
            valid_at=datetime(2026, 4, 1), invalid_at=None,
        )
        await l4.insert(m)
        await asyncio.sleep(0.01)

    page1 = await retriever.list_timeline(
        tenant_id=TENANT, user_id=USER,
        from_dt=None, to_dt=None, memory_types=None,
        include_invalidated=True, limit=2,
    )
    assert len(page1) == 2

    last = page1[-1]
    page2 = await retriever.list_timeline(
        tenant_id=TENANT, user_id=USER,
        from_dt=None, to_dt=None, memory_types=None,
        include_invalidated=True, limit=2,
        cursor_created_at=last.created_at, cursor_id=last.id,
    )
    assert len(page2) == 2

    ids_page1 = {m.id for m in page1}
    ids_page2 = {m.id for m in page2}
    assert ids_page1.isdisjoint(ids_page2), "Pages overlap"
