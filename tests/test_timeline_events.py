"""TDD tests for GET /v1/memories/{user_id}/timeline/events.

Seeds memories via direct SQL (zero-embedding vector) to avoid OpenRouter
dependency. The timeline/events endpoint only reads existing rows — no LLM
calls needed.

Test cases:
  1. Empty user → empty events.
  2. Single active memory → 1 'created' event.
  3. Invalidated memory → 2 events (created + retracted), chronological order.
  4. since= filter → excludes events before the cutoff.
  5. Events ordered by timestamp ascending.
"""

import os
from datetime import datetime, timezone
from uuid import uuid4

import pytest
import pytest_asyncio
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_api.app import app
from brainai_api.auth import hash_api_key

DATABASE_URL = os.environ["DATABASE_URL"]

TENANT_ID = "test_tl_events"
API_KEY = "brainai_tl_events_test_xyz"
USER_ID = "tl_events_user"

HEADERS = {"Authorization": f"Bearer {API_KEY}"}

# Zero-vector for memories that don't need semantic search
_ZERO_VEC = "[" + ",".join(["0"] * 1536) + "]"


# ─── Fixture ────────────────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def pg_setup():
    """Create tenant + clean memories; yield pg; teardown."""
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()

    await pg.execute(
        "INSERT INTO tenants (id, name, api_key_hash) "
        "VALUES ($1, $2, $3) ON CONFLICT (id) DO UPDATE SET api_key_hash=$3",
        TENANT_ID, "tl_events_tenant", hash_api_key(API_KEY),
    )
    await pg.execute("DELETE FROM memories WHERE tenant_id=$1", TENANT_ID)

    yield pg

    await pg.execute("DELETE FROM memories WHERE tenant_id=$1", TENANT_ID)
    await pg.execute("DELETE FROM tenants WHERE id=$1", TENANT_ID)
    await pg.close()


# ─── Helpers ────────────────────────────────────────────────────────────────

async def _sql_insert_memory(
    pg: PostgresAdapter,
    *,
    content: str,
    valid_at: datetime | None = None,
    invalid_at: datetime | None = None,
    created_at: datetime | None = None,
    memory_type: str = "semantic",
) -> str:
    """Insert a memory row directly and return its UUID string."""
    mid = uuid4()
    now = created_at or datetime.utcnow()
    await pg.execute(
        """
        INSERT INTO memories (
            id, tenant_id, user_id, memory_type, content, embedding,
            confidence, significance, source,
            created_at, updated_at, valid_at, invalid_at, is_active
        ) VALUES (
            $1, $2, $3, $4::memory_type, $5, $6::vector,
            0.9, 0.7, 'direct',
            $7, $7, $8, $9, TRUE
        )
        """,
        mid, TENANT_ID, USER_ID, memory_type, content, _ZERO_VEC,
        now, valid_at, invalid_at,
    )
    return str(mid)


async def _get_events(ac: AsyncClient, params: dict | None = None):
    return await ac.get(
        f"/v1/memories/{USER_ID}/timeline/events",
        headers=HEADERS,
        params=params or {},
    )


# ─── Test 1: empty user → empty events list ─────────────────────────────────

@pytest.mark.asyncio
async def test_empty_user_returns_empty_events(pg_setup):
    """No memories for this user → events list is empty, status 200."""
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await _get_events(ac)

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["user_id"] == USER_ID
    assert body["events"] == []


# ─── Test 2: single active memory → 1 'created' event ───────────────────────

@pytest.mark.asyncio
async def test_single_active_memory_returns_one_created_event(pg_setup):
    """A single active memory emits exactly one 'created' event."""
    pg = pg_setup
    mid = await _sql_insert_memory(
        pg,
        content="Маша учится в МФТИ",
        valid_at=datetime(2025, 9, 1, tzinfo=timezone.utc),
        invalid_at=None,
    )

    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await _get_events(ac)

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["user_id"] == USER_ID

    events = body["events"]
    assert len(events) == 1, f"Expected 1 event, got {len(events)}: {events}"

    ev = events[0]
    assert ev["event_type"] == "created"
    assert ev["memory_id"] == mid
    assert "memory" in ev
    assert ev["memory"]["content"] == "Маша учится в МФТИ"
    assert ev["timestamp"] is not None
    assert ev["transaction_time"] is not None


# ─── Test 3: invalidated memory → 2 events in order ────────────────────────

@pytest.mark.asyncio
async def test_invalidated_memory_returns_created_and_retracted_events(pg_setup):
    """An invalidated memory emits 'created' then 'retracted' in chronological order."""
    pg = pg_setup
    mid = await _sql_insert_memory(
        pg,
        content="Маша работает в стартапе",
        valid_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
        invalid_at=datetime(2025, 12, 1, 10, 0, tzinfo=timezone.utc),
    )

    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await _get_events(ac)

    assert r.status_code == 200, r.text
    body = r.json()
    events = body["events"]

    assert len(events) == 2, f"Expected 2 events, got {len(events)}: {events}"
    types = [e["event_type"] for e in events]
    assert types == ["created", "retracted"], (
        f"Expected ['created', 'retracted'] in chronological order, got {types}"
    )

    for ev in events:
        assert ev["memory_id"] == mid

    # Retracted event: memory status must reflect invalidation
    retracted_ev = next(e for e in events if e["event_type"] == "retracted")
    assert retracted_ev["memory"]["status"] in ("invalidated", "expired")

    # Chronological sanity: created ts <= retracted ts
    created_ev = next(e for e in events if e["event_type"] == "created")
    ts_created = datetime.fromisoformat(created_ev["timestamp"])
    ts_retracted = datetime.fromisoformat(retracted_ev["timestamp"])
    assert ts_created <= ts_retracted, (
        f"created timestamp {ts_created} must be <= retracted {ts_retracted}"
    )


# ─── Test 4: since= filter ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_since_filter_excludes_old_events(pg_setup):
    """since=2025-01-01 excludes 'created' events whose timestamp is before that date."""
    pg = pg_setup
    old_id = await _sql_insert_memory(
        pg,
        content="старая заметка",
        valid_at=datetime(2024, 3, 1, tzinfo=timezone.utc),
        invalid_at=None,
    )
    recent_id = await _sql_insert_memory(
        pg,
        content="свежая заметка",
        valid_at=datetime(2025, 6, 1, tzinfo=timezone.utc),
        invalid_at=None,
    )

    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await _get_events(ac, {"since": "2025-01-01T00:00:00Z"})

    assert r.status_code == 200, r.text
    body = r.json()
    events = body["events"]

    # Recent memory's created event must appear
    recent_event_ids = {e["memory_id"] for e in events if e["event_type"] == "created"}
    assert recent_id in recent_event_ids, (
        "Recent memory event should pass since= filter"
    )

    # Old memory's created event (valid_at=2024) should be excluded
    old_created_events = [
        e for e in events
        if e["memory_id"] == old_id and e["event_type"] == "created"
    ]
    assert old_created_events == [], (
        "Old created event (2024) should be excluded by since=2025-01-01"
    )


# ─── Test 5: events ordered by timestamp ascending ──────────────────────────

@pytest.mark.asyncio
async def test_events_are_ordered_by_timestamp_ascending(pg_setup):
    """Events from multiple memories must be sorted by timestamp ascending."""
    pg = pg_setup

    # Insert three memories with distinct valid_at (used as created event timestamp)
    await _sql_insert_memory(
        pg, content="fact C",
        valid_at=datetime(2025, 3, 1, tzinfo=timezone.utc),
    )
    await _sql_insert_memory(
        pg, content="fact A",
        valid_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
    )
    await _sql_insert_memory(
        pg, content="fact B",
        valid_at=datetime(2025, 2, 1, tzinfo=timezone.utc),
    )

    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await _get_events(ac)

    assert r.status_code == 200, r.text
    events = r.json()["events"]
    assert len(events) >= 3

    timestamps = [e["timestamp"] for e in events]
    assert timestamps == sorted(timestamps), (
        f"Events not in ascending timestamp order: {timestamps}"
    )
