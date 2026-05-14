"""HTTP contract for GET /v1/brain/status.

Auth: endpoint is open (no Bearer token required) — see brain_status.py
docstring for rationale.

Isolation: uses FastAPI dependency override to inject a stub PostgresAdapter
so the test runs without a live database.  The stub raises on all queries,
exercising the _snapshot try/except fallback path (returns defaults).
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import AsyncClient, ASGITransport

from brainai_api.app import app
from brainai_api.deps import get_postgres


class _StubPg:
    """Minimal PostgresAdapter stub — every query raises, simulating missing tables."""

    async def fetchrow(self, query, *args):
        raise RuntimeError("table does not exist (stub)")

    async def fetch(self, query, *args):
        raise RuntimeError("table does not exist (stub)")


def _override_pg():
    return _StubPg()


@pytest.fixture(autouse=True)
def inject_stub_pg():
    """Replace get_postgres with stub for the duration of each test."""
    app.dependency_overrides[get_postgres] = _override_pg
    yield
    app.dependency_overrides.pop(get_postgres, None)


@pytest.mark.asyncio
async def test_brain_status_snapshot():
    """Default JSON response: snapshot of current state.

    When jobs/consolidation_runs tables are absent, _snapshot returns defaults.
    """
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        r = await ac.get("/v1/brain/status")
    assert r.status_code == 200
    body = r.json()
    assert "queue_depth" in body
    assert "last_consolidations" in body
    assert isinstance(body["last_consolidations"], list)
    # Defaults when DB tables missing
    assert body["queue_depth"] == 0
    assert body["last_consolidations"] == []


@pytest.mark.asyncio
async def test_brain_status_sse():
    """When Accept is text/event-stream, return SSE."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        async with ac.stream(
            "GET",
            "/v1/brain/status",
            headers={"Accept": "text/event-stream"},
            params={"stream": "true", "ttl_seconds": 1},
        ) as r:
            assert r.status_code == 200
            assert "text/event-stream" in r.headers["content-type"]
            # Read at least one event then stop
            async for line in r.aiter_lines():
                if line.startswith("data:"):
                    break
