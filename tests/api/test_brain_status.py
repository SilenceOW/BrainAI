"""HTTP contract for GET /v1/brain/status.

v0.4 security hardening: endpoint now requires Bearer token authentication.
The synthetic SSE particle stream has been removed (it used random.choice/uniform).
Auth: Bearer token required — 401 without valid token.

This test uses a stub PostgresAdapter injected via dependency override so the
test runs without a live database.
"""
from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from httpx import AsyncClient, ASGITransport

from brainai_api.app import app
from brainai_api.deps import auth_required, get_postgres
from brainai_core.domain.types import Tenant


class _StubPg:
    """Minimal PostgresAdapter stub that returns empty results."""

    async def fetchrow(self, query, *args):
        # Return a row with cnt=0 for COUNT(*) queries
        return {"cnt": 0}

    async def fetch(self, query, *args):
        return []

    async def execute(self, query, *args):
        return "OK"


_STUB_TENANT = Tenant(id="stub_tenant", name="Stub", plan="free", rate_limit_rpm=60)


def _override_pg():
    return _StubPg()


def _override_auth():
    return _STUB_TENANT


@pytest.fixture(autouse=True)
def inject_stubs():
    """Override both get_postgres and auth_required for the duration of each test."""
    app.dependency_overrides[get_postgres] = _override_pg
    app.dependency_overrides[auth_required] = _override_auth
    yield
    app.dependency_overrides.pop(get_postgres, None)
    app.dependency_overrides.pop(auth_required, None)


@pytest.mark.asyncio
async def test_brain_status_snapshot():
    """GET /v1/brain/status with auth returns 200 with correct schema keys."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        r = await ac.get(
            "/v1/brain/status",
            headers={"Authorization": "Bearer stub_key"},
        )
    assert r.status_code == 200, r.text
    body = r.json()
    assert "tenant_id" in body
    assert "snapshot_at" in body
    assert "l2_pending" in body
    assert "active_memories" in body
    assert "recent_runs" in body
    assert isinstance(body["recent_runs"], list)
    assert body["tenant_id"] == "stub_tenant"
    assert body["l2_pending"] == 0
    assert body["active_memories"] == 0
    assert body["recent_runs"] == []


@pytest.mark.asyncio
async def test_brain_status_requires_auth():
    """Without Bearer token, endpoint returns 401.

    Note: this test removes the auth override to exercise the real auth_required.
    """
    app.dependency_overrides.pop(auth_required, None)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await ac.get("/v1/brain/status")
        assert r.status_code == 401, f"Expected 401, got {r.status_code}: {r.text}"
    finally:
        # Restore the auth override for subsequent tests in this session
        app.dependency_overrides[auth_required] = _override_auth
