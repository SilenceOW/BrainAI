"""HTTP contract for GET /v1/cost-events.

Auth pattern mirrors test_timeline_events.py:
  - Creates a real tenant row in the DB with a known API key hash.
  - Sends Bearer token in Authorization header.
  - Uses LifespanManager(app) so DI globals are wired.
"""
import os

import pytest
import pytest_asyncio
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_api.app import app
from brainai_api.auth import hash_api_key

DATABASE_URL = os.environ["DATABASE_URL"]

TENANT_ID = "test_cost_events_tenant"
API_KEY = "brainai_cost_events_test_xyz"
ORG_SLUG = "test-org-cost"

HEADERS = {"Authorization": f"Bearer {API_KEY}"}


@pytest_asyncio.fixture
async def pg_setup():
    """Create tenant; yield pg; teardown."""
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()

    await pg.execute(
        "INSERT INTO tenants (id, name, api_key_hash) "
        "VALUES ($1, $2, $3) ON CONFLICT (id) DO UPDATE SET api_key_hash=$3",
        TENANT_ID, "cost_events_tenant", hash_api_key(API_KEY),
    )
    await pg.execute(
        "DELETE FROM cost_events WHERE org_slug = $1", ORG_SLUG
    )

    yield pg

    await pg.execute("DELETE FROM cost_events WHERE org_slug = $1", ORG_SLUG)
    await pg.execute("DELETE FROM tenants WHERE id=$1", TENANT_ID)
    await pg.close()


@pytest.mark.asyncio
async def test_cost_events_returns_breakdowns(pg_setup):
    """GET /v1/cost-events returns 200 with correct schema keys."""
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await ac.get(
                "/v1/cost-events",
                headers=HEADERS,
                params={"org_slug": ORG_SLUG, "days": 30},
            )
    assert r.status_code == 200, r.text
    body = r.json()
    assert "total_usd" in body
    assert "breakdown_by_stage" in body
    assert "breakdown_by_agent" in body
    assert "breakdown_by_model" in body
    assert body["org_slug"] == ORG_SLUG
    # No seed data → empty breakdowns with zero total
    assert body["total_usd"] == 0.0


@pytest.mark.asyncio
async def test_cost_events_invalid_org(pg_setup):
    """org_slug='' is rejected with 422 (Query min_length=1)."""
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await ac.get(
                "/v1/cost-events",
                headers=HEADERS,
                params={"org_slug": ""},
            )
    assert r.status_code == 422
