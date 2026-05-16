"""Regression test: GET /v1/cost-events must filter by authenticated tenant.id,
not by org_slug query parameter (cross-tenant leak)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from uuid import uuid4

import pytest
import pytest_asyncio
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from brainai_api.app import app
from brainai_api.auth import hash_api_key
from brainai_core.adapters.postgres import PostgresAdapter

DATABASE_URL = os.environ["DATABASE_URL"]


@dataclass
class TenantSeed:
    id: str
    org_slug: str
    name: str
    api_key: str
    cost_events: list = field(default_factory=list)


@dataclass
class CostEventSeed:
    id: str


@pytest_asyncio.fixture
async def seed_two_tenants():
    """Create two tenants (A and B) each with one cost_event row, yield them,
    then clean up."""
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()

    key_a = f"brainai_crosst_test_a_{uuid4().hex[:8]}"
    key_b = f"brainai_crosst_test_b_{uuid4().hex[:8]}"
    slug_a = f"org_a_{uuid4().hex[:6]}"
    slug_b = f"org_b_{uuid4().hex[:6]}"

    tenant_a = TenantSeed(id=slug_a, org_slug=slug_a, name="Tenant A", api_key=key_a)
    tenant_b = TenantSeed(id=slug_b, org_slug=slug_b, name="Tenant B", api_key=key_b)

    try:
        # Register both tenants (tenant.id == org_slug in this schema)
        for t, k in ((tenant_a, key_a), (tenant_b, key_b)):
            await pg.execute(
                "INSERT INTO tenants (id, name, api_key_hash) VALUES ($1, $2, $3) "
                "ON CONFLICT (id) DO UPDATE SET api_key_hash=$3",
                t.id, t.name, hash_api_key(k),
            )

        # Insert one cost_event per tenant
        for t in (tenant_a, tenant_b):
            row = await pg.fetchrow(
                """
                INSERT INTO cost_events
                    (org_slug, project_slug, pipeline_stage, model, cost_usd,
                     tokens_input, tokens_output)
                VALUES ($1, 'proj', 'recall', 'gpt-4o', 0.001, 100, 50)
                RETURNING id
                """,
                t.org_slug,
            )
            t.cost_events.append(CostEventSeed(id=str(row["id"])))

        yield tenant_a, tenant_b

    finally:
        for t in (tenant_a, tenant_b):
            await pg.execute("DELETE FROM cost_events WHERE org_slug=$1", t.org_slug)
            await pg.execute("DELETE FROM audit_log WHERE tenant_id=$1", t.id)
            await pg.execute("DELETE FROM tenants WHERE id=$1", t.id)
        await pg.close()


@pytest.mark.asyncio
async def test_cost_events_ignores_other_tenant_via_org_slug(seed_two_tenants):
    """Authenticated as tenant A, pass org_slug=tenant_B in query.
    Must return only tenant A's events — no cross-tenant leak."""
    tenant_a, tenant_b = seed_two_tenants

    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.get(
                "/v1/cost-events",
                params={"org_slug": tenant_b.org_slug},
                headers={"Authorization": f"Bearer {tenant_a.api_key}"},
            )

    assert response.status_code == 200, response.text
    body = response.json()
    assert "org_slug" in body, f"Response missing org_slug key: {body}"

    # The returned org_slug must reflect the authenticated tenant, not the query param
    assert body["org_slug"] == tenant_a.org_slug, (
        f"org_slug in response is {body['org_slug']!r}, expected {tenant_a.org_slug!r}"
    )

    # tenant B's event must not appear in the breakdown data
    tenant_b_event_id = tenant_b.cost_events[0].id
    response_text = response.text
    assert tenant_b_event_id not in response_text, (
        f"Cross-tenant leak: tenant B event {tenant_b_event_id} appeared in tenant A response"
    )
