"""brain/status must require auth and return real (not synthetic) data,
filtered by authenticated tenant.id."""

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
    run_ids: list = field(default_factory=list)


@pytest_asyncio.fixture
async def seed_brain_status():
    """Create two tenants; insert one finished consolidation_run for tenant A only.

    Yields (tenant_a, tenant_b) then cleans up.
    """
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()

    key_a = f"brainai_brstatus_a_{uuid4().hex[:8]}"
    key_b = f"brainai_brstatus_b_{uuid4().hex[:8]}"
    slug_a = f"brstatus_a_{uuid4().hex[:6]}"
    slug_b = f"brstatus_b_{uuid4().hex[:6]}"

    tenant_a = TenantSeed(id=slug_a, org_slug=slug_a, name="BrStatus Tenant A", api_key=key_a)
    tenant_b = TenantSeed(id=slug_b, org_slug=slug_b, name="BrStatus Tenant B", api_key=key_b)

    try:
        for t, k in ((tenant_a, key_a), (tenant_b, key_b)):
            await pg.execute(
                "INSERT INTO tenants (id, name, api_key_hash) VALUES ($1, $2, $3) "
                "ON CONFLICT (id) DO UPDATE SET api_key_hash=$3",
                t.id, t.name, hash_api_key(k),
            )

        # Insert one completed consolidation_run for tenant A
        row = await pg.fetchrow(
            """
            INSERT INTO consolidation_runs
                (tenant_id, user_id, started_at, ended_at, status,
                 l2_processed, memories_created)
            VALUES ($1, 'test_user', NOW() - INTERVAL '10 seconds', NOW(), 'completed', 5, 2)
            RETURNING id
            """,
            tenant_a.id,
        )
        tenant_a.run_ids.append(str(row["id"]))

        # Insert one consolidation_run for tenant B (should not appear in A's response)
        row_b = await pg.fetchrow(
            """
            INSERT INTO consolidation_runs
                (tenant_id, user_id, started_at, ended_at, status,
                 l2_processed, memories_created)
            VALUES ($1, 'other_user', NOW() - INTERVAL '5 seconds', NOW(), 'completed', 3, 1)
            RETURNING id
            """,
            tenant_b.id,
        )
        tenant_b.run_ids.append(str(row_b["id"]))

        yield tenant_a, tenant_b

    finally:
        for t in (tenant_a, tenant_b):
            await pg.execute(
                "DELETE FROM consolidation_runs WHERE tenant_id=$1", t.id
            )
            await pg.execute("DELETE FROM audit_log WHERE tenant_id=$1", t.id)
            await pg.execute("DELETE FROM tenants WHERE id=$1", t.id)
        await pg.close()


@pytest.mark.asyncio
async def test_brain_status_requires_auth():
    """Request without Bearer token must return 401."""
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.get("/v1/brain/status")

    assert response.status_code == 401, (
        f"Expected 401 for unauthenticated request, got {response.status_code}: {response.text}"
    )


@pytest.mark.asyncio
async def test_brain_status_returns_real_consolidation_data(seed_brain_status):
    """Authenticated as tenant A: response must contain the real run we inserted."""
    tenant_a, _ = seed_brain_status
    run_id = tenant_a.run_ids[0]

    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.get(
                "/v1/brain/status",
                headers={"Authorization": f"Bearer {tenant_a.api_key}"},
            )

    assert response.status_code == 200, response.text
    body = response.json()

    assert "tenant_id" in body, f"Missing tenant_id in response: {body}"
    assert body["tenant_id"] == tenant_a.id, (
        f"tenant_id mismatch: got {body['tenant_id']!r}, expected {tenant_a.id!r}"
    )
    assert "recent_runs" in body, f"Missing recent_runs: {body}"
    run_ids_in_response = [r["id"] for r in body["recent_runs"]]
    assert run_id in run_ids_in_response, (
        f"Expected run {run_id} in recent_runs, got: {run_ids_in_response}"
    )

    # No random/synthetic data — duration_ms must be a real computed value (>= 0)
    for run in body["recent_runs"]:
        if run["id"] == run_id:
            assert run["duration_ms"] is not None, "duration_ms should be computed, not None"
            assert run["duration_ms"] >= 0, f"duration_ms must be >= 0, got {run['duration_ms']}"


@pytest.mark.asyncio
async def test_brain_status_does_not_leak_cross_tenant(seed_brain_status):
    """Authenticated as tenant A must NOT see tenant B's consolidation run."""
    tenant_a, tenant_b = seed_brain_status
    tenant_b_run_id = tenant_b.run_ids[0]

    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.get(
                "/v1/brain/status",
                headers={"Authorization": f"Bearer {tenant_a.api_key}"},
            )

    assert response.status_code == 200, response.text
    body = response.json()

    run_ids_in_response = [r["id"] for r in body.get("recent_runs", [])]
    assert tenant_b_run_id not in run_ids_in_response, (
        f"Cross-tenant leak: tenant B run {tenant_b_run_id} appeared in tenant A response"
    )

    # Also check raw text for the UUID
    assert tenant_b_run_id not in response.text, (
        f"Cross-tenant leak in raw response: {tenant_b_run_id}"
    )


@pytest.mark.asyncio
async def test_brain_status_rejects_negative_limit(seed_brain_status):
    """Negative limit must be rejected at validation (422), not reach Postgres."""
    tenant_a, _ = seed_brain_status
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                               base_url="http://test") as ac:
            response = await ac.get(
                "/v1/brain/status?limit=-1",
                headers={"Authorization": f"Bearer {tenant_a.api_key}"},
            )
    assert response.status_code == 422, response.text
