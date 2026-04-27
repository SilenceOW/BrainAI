import asyncio
import os

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_api.app import app
from brainai_api.auth import hash_api_key

KEY = "brainai_consolidate_test_xyz"


@pytest.fixture
async def setup():
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    await pg.execute(
        "INSERT INTO tenants (id, name, api_key_hash) VALUES ('cons_t', 'cons', $1) "
        "ON CONFLICT (id) DO UPDATE SET api_key_hash=$1",
        hash_api_key(KEY),
    )
    yield pg
    await pg.execute("DELETE FROM tenants WHERE id='cons_t'")
    await pg.close()


@pytest.mark.asyncio
async def test_consolidate_returns_202_with_job_id(setup):
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await ac.post(
                "/v1/consolidate",
                headers={"Authorization": f"Bearer {KEY}"},
                json={"user_id": "u1"},
            )
        assert r.status_code == 202
        body = r.json()
        assert "job_id" in body
        assert "queued_at" in body


@pytest.mark.asyncio
async def test_consolidate_requires_user_id(setup):
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await ac.post(
                "/v1/consolidate",
                headers={"Authorization": f"Bearer {KEY}"},
                json={},
            )
        assert r.status_code == 422


@pytest.mark.asyncio
async def test_consolidate_unauthorized():
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await ac.post(
                "/v1/consolidate",
                json={"user_id": "u1"},
            )
        assert r.status_code == 401
