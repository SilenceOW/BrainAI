import asyncio
import os
import pytest
import pytest_asyncio
import redis.asyncio as redis_mod
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_api.app import app
from brainai_api.auth import hash_api_key
from brainai_api.worker import process_one_job

DATABASE_URL = os.environ["DATABASE_URL"]
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6380/0")
TEST_KEY = "brainai_messages_route_test_key"


@pytest_asyncio.fixture
async def setup_tenant():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    # Flush redis to ensure no stale jobs leak from prior runs.
    # Acceptable: tests run sequentially and the redis instance is dev-only.
    rclient = redis_mod.from_url(REDIS_URL)
    await rclient.flushdb()
    await rclient.aclose()

    h = hash_api_key(TEST_KEY)
    await pg.execute(
        "INSERT INTO tenants (id, name, api_key_hash) "
        "VALUES ('msg_test_t', 'msg test', $1) ON CONFLICT (id) DO UPDATE SET api_key_hash = $1",
        h,
    )
    await pg.execute("DELETE FROM l2_buffer WHERE tenant_id='msg_test_t'")
    yield pg
    await pg.execute("DELETE FROM l2_buffer WHERE tenant_id='msg_test_t'")
    await pg.execute("DELETE FROM tenants WHERE id='msg_test_t'")
    await pg.close()


@pytest.mark.asyncio
async def test_messages_returns_202_with_job_id(setup_tenant):
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                               base_url="http://test") as ac:
            r = await ac.post(
                "/v1/messages",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"user_id": "u1", "user_message": "I work at Alles"},
            )
    assert r.status_code == 202
    body = r.json()
    assert "job_id" in body


@pytest.mark.asyncio
async def test_messages_unauthorized_without_token():
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                               base_url="http://test") as ac:
            r = await ac.post(
                "/v1/messages",
                json={"user_id": "u1", "user_message": "hi"},
            )
    assert r.status_code == 401


@pytest.mark.asyncio
async def test_worker_processes_job_and_inserts_l2(setup_tenant):
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                               base_url="http://test") as ac:
            await ac.post(
                "/v1/messages",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"user_id": "u1", "user_message": "I work at Alles as CTO"},
            )
    # Run one job through the worker
    await process_one_job(timeout=5)
    rows = await setup_tenant.fetch(
        "SELECT id FROM l2_buffer WHERE tenant_id='msg_test_t' AND user_id='u1'"
    )
    assert len(rows) >= 1
