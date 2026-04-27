import os
import pytest
import pytest_asyncio
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_api.app import app
from brainai_api.auth import hash_api_key

KEY = "brainai_cj_test_xyz"


@pytest_asyncio.fixture
async def setup():
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    await pg.execute(
        "INSERT INTO tenants (id, name, api_key_hash) VALUES ('cj_t', 'cj', $1) "
        "ON CONFLICT (id) DO UPDATE SET api_key_hash=$1",
        hash_api_key(KEY),
    )
    yield pg
    await pg.execute("DELETE FROM tenants WHERE id='cj_t'")
    await pg.close()


@pytest.mark.asyncio
async def test_consolidate_returns_202_in_phase3(setup):
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                                base_url="http://test") as ac:
            r = await ac.post(
                "/v1/consolidate",
                headers={"Authorization": f"Bearer {KEY}"},
                json={"user_id": "u1"},
            )
    assert r.status_code == 202


@pytest.mark.asyncio
async def test_jobs_unknown_returns_404(setup):
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                                base_url="http://test") as ac:
            r = await ac.get(
                "/v1/jobs/00000000-0000-0000-0000-000000000000",
                headers={"Authorization": f"Bearer {KEY}"},
            )
    assert r.status_code == 404
