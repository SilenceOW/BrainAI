import asyncio
import os
import pytest
import pytest_asyncio
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_api.app import app
from brainai_api.auth import hash_api_key

KEY = "brainai_load_test_xyz"


@pytest_asyncio.fixture
async def setup_load():
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    await pg.execute(
        "INSERT INTO tenants (id, name, api_key_hash) VALUES ('load_t', 'load', $1) "
        "ON CONFLICT (id) DO UPDATE SET api_key_hash=$1",
        hash_api_key(KEY),
    )
    yield pg
    await pg.execute("DELETE FROM tenants WHERE id='load_t'")
    await pg.close()


@pytest.mark.asyncio
async def test_100_concurrent_messages_all_enqueued(setup_load):
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                                base_url="http://test") as ac:
            tasks = [
                ac.post(
                    "/v1/messages",
                    headers={"Authorization": f"Bearer {KEY}"},
                    json={"user_id": f"u{i}", "user_message": f"fact {i}"},
                )
                for i in range(100)
            ]
            results = await asyncio.gather(*tasks)
    statuses = [r.status_code for r in results]
    assert statuses.count(202) == 100
