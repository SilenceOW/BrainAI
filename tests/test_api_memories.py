import os
import pytest
import pytest_asyncio
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from datetime import datetime
from uuid import uuid4

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import Memory, MemoryType
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_api.app import app
from brainai_api.auth import hash_api_key

DATABASE_URL = os.environ["DATABASE_URL"]
KEY = "brainai_memories_test_xyz"


@pytest_asyncio.fixture
async def setup():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=os.environ["OPENROUTER_API_KEY"])
    await pg.execute(
        "INSERT INTO tenants (id, name, api_key_hash) VALUES ('mem_t', 'mem', $1) "
        "ON CONFLICT (id) DO UPDATE SET api_key_hash=$1",
        hash_api_key(KEY),
    )
    await pg.execute("DELETE FROM memories WHERE tenant_id='mem_t'")
    l4 = L4SemanticStore(pg, o)
    emb = await o.embed("test fact")
    mem = Memory(
        id=uuid4(), tenant_id="mem_t", user_id="mu1",
        memory_type=MemoryType.SEMANTIC,
        content="test fact", embedding=emb,
        confidence=0.95, significance=0.85, source="direct",
        created_at=datetime.utcnow(), valid_at=None, invalid_at=None,
        expired_at=None, updated_at=datetime.utcnow(),
        canonical_entity=None, entity_variants=[], metadata={},
        last_referenced=None, reference_count=0, is_active=True, source_l2_ids=[],
    )
    new_id = await l4.insert(mem)
    yield pg, str(new_id)
    await pg.execute("DELETE FROM memories WHERE tenant_id='mem_t'")
    await pg.execute("DELETE FROM tenants WHERE id='mem_t'")
    await pg.close()
    await o.close()


@pytest.mark.asyncio
async def test_list_memories(setup):
    pg, mid = setup
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                                base_url="http://test") as ac:
            r = await ac.get(
                "/v1/memories",
                headers={"Authorization": f"Bearer {KEY}"},
                params={"user_id": "mu1"},
            )
    assert r.status_code == 200
    body = r.json()
    assert "memories" in body
    assert any(m["id"] == mid for m in body["memories"])


@pytest.mark.asyncio
async def test_forget_by_id_soft_deletes(setup):
    pg, mid = setup
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                                base_url="http://test") as ac:
            r = await ac.post(
                "/v1/forget",
                headers={"Authorization": f"Bearer {KEY}"},
                json={"user_id": "mu1", "memory_id": mid},
            )
    assert r.status_code == 200
    row = await pg.fetchrow("SELECT is_active FROM memories WHERE id=$1", mid)
    assert row["is_active"] is False
