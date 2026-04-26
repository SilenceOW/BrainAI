import os
import pytest
import pytest_asyncio
from datetime import datetime
from uuid import uuid4
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import Memory, MemoryType
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_api.app import app
from brainai_api.auth import hash_api_key

KEY_A = "brainai_tenant_a_xyz"
KEY_B = "brainai_tenant_b_abc"


@pytest_asyncio.fixture
async def setup_two_tenants():
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    o = OpenRouterAdapter(api_key=os.environ["OPENROUTER_API_KEY"])
    for tid, key in [("ta", KEY_A), ("tb", KEY_B)]:
        await pg.execute(
            "INSERT INTO tenants (id, name, api_key_hash) VALUES ($1, $1, $2) "
            "ON CONFLICT (id) DO UPDATE SET api_key_hash=$2",
            tid, hash_api_key(key),
        )
    await pg.execute("DELETE FROM memories WHERE tenant_id IN ('ta', 'tb')")
    l4 = L4SemanticStore(pg, o)
    emb = await o.embed("works at AcmeCorp")
    mem = Memory(
        id=uuid4(), tenant_id="ta", user_id="shared_user",
        memory_type=MemoryType.SEMANTIC,
        content="works at AcmeCorp", embedding=emb,
        confidence=0.95, significance=0.85, source="direct",
        created_at=datetime.utcnow(), valid_at=None, invalid_at=None,
        expired_at=None, updated_at=datetime.utcnow(),
        canonical_entity="AcmeCorp", entity_variants=["AcmeCorp"],
        metadata={"fact_type": "project"},
        last_referenced=None, reference_count=0, is_active=True, source_l2_ids=[],
    )
    await l4.insert(mem)
    yield pg
    await pg.execute("DELETE FROM memories WHERE tenant_id IN ('ta', 'tb')")
    await pg.execute("DELETE FROM tenants WHERE id IN ('ta', 'tb')")
    await pg.close()
    await o.close()


@pytest.mark.asyncio
async def test_tenant_b_cannot_see_tenant_a_memory(setup_two_tenants):
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                                base_url="http://test") as ac:
            r = await ac.post(
                "/v1/recall",
                headers={"Authorization": f"Bearer {KEY_B}"},
                json={"user_id": "shared_user", "query": "where do I work"},
            )
    assert r.status_code == 200
    body = r.json()
    contents = [m["content"] for m in body["memories"]]
    assert not any("AcmeCorp" in c for c in contents)
