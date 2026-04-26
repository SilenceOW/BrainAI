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

DATABASE_URL = os.environ["DATABASE_URL"]
KEY = "brainai_recall_test_xyz"


@pytest_asyncio.fixture
async def setup():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=os.environ["OPENROUTER_API_KEY"])
    h = hash_api_key(KEY)
    await pg.execute(
        "INSERT INTO tenants (id, name, api_key_hash) VALUES ('recall_t', 'recall', $1) "
        "ON CONFLICT (id) DO UPDATE SET api_key_hash=$1",
        h,
    )
    await pg.execute("DELETE FROM memories WHERE tenant_id='recall_t'")
    l4 = L4SemanticStore(pg, o)
    emb = await o.embed("works at Alles as CTO")
    mem = Memory(
        id=uuid4(), tenant_id="recall_t", user_id="ru1",
        memory_type=MemoryType.SEMANTIC,
        content="works at Alles as CTO", embedding=emb,
        confidence=0.95, significance=0.85, source="direct",
        created_at=datetime.utcnow(), valid_at=None, invalid_at=None,
        expired_at=None, updated_at=datetime.utcnow(),
        canonical_entity="Alles", entity_variants=["Alles"],
        metadata={"fact_type": "project"},
        last_referenced=None, reference_count=0, is_active=True, source_l2_ids=[],
    )
    await l4.insert(mem)
    yield pg
    await pg.execute("DELETE FROM memories WHERE tenant_id='recall_t'")
    await pg.execute("DELETE FROM tenants WHERE id='recall_t'")
    await pg.close()
    await o.close()


@pytest.mark.asyncio
async def test_recall_returns_seeded(setup):
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                                base_url="http://test") as ac:
            r = await ac.post(
                "/v1/recall",
                headers={"Authorization": f"Bearer {KEY}"},
                json={"user_id": "ru1", "query": "where do I work"},
            )
    assert r.status_code == 200
    body = r.json()
    assert len(body["memories"]) >= 1
    assert any("Alles" in m["content"] for m in body["memories"])
