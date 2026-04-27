"""Phase 2.5: POST /v1/memories bulk-import endpoint."""

import os
import pytest
import pytest_asyncio
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_api.app import app
from brainai_api.auth import hash_api_key

DATABASE_URL = os.environ["DATABASE_URL"]
KEY_A = "brainai_bulk_a_xyz"
KEY_B = "brainai_bulk_b_abc"


@pytest_asyncio.fixture
async def setup():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    for tid, key in [("bulk_ta", KEY_A), ("bulk_tb", KEY_B)]:
        await pg.execute(
            "INSERT INTO tenants (id, name, api_key_hash) VALUES ($1, $1, $2) "
            "ON CONFLICT (id) DO UPDATE SET api_key_hash=$2",
            tid, hash_api_key(key),
        )
    await pg.execute(
        "DELETE FROM memories WHERE tenant_id IN ('bulk_ta', 'bulk_tb')"
    )
    yield pg
    await pg.execute(
        "DELETE FROM memories WHERE tenant_id IN ('bulk_ta', 'bulk_tb')"
    )
    await pg.execute("DELETE FROM tenants WHERE id IN ('bulk_ta', 'bulk_tb')")
    await pg.close()


def _h(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


@pytest.mark.asyncio
async def test_bulk_import_happy_path_multi_type(setup):
    pg = setup
    items = [
        {"user_id": "u1", "memory_type": "semantic",
         "content": "Студент готовится к ЕГЭ по математике"},
        {"user_id": "u1", "memory_type": "episodic",
         "content": "Сдал диагностику ЕГЭ 14 апреля 2026 на 78 баллов",
         "valid_at": "2026-04-14T00:00:00Z"},
        {"user_id": "u1", "memory_type": "procedural",
         "content": "Лучше реагирует на пошаговые объяснения с примерами"},
        {"user_id": "u1", "memory_type": "prospective",
         "content": "Хочет поступить в МФТИ на ФИВТ в 2026 году"},
    ]
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await ac.post("/v1/memories", headers=_h(KEY_A),
                              json={"items": items})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["created_count"] == 4
    assert body["rejected_count"] == 0
    assert body["duplicate_count"] == 0
    assert all(x["status"] == "created" for x in body["results"])

    rows = await pg.fetch(
        "SELECT memory_type FROM memories WHERE tenant_id='bulk_ta' "
        "AND user_id='u1' ORDER BY created_at"
    )
    types = sorted([r["memory_type"] for r in rows])
    assert types == ["episodic", "procedural", "prospective", "semantic"]


@pytest.mark.asyncio
async def test_bulk_import_rejects_sensitive_content(setup):
    pg = setup
    items = [
        {"user_id": "u1", "memory_type": "semantic",
         "content": "my password is hunter2sailing"},  # blocked
        {"user_id": "u1", "memory_type": "semantic",
         "content": "user prefers dark theme"},        # clean
        {"user_id": "u1", "memory_type": "semantic",
         "content": "key sk-abcd1234abcd1234abcd"},     # blocked (api token)
    ]
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await ac.post("/v1/memories", headers=_h(KEY_A),
                              json={"items": items})
    assert r.status_code == 200
    body = r.json()
    assert body["rejected_count"] == 2
    assert body["created_count"] == 1
    rejected = [x for x in body["results"] if x["status"] == "rejected"]
    assert all("sensitive" in x["error"].lower() for x in rejected)

    rows = await pg.fetch(
        "SELECT content FROM memories WHERE tenant_id='bulk_ta'"
    )
    assert len(rows) == 1
    assert rows[0]["content"] == "user prefers dark theme"


@pytest.mark.asyncio
async def test_bulk_import_batch_over_100_returns_413(setup):
    item = {"user_id": "u1", "memory_type": "semantic", "content": "x"}
    payload = {"items": [item] * 101}
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await ac.post("/v1/memories", headers=_h(KEY_A), json=payload)
    # Pydantic enforces max_length=100 → 422 (preferred path).
    # If route also enforces post-validation, 413 is also acceptable.
    assert r.status_code in (413, 422)


@pytest.mark.asyncio
async def test_bulk_import_idempotency_returns_duplicate(setup):
    pg = setup
    item = {
        "user_id": "u1", "memory_type": "semantic",
        "content": "user is left-handed",
        "client_id": "u1:fact:left_handed",
    }
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r1 = await ac.post("/v1/memories", headers=_h(KEY_A),
                               json={"items": [item]})
            r2 = await ac.post("/v1/memories", headers=_h(KEY_A),
                               json={"items": [item]})
    assert r1.status_code == 200 and r2.status_code == 200
    b1, b2 = r1.json(), r2.json()
    assert b1["results"][0]["status"] == "created"
    assert b2["results"][0]["status"] == "duplicate"
    assert b1["results"][0]["id"] == b2["results"][0]["id"]
    rows = await pg.fetch(
        "SELECT id FROM memories WHERE tenant_id='bulk_ta' "
        "AND client_id='u1:fact:left_handed'"
    )
    assert len(rows) == 1


@pytest.mark.asyncio
async def test_bulk_import_invalid_memory_type_returns_422(setup):
    items = [{"user_id": "u1", "memory_type": "wrong_type", "content": "x"}]
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await ac.post("/v1/memories", headers=_h(KEY_A),
                              json={"items": items})
    assert r.status_code == 422


@pytest.mark.asyncio
async def test_bulk_import_multi_tenancy_isolation(setup):
    pg = setup
    item_a = {
        "user_id": "shared_u", "memory_type": "semantic",
        "content": "tenant A fact", "client_id": "shared_key",
    }
    item_b = {
        "user_id": "shared_u", "memory_type": "semantic",
        "content": "tenant B fact", "client_id": "shared_key",
    }
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            ra = await ac.post("/v1/memories", headers=_h(KEY_A),
                               json={"items": [item_a]})
            rb = await ac.post("/v1/memories", headers=_h(KEY_B),
                               json={"items": [item_b]})
    assert ra.json()["results"][0]["status"] == "created"
    assert rb.json()["results"][0]["status"] == "created"

    rows_a = await pg.fetch(
        "SELECT content FROM memories WHERE tenant_id='bulk_ta'"
    )
    rows_b = await pg.fetch(
        "SELECT content FROM memories WHERE tenant_id='bulk_tb'"
    )
    assert [r["content"] for r in rows_a] == ["tenant A fact"]
    assert [r["content"] for r in rows_b] == ["tenant B fact"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mtype", [
    "episodic", "semantic", "procedural", "strategy",
    "guardrail", "prospective",
])
async def test_bulk_import_layer_dispatch_smoke(setup, mtype):
    pg = setup
    item = {"user_id": "u1", "memory_type": mtype,
            "content": f"smoke fact for {mtype}"}
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            r = await ac.post("/v1/memories", headers=_h(KEY_A),
                              json={"items": [item]})
    assert r.status_code == 200
    new_id = r.json()["results"][0]["id"]
    row = await pg.fetchrow(
        "SELECT memory_type FROM memories WHERE id=$1", new_id,
    )
    assert row["memory_type"] == mtype
