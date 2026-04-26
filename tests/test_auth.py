import os
import hashlib
import pytest
import pytest_asyncio

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_api.auth import resolve_tenant, hash_api_key

DATABASE_URL = os.environ["DATABASE_URL"]


@pytest_asyncio.fixture
async def pg():
    p = PostgresAdapter(DATABASE_URL)
    await p.connect()
    yield p
    await p.execute("DELETE FROM tenants WHERE id LIKE 'test_%'")
    await p.close()


@pytest.mark.asyncio
async def test_hash_is_deterministic():
    assert hash_api_key("brainai_xyz") == hash_api_key("brainai_xyz")
    assert hash_api_key("a") != hash_api_key("b")


@pytest.mark.asyncio
async def test_resolve_tenant_unknown_returns_none(pg):
    t = await resolve_tenant(pg, "brainai_unknown_xxx")
    assert t is None


@pytest.mark.asyncio
async def test_resolve_tenant_known(pg):
    test_key = "brainai_test_known_999"
    h = hash_api_key(test_key)
    await pg.execute(
        "INSERT INTO tenants (id, name, api_key_hash) VALUES ('test_known', 'Test', $1)",
        h,
    )
    t = await resolve_tenant(pg, test_key)
    assert t is not None
    assert t.id == "test_known"
    assert t.name == "Test"
