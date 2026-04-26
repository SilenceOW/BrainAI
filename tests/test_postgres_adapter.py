import os
import pytest

from brainai_core.adapters.postgres import PostgresAdapter

DATABASE_URL = os.environ.get("DATABASE_URL", "postgres://brainai:brainai@localhost:5433/brainai")


@pytest.mark.asyncio
async def test_connect_and_query_tenants():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    try:
        rows = await pg.fetch("SELECT id FROM tenants WHERE id = $1", "default")
        assert len(rows) == 1
        assert rows[0]["id"] == "default"
    finally:
        await pg.close()


@pytest.mark.asyncio
async def test_transaction_rolls_back_on_error():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    try:
        with pytest.raises(RuntimeError):
            async with pg.transaction() as tx:
                await tx.execute("INSERT INTO tenants (id, name, api_key_hash) VALUES ('temp', 'temp', 'h')")
                raise RuntimeError("boom")
        rows = await pg.fetch("SELECT id FROM tenants WHERE id = 'temp'")
        assert len(rows) == 0
    finally:
        await pg.close()
