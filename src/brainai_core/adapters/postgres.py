"""asyncpg pool wrapper. All layer/service classes use this via DI."""

from contextlib import asynccontextmanager
from typing import Any

import asyncpg


class PostgresAdapter:
    def __init__(self, dsn: str, pool_size: int = 10):
        self.dsn = dsn
        self.pool_size = pool_size
        self._pool: asyncpg.Pool | None = None

    async def connect(self) -> None:
        self._pool = await asyncpg.create_pool(
            self.dsn, min_size=2, max_size=self.pool_size,
        )

    async def close(self) -> None:
        if self._pool:
            await self._pool.close()
            self._pool = None

    async def fetch(self, query: str, *args: Any) -> list[asyncpg.Record]:
        assert self._pool, "PostgresAdapter not connected"
        async with self._pool.acquire() as con:
            return await con.fetch(query, *args)

    async def fetchrow(self, query: str, *args: Any) -> asyncpg.Record | None:
        assert self._pool, "PostgresAdapter not connected"
        async with self._pool.acquire() as con:
            return await con.fetchrow(query, *args)

    async def execute(self, query: str, *args: Any) -> str:
        assert self._pool, "PostgresAdapter not connected"
        async with self._pool.acquire() as con:
            return await con.execute(query, *args)

    @asynccontextmanager
    async def transaction(self):
        assert self._pool, "PostgresAdapter not connected"
        async with self._pool.acquire() as con:
            async with con.transaction():
                yield con
