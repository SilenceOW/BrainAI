"""Async Postgres pool + pgvector + query helpers."""

from datetime import datetime
from typing import Any
from uuid import UUID

import asyncpg
from pgvector.asyncpg import register_vector

from brainai_mcp.config import CONFIG


class DB:
    def __init__(self) -> None:
        self._pool: asyncpg.Pool | None = None

    async def connect(self) -> None:
        async def _init_conn(conn: asyncpg.Connection) -> None:
            await register_vector(conn)

        self._pool = await asyncpg.create_pool(
            dsn=CONFIG.database_url,
            min_size=1,
            max_size=CONFIG.db_pool_size,
            init=_init_conn,
        )

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("DB not connected. Call connect() first.")
        return self._pool

    async def ping(self) -> float:
        """Returns latency in ms. Raises on failure."""
        import time

        start = time.perf_counter()
        async with self.pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        return (time.perf_counter() - start) * 1000

    async def insert_fact(
        self,
        *,
        user_id: str,
        session_id: str | None,
        content: str,
        type: str,
        confidence: float,
        embedding: list[float],
    ) -> UUID:
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                """
                INSERT INTO facts (user_id, session_id, content, type, confidence, embedding)
                VALUES ($1, $2, $3, $4, $5, $6)
                RETURNING fact_id
                """,
                user_id,
                session_id,
                content,
                type,
                confidence,
                embedding,
            )

    async def recall_facts(
        self,
        *,
        user_id: str,
        query_vec: list[float],
        k: int,
        type_filter: str | None,
    ) -> list[dict[str, Any]]:
        if type_filter is None:
            sql = """
                SELECT fact_id, content, type, confidence, created_at,
                       1 - (embedding <=> $1) AS similarity
                FROM facts
                WHERE user_id = $2 AND is_active = TRUE
                ORDER BY embedding <=> $1
                LIMIT $3
            """
            async with self.pool.acquire() as conn:
                rows = await conn.fetch(sql, query_vec, user_id, k)
        else:
            sql = """
                SELECT fact_id, content, type, confidence, created_at,
                       1 - (embedding <=> $1) AS similarity
                FROM facts
                WHERE user_id = $2 AND is_active = TRUE AND type = $3
                ORDER BY embedding <=> $1
                LIMIT $4
            """
            async with self.pool.acquire() as conn:
                rows = await conn.fetch(sql, query_vec, user_id, type_filter, k)
        return [dict(r) for r in rows]

    async def list_facts(
        self,
        *,
        user_id: str,
        type_filter: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        if type_filter is None:
            sql = """
                SELECT fact_id, content, type, confidence, created_at
                FROM facts
                WHERE user_id = $1 AND is_active = TRUE
                ORDER BY created_at DESC
                LIMIT $2
            """
            async with self.pool.acquire() as conn:
                rows = await conn.fetch(sql, user_id, limit)
        else:
            sql = """
                SELECT fact_id, content, type, confidence, created_at
                FROM facts
                WHERE user_id = $1 AND is_active = TRUE AND type = $2
                ORDER BY created_at DESC
                LIMIT $3
            """
            async with self.pool.acquire() as conn:
                rows = await conn.fetch(sql, user_id, type_filter, limit)
        return [dict(r) for r in rows]

    async def pool_stats(self) -> tuple[int, int]:
        """Return (used, total) connections."""
        p = self.pool
        return (p.get_size() - p.get_idle_size(), p.get_size())


DB_INSTANCE = DB()
