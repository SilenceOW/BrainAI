"""Nightly consolidation sweep.

Run via cron, systemd timer, or k8s CronJob:

    0 3 * * *  cd /app && uv run python scripts/consolidation_cron.py

Behavior: SELECT (tenant_id, user_id) groups in l2_buffer with ≥
BRAINAI_L2_CRON_THRESHOLD pending items; enqueue one consolidate_user
Redis job per group. Then exit.

Worker pool processes them in parallel — set BRAINAI_WORKER_POOL_SIZE
in your container orchestrator (default 4)."""

import asyncio
import os

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.adapters.redis_adapter import RedisJobQueue


CRON_THRESHOLD = int(os.environ.get("BRAINAI_L2_CRON_THRESHOLD", "10"))


async def main() -> int:
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    r = RedisJobQueue(os.environ.get("REDIS_URL", "redis://localhost:6380/0"))
    await pg.connect()
    await r.connect()
    enqueued = 0
    try:
        rows = await pg.fetch(
            """
            SELECT l.tenant_id, l.user_id
            FROM l2_buffer l
            WHERE l.status = 'pending'
            GROUP BY l.tenant_id, l.user_id
            HAVING COUNT(*) >= $1
            """,
            CRON_THRESHOLD,
        )
        for row in rows:
            tenant_id = row["tenant_id"]
            user_id = row["user_id"]
            inflight = await pg.fetchrow(
                """
                SELECT 1 FROM consolidation_runs
                WHERE tenant_id=$1 AND user_id=$2 AND status='running'
                  AND started_at > NOW() - INTERVAL '10 minutes'
                LIMIT 1
                """,
                tenant_id, user_id,
            )
            if inflight:
                continue
            await r.enqueue("consolidate_user",
                            {"tenant_id": tenant_id, "user_id": user_id})
            enqueued += 1
        print(f"enqueued={enqueued}")
        return enqueued
    finally:
        await pg.close()
        await r.close()


if __name__ == "__main__":
    asyncio.run(main())
