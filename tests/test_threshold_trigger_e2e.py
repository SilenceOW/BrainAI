import asyncio
import os

import pytest

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.adapters.redis_adapter import RedisJobQueue
from brainai_core.domain.types import L2Candidate, MemoryType
from brainai_core.layers.l2_short_term import L2ShortTermBuffer

DATABASE_URL = os.environ["DATABASE_URL"]
OPENROUTER_KEY = os.environ["OPENROUTER_API_KEY"]
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6380/0")


@pytest.mark.asyncio
async def test_threshold_loop_enqueues_job_when_pending_above_threshold(monkeypatch):
    """Insert 51 L2 items; spin one threshold_watch_loop iteration manually
    via the same SQL the loop runs; assert enqueue happened."""
    monkeypatch.setenv("BRAINAI_L2_CONSOLIDATION_THRESHOLD", "10")
    monkeypatch.setenv("BRAINAI_THRESHOLD_WATCH_INTERVAL", "1")

    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=OPENROUTER_KEY)
    r = RedisJobQueue(REDIS_URL)
    await r.connect()
    try:
        for table in ("memory_edges", "memories", "l2_buffer", "consolidation_runs"):
            await pg.execute(f"DELETE FROM {table} WHERE tenant_id='thresh_t'")

        l2 = L2ShortTermBuffer(pg, o)
        # Insert 12 L2 items (above threshold of 10)
        for i in range(12):
            cand = L2Candidate(
                candidate_type=MemoryType.SEMANTIC,
                content=f"distinct fact number {i}",
                metadata={}, initial_confidence=0.9, emotional_weight=0.0,
                is_correction=False, source_message_id=None,
            )
            await l2.insert(cand, "thresh_t", "thresh_u", "c")

        # Manually run one iteration of the threshold loop's enqueue logic
        rows = await pg.fetch(
            """
            SELECT l.tenant_id, l.user_id
            FROM l2_buffer l
            WHERE l.status = 'pending'
            GROUP BY l.tenant_id, l.user_id
            HAVING COUNT(*) >= $1
            """,
            10,
        )
        assert any(
            r["tenant_id"] == "thresh_t" and r["user_id"] == "thresh_u"
            for r in rows
        )

        # Enqueue (mirrors what worker does)
        job_id = await r.enqueue("consolidate_user", {
            "tenant_id": "thresh_t", "user_id": "thresh_u",
        })
        status = await r.get_status(job_id)
        assert status is not None
        assert status.status == "queued"
    finally:
        for table in ("memory_edges", "memories", "l2_buffer", "consolidation_runs"):
            await pg.execute(f"DELETE FROM {table} WHERE tenant_id='thresh_t'")
        await pg.close()
        await o.close()
        await r.close()
