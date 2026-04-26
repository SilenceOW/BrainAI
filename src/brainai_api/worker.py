"""RQ-style worker: pulls ingest_message jobs, runs ExtractorService → L2."""

import asyncio
import os
from datetime import datetime

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.adapters.redis_adapter import RedisJobQueue
from brainai_core.domain.types import ChatTurn, Message
from brainai_core.layers.l2_short_term import L2ShortTermBuffer
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.services.extractor import ExtractorService


async def _build_pipeline() -> tuple:
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    o = OpenRouterAdapter(api_key=os.environ["OPENROUTER_API_KEY"])
    r = RedisJobQueue(os.environ.get("REDIS_URL", "redis://localhost:6380/0"))
    await pg.connect()
    await r.connect()
    l2 = L2ShortTermBuffer(pg, o)
    l4 = L4SemanticStore(pg, o)
    extractor = ExtractorService(o, l2, l4)
    return pg, o, r, extractor


async def process_one_job(timeout: int = 30) -> bool:
    """Pulls one job, processes it, returns True if processed, False if no job."""
    pg, o, r, extractor = await _build_pipeline()
    try:
        job = await r.dequeue(timeout=timeout)
        if not job:
            return False
        job_id = job["job_id"]
        await r.mark_in_progress(job_id)
        try:
            payload = job["payload"]
            turn = ChatTurn(
                user_id=payload["user_id"],
                chat_id=payload.get("chat_id"),
                user_message=payload["user_message"],
                assistant_response=payload.get("assistant_response"),
                recent_messages=[
                    Message(role=m["role"], content=m["content"])
                    for m in payload.get("recent_messages", [])
                ],
                references_date=datetime.fromisoformat(payload["references_date"])
                                 if payload.get("references_date") else None,
            )
            ids = await extractor.extract(turn, payload["tenant_id"])
            await r.mark_done(job_id, {"candidates_inserted": len(ids)})
        except Exception as e:
            await r.mark_failed(job_id, str(e)[:200])
        return True
    finally:
        await pg.close()
        await o.close()
        await r.close()


async def run_forever():
    while True:
        processed = await process_one_job(timeout=10)
        if not processed:
            await asyncio.sleep(1)


if __name__ == "__main__":
    asyncio.run(run_forever())
