"""Worker entrypoint: pulls Redis jobs and dispatches by job_type.
Supports `ingest_message` (Phase 2) and `consolidate_user` (Phase 3)."""

import asyncio
import dataclasses
import os
from datetime import datetime

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.adapters.redis_adapter import RedisJobQueue
from brainai_core.domain.types import ChatTurn, Message
from brainai_core.layers.l2_short_term import L2ShortTermBuffer
from brainai_core.layers.l3_episodic import L3EpisodicStore
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore
from brainai_core.layers.l6_prospective import L6ProspectiveStore
from brainai_core.services.consolidation.classifier import ActionClassifier
from brainai_core.services.consolidation.clustering import ClusteringService
from brainai_core.services.consolidation.dispatcher import ActionDispatcher
from brainai_core.services.consolidation.entity import EntityNormalizer
from brainai_core.services.consolidation.skill_miner import SkillMiner
from brainai_core.services.consolidator import ConsolidatorService
from brainai_core.services.extractor import ExtractorService
from brainai_core.services.layer_router import LayerRouter


async def _build_pipeline() -> tuple[PostgresAdapter, OpenRouterAdapter, RedisJobQueue,
                                       ExtractorService, ConsolidatorService]:
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    o = OpenRouterAdapter(api_key=os.environ["OPENROUTER_API_KEY"])
    r = RedisJobQueue(os.environ.get("REDIS_URL", "redis://localhost:6380/0"))
    await pg.connect()
    await r.connect()
    l2 = L2ShortTermBuffer(pg, o)
    l3 = L3EpisodicStore(pg)
    l4 = L4SemanticStore(pg, o)
    l5 = L5SkillsStore(pg)
    l6 = L6ProspectiveStore(pg)
    norm = EntityNormalizer(o)
    extractor = ExtractorService(o, l2, l4)
    from brainai_core.services.consolidation.skip_rule import ExpandedSkipRule
    from brainai_core.services.consolidation.skip_verify import SkipVerifyGate
    from brainai_core.services.consolidation.negation_regex import NegationCascadeRouter
    layer_router = LayerRouter(l3=l3, l4=l4, l5=l5, l6=l6)
    consolidator = ConsolidatorService(
        l2=l2,
        clusterer=ClusteringService(),
        classifier=ActionClassifier(
            openrouter=o,
            skip_rule=ExpandedSkipRule(),
            skip_verify=SkipVerifyGate(o),
            negation_router=NegationCascadeRouter(),
        ),
        dispatcher=ActionDispatcher(layer_router, pg, o, norm),
        skill_miner=SkillMiner(l3, l4, l5, o),
        db=pg, embedder=o,
    )
    return pg, o, r, extractor, consolidator


async def _run_ingest_job(extractor: ExtractorService, payload: dict) -> dict:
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
    return {"candidates_inserted": len(ids)}


async def _run_consolidate_job(consolidator: ConsolidatorService,
                                  payload: dict) -> dict:
    result = await consolidator.run(payload["tenant_id"], payload["user_id"])
    return {
        "run_id": str(result.run_id),
        "items_classified": result.items_classified,
        "counts": dataclasses.asdict(result.counts),
        "skills_proposed": result.skills_proposed,
        "cost_usd": result.cost_usd,
        "status": result.status,
    }


async def process_one_job(timeout: int = 30) -> bool:
    pg, o, r, extractor, consolidator = await _build_pipeline()
    try:
        job = await r.dequeue(timeout=timeout)
        if not job:
            return False
        job_id = job["job_id"]
        await r.mark_in_progress(job_id)
        try:
            payload = job["payload"]
            job_type = job.get("job_type", "ingest_message")
            if job_type == "ingest_message":
                result = await _run_ingest_job(extractor, payload)
            elif job_type == "consolidate_user":
                result = await _run_consolidate_job(consolidator, payload)
            else:
                raise ValueError(f"Unknown job_type: {job_type}")
            await r.mark_done(job_id, result)
        except Exception as e:
            await r.mark_failed(job_id, str(e)[:200])
        return True
    finally:
        await pg.close()
        await o.close()
        await r.close()


THRESHOLD_INTERVAL = int(os.environ.get("BRAINAI_THRESHOLD_WATCH_INTERVAL", "60"))
THRESHOLD = int(os.environ.get("BRAINAI_L2_CONSOLIDATION_THRESHOLD", "50"))


async def threshold_watch_loop():
    """Background loop: every THRESHOLD_INTERVAL seconds, scan for users
    with >= THRESHOLD pending L2 items and enqueue consolidate_user jobs."""
    while True:
        try:
            pg = PostgresAdapter(os.environ["DATABASE_URL"])
            r = RedisJobQueue(os.environ.get("REDIS_URL",
                                              "redis://localhost:6380/0"))
            await pg.connect()
            await r.connect()
            try:
                rows = await pg.fetch(
                    """
                    SELECT l.tenant_id, l.user_id
                    FROM l2_buffer l
                    WHERE l.status = 'pending'
                    GROUP BY l.tenant_id, l.user_id
                    HAVING COUNT(*) >= $1
                    """,
                    THRESHOLD,
                )
                for row in rows:
                    tenant_id = row["tenant_id"]
                    user_id = row["user_id"]
                    # Skip if a recent run is still running for this user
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
                    await r.enqueue("consolidate_user", {
                        "tenant_id": tenant_id, "user_id": user_id,
                    })
            finally:
                await pg.close()
                await r.close()
        except Exception:  # pragma: no cover
            pass
        await asyncio.sleep(THRESHOLD_INTERVAL)


async def run_forever():
    # Spawn threshold watcher alongside the dequeue loop
    asyncio.create_task(threshold_watch_loop())
    while True:
        processed = await process_one_job(timeout=10)
        if not processed:
            await asyncio.sleep(1)


if __name__ == "__main__":
    asyncio.run(run_forever())
