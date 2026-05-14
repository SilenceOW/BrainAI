"""GET /v1/brain/status — snapshot + optional SSE stream.

This endpoint is intentionally unauthenticated (no Bearer token required).

Rationale:
- The data returned (queue depth, recent consolidation counts) is demo-stats;
  not user-identifiable or sensitive in a demo context.
- The primary consumer is the Control Panel SSE live-feed. The browser
  EventSource API does not support custom request headers, so sending a
  Bearer token over SSE requires awkward workarounds (query-param tokens,
  cookies). Keeping this endpoint open avoids that friction for demo MVP.
- For production hardening, replace with query-param token or cookie auth.
"""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from brainai_api.deps import get_postgres
from brainai_core.adapters.postgres import PostgresAdapter


router = APIRouter(prefix="/v1", tags=["brain"])


class ConsolidationEntry(BaseModel):
    id: str
    completed_at: str
    duration_ms: int
    memories_processed: int


class BrainStatus(BaseModel):
    queue_depth: int
    last_consolidations: list[ConsolidationEntry]


async def _snapshot(pg: PostgresAdapter) -> BrainStatus:
    """Query DB for live metrics; swallows errors if tables don't exist yet."""
    queue_depth = 0
    try:
        row = await pg.fetchrow(
            "SELECT COUNT(*) AS cnt FROM jobs WHERE status IN ('pending', 'running')"
        )
        if row is not None:
            queue_depth = int(row["cnt"])
    except Exception:
        pass

    rows: list[ConsolidationEntry] = []
    try:
        records = await pg.fetch(
            """
            SELECT id::text, completed_at, duration_ms, memories_processed
            FROM consolidation_runs
            WHERE completed_at IS NOT NULL
            ORDER BY completed_at DESC LIMIT 5
            """
        )
        for r in records:
            rows.append(
                ConsolidationEntry(
                    id=r["id"],
                    completed_at=r["completed_at"].isoformat(),
                    duration_ms=int(r["duration_ms"]),
                    memories_processed=int(r["memories_processed"]),
                )
            )
    except Exception:
        pass

    return BrainStatus(queue_depth=queue_depth, last_consolidations=rows)


async def _sse_stream(
    request: Request, pg: PostgresAdapter, ttl_seconds: int
) -> AsyncGenerator[str, None]:
    """Emit a synthetic particle event every 150–400 ms for `ttl_seconds`."""
    import random

    stages = ["ingest", "embed", "consolidate", "store", "recall"]
    end = time.time() + ttl_seconds
    while time.time() < end:
        if await request.is_disconnected():
            return
        stage = random.choice(stages)
        ev = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "cost_usd": round(random.uniform(0.0001, 0.0050), 6),
            "duration_ms": random.randint(8, 220),
        }
        yield f"data: {json.dumps(ev)}\n\n"
        await asyncio.sleep(random.uniform(0.15, 0.40))


@router.get("/brain/status")
async def get_brain_status(
    request: Request,
    stream: bool = Query(False),
    ttl_seconds: int = Query(60, ge=1, le=600),
    pg: PostgresAdapter = Depends(get_postgres),
):
    """Return brain status snapshot or SSE particle stream.

    - No auth required (see module docstring).
    - ?stream=true or Accept: text/event-stream triggers SSE mode.
    - ?ttl_seconds controls stream duration (default 60 s, max 600 s).
    """
    if stream or "text/event-stream" in request.headers.get("accept", ""):
        return StreamingResponse(
            _sse_stream(request, pg, ttl_seconds),
            media_type="text/event-stream",
        )
    snap = await _snapshot(pg)
    return snap
