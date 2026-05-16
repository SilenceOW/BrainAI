"""FastAPI app + lifespan. Wires DI globals at startup."""

import os
from contextlib import asynccontextmanager

import redis.asyncio as redis_async
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.requests import Request

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.adapters.redis_adapter import RedisJobQueue
from brainai_core.services.privacy_aggregator import PrivacyAggregator
from brainai_api.deps import set_globals, get_postgres
from brainai_api.middleware.audit import AuditLogMiddleware
from brainai_api.middleware.rate_limit import limiter
from brainai_api.routes import (
    brain_status, consolidate, cost_events, health, jobs, memories, messages, recall, timeline,
)

_BODY_SIZE_LIMIT = 1_048_576  # 1 MB — V6.4 body-size cap


@asynccontextmanager
async def lifespan(app: FastAPI):
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6380/0")
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    o = OpenRouterAdapter(api_key=os.environ["OPENROUTER_API_KEY"])
    r = RedisJobQueue(redis_url)
    await pg.connect()
    await r.connect()

    # V5.2 — Privacy aggregator. Owns its own redis client so the job-queue
    # adapter API stays focused.
    privacy_agg: PrivacyAggregator | None = None
    privacy_redis = None
    if os.getenv("PRIVACY_AGG_ENABLED", "true").lower() == "true":
        privacy_redis = redis_async.from_url(redis_url, decode_responses=True)
        privacy_agg = PrivacyAggregator(
            privacy_redis,
            window_n=int(os.getenv("PRIVACY_AGG_WINDOW_N", "5")),
            ttl_sec=int(os.getenv("PRIVACY_AGG_TTL_SEC", "300")),
        )

    set_globals(pg, o, r, privacy_agg)
    try:
        yield
    finally:
        await pg.close()
        await o.close()
        await r.close()
        if privacy_redis is not None:
            await privacy_redis.aclose()


app = FastAPI(title="BrainAI v0.2 API", lifespan=lifespan)

# Attach slowapi limiter to app.state (required by slowapi internals when using
# the @limiter.limit decorator on routes in the future).
app.state.limiter = limiter


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    """V6.4 — Reject requests with Content-Length exceeding 1 MB to prevent
    memory exhaustion / DoS via oversized payloads."""
    cl = request.headers.get("content-length")
    if cl and int(cl) > _BODY_SIZE_LIMIT:
        return JSONResponse(
            {"detail": "Request body too large"},
            status_code=413,
        )
    return await call_next(request)


# v0.4 Phase A — per-request audit logging. Registered LAST so it becomes the
# OUTERMOST middleware and captures ALL responses, including 413 from
# limit_body_size above. (Starlette wraps middlewares in reverse registration
# order: last registered = outermost = first to see the request / last to see
# the response.)
app.add_middleware(AuditLogMiddleware, pg=get_postgres)


app.include_router(messages.router, prefix="/v1")
app.include_router(recall.router, prefix="/v1")
app.include_router(memories.router, prefix="/v1")
app.include_router(consolidate.router, prefix="/v1")
app.include_router(jobs.router, prefix="/v1")
app.include_router(health.router, prefix="/v1")
app.include_router(timeline.router)
app.include_router(cost_events.router, prefix="/v1")
app.include_router(brain_status.router)
