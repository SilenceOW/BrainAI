"""FastAPI app + lifespan. Wires DI globals at startup."""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.requests import Request

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.adapters.redis_adapter import RedisJobQueue
from brainai_api.deps import set_globals
from brainai_api.routes import (
    consolidate, health, jobs, memories, messages, recall,
)

_BODY_SIZE_LIMIT = 1_048_576  # 1 MB — V6.4 body-size cap


@asynccontextmanager
async def lifespan(app: FastAPI):
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    o = OpenRouterAdapter(api_key=os.environ["OPENROUTER_API_KEY"])
    r = RedisJobQueue(os.environ.get("REDIS_URL", "redis://localhost:6380/0"))
    await pg.connect()
    await r.connect()
    set_globals(pg, o, r)
    try:
        yield
    finally:
        await pg.close()
        await o.close()
        await r.close()


app = FastAPI(title="BrainAI v0.2 API", lifespan=lifespan)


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


app.include_router(messages.router, prefix="/v1")
app.include_router(recall.router, prefix="/v1")
app.include_router(memories.router, prefix="/v1")
app.include_router(consolidate.router, prefix="/v1")
app.include_router(jobs.router, prefix="/v1")
app.include_router(health.router, prefix="/v1")
