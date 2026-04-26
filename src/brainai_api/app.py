"""FastAPI app + lifespan. Wires DI globals at startup."""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.adapters.redis_adapter import RedisJobQueue
from brainai_api.deps import set_globals
from brainai_api.routes import (
    consolidate, health, jobs, memories, messages, recall,
)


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
app.include_router(messages.router, prefix="/v1")
app.include_router(recall.router, prefix="/v1")
app.include_router(memories.router, prefix="/v1")
app.include_router(consolidate.router, prefix="/v1")
app.include_router(jobs.router, prefix="/v1")
app.include_router(health.router, prefix="/v1")
