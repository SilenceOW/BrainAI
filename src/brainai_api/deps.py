"""FastAPI dependency factories. Each route pulls only what it needs.
No God-class orchestrator."""

import os
from functools import lru_cache

from fastapi import Depends, Header, HTTPException

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.adapters.redis_adapter import RedisJobQueue
from brainai_core.domain.types import Tenant
from brainai_core.layers.l2_short_term import L2ShortTermBuffer
from brainai_core.layers.l3_episodic import L3EpisodicStore
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore
from brainai_core.layers.l6_prospective import L6ProspectiveStore
from brainai_core.services.consolidator import ConsolidatorService
from brainai_core.services.extractor import ExtractorService
from brainai_core.services.layer_router import LayerRouter
from brainai_core.services.rerank import DeepSeekReranker
from brainai_core.services.retriever import RetrieverService
from brainai_api.auth import resolve_tenant


# Module-global singletons (initialized in app lifespan)
_pg: PostgresAdapter | None = None
_o: OpenRouterAdapter | None = None
_r: RedisJobQueue | None = None


def set_globals(pg, o, r):
    global _pg, _o, _r
    _pg, _o, _r = pg, o, r


def get_postgres() -> PostgresAdapter:
    assert _pg, "PostgresAdapter not initialized — call set_globals() in lifespan"
    return _pg


def get_openrouter() -> OpenRouterAdapter:
    assert _o
    return _o


def get_redis() -> RedisJobQueue:
    assert _r
    return _r


def get_l2(pg=Depends(get_postgres),
           o=Depends(get_openrouter)) -> L2ShortTermBuffer:
    return L2ShortTermBuffer(pg, o)


def get_l3(pg=Depends(get_postgres)) -> L3EpisodicStore:
    return L3EpisodicStore(pg)


def get_l4(pg=Depends(get_postgres),
           o=Depends(get_openrouter)) -> L4SemanticStore:
    return L4SemanticStore(pg, o)


def get_l5(pg=Depends(get_postgres)) -> L5SkillsStore:
    return L5SkillsStore(pg)


def get_l6(pg=Depends(get_postgres)) -> L6ProspectiveStore:
    return L6ProspectiveStore(pg)


def get_reranker(o=Depends(get_openrouter)) -> DeepSeekReranker:
    return DeepSeekReranker(o)


def get_extractor(o=Depends(get_openrouter),
                  l2=Depends(get_l2),
                  l4=Depends(get_l4)) -> ExtractorService:
    return ExtractorService(o, l2, l4)


def get_retriever(l2=Depends(get_l2), l3=Depends(get_l3),
                  l4=Depends(get_l4), l5=Depends(get_l5),
                  l6=Depends(get_l6),
                  rer=Depends(get_reranker),
                  o=Depends(get_openrouter),
                  pg=Depends(get_postgres)) -> RetrieverService:
    return RetrieverService(l2, l3, l4, l5, l6, rer, o, pg)


def get_consolidator() -> ConsolidatorService:
    return ConsolidatorService()


def get_layer_router(
    l3=Depends(get_l3),
    l4=Depends(get_l4),
    l5=Depends(get_l5),
    l6=Depends(get_l6),
) -> LayerRouter:
    return LayerRouter(l3=l3, l4=l4, l5=l5, l6=l6)


async def auth_required(
    authorization: str = Header(None),
    pg: PostgresAdapter = Depends(get_postgres),
) -> Tenant:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    api_key = authorization.removeprefix("Bearer ").strip()
    t = await resolve_tenant(pg, api_key)
    if not t:
        raise HTTPException(status_code=401, detail="Invalid api_key")
    return t
