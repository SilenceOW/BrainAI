"""FastAPI dependency factories. Each route pulls only what it needs.
No God-class orchestrator."""

import os
from functools import lru_cache

from fastapi import Depends, Header, HTTPException, Request

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.adapters.redis_adapter import RedisJobQueue
from brainai_core.domain.types import Tenant
from brainai_core.layers.l2_short_term import L2ShortTermBuffer
from brainai_core.layers.l3_episodic import L3EpisodicStore
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore
from brainai_core.layers.l6_prospective import L6ProspectiveStore
from brainai_core.services.consolidation.classifier import ActionClassifier
from brainai_core.services.consolidation.clustering import ClusteringService
from brainai_core.services.consolidation.dispatcher import ActionDispatcher
from brainai_core.services.consolidation.entity import EntityNormalizer
from brainai_core.services.consolidation.negation_regex import NegationCascadeRouter
from brainai_core.services.consolidation.skill_miner import SkillMiner
from brainai_core.services.consolidation.skip_rule import ExpandedSkipRule
from brainai_core.services.consolidation.skip_verify import SkipVerifyGate
from brainai_core.services.consolidator import ConsolidatorService
from brainai_core.services.extractor import ExtractorService
from brainai_core.services.layer_router import LayerRouter
from brainai_core.services.privacy_aggregator import PrivacyAggregator
from brainai_core.services.rerank import DeepSeekReranker
from brainai_core.services.retriever import RetrieverService
from brainai_api.auth import resolve_tenant
from brainai_api.middleware.rate_limit import check_rate_limit


# Module-global singletons (initialized in app lifespan)
_pg: PostgresAdapter | None = None
_o: OpenRouterAdapter | None = None
_r: RedisJobQueue | None = None
_privacy_agg: PrivacyAggregator | None = None


def set_globals(pg, o, r, privacy_agg: PrivacyAggregator | None = None):
    global _pg, _o, _r, _privacy_agg
    _pg, _o, _r = pg, o, r
    _privacy_agg = privacy_agg


def get_postgres() -> PostgresAdapter:
    assert _pg, "PostgresAdapter not initialized — call set_globals() in lifespan"
    return _pg


def get_openrouter() -> OpenRouterAdapter:
    assert _o
    return _o


def get_redis() -> RedisJobQueue:
    assert _r
    return _r


def get_privacy_aggregator() -> PrivacyAggregator | None:
    """Returns the configured aggregator or None if PRIVACY_AGG_ENABLED is
    false / lifespan didn't construct one."""
    return _privacy_agg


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


def get_layer_router(
    l3=Depends(get_l3),
    l4=Depends(get_l4),
    l5=Depends(get_l5),
    l6=Depends(get_l6),
) -> LayerRouter:
    return LayerRouter(l3=l3, l4=l4, l5=l5, l6=l6)


def get_entity_normalizer(o=Depends(get_openrouter)) -> EntityNormalizer:
    return EntityNormalizer(o)


def get_skip_rule() -> ExpandedSkipRule:
    return ExpandedSkipRule()


def get_skip_verify(o=Depends(get_openrouter)) -> SkipVerifyGate:
    return SkipVerifyGate(o)


def get_negation_router() -> NegationCascadeRouter:
    return NegationCascadeRouter()


def get_action_classifier(
    o=Depends(get_openrouter),
    skip_rule=Depends(get_skip_rule),
    skip_verify=Depends(get_skip_verify),
    negation_router=Depends(get_negation_router),
) -> ActionClassifier:
    return ActionClassifier(
        openrouter=o, skip_rule=skip_rule,
        skip_verify=skip_verify, negation_router=negation_router,
    )


def get_clusterer() -> ClusteringService:
    return ClusteringService()


def get_action_dispatcher(
    layer_router=Depends(get_layer_router),
    pg=Depends(get_postgres), o=Depends(get_openrouter),
    norm=Depends(get_entity_normalizer),
) -> ActionDispatcher:
    # `get_layer_router` already exists in deps.py from Phase 2.5 — reuse.
    return ActionDispatcher(layer_router, pg, o, norm)


def get_skill_miner(
    l3=Depends(get_l3), l4=Depends(get_l4),
    l5=Depends(get_l5), o=Depends(get_openrouter),
) -> SkillMiner:
    # SkillMiner keeps direct L3-L4-L5 access — different access pattern
    # (whole-layer scans for preferences/workflow keywords), not type dispatch.
    return SkillMiner(l3, l4, l5, o)


def get_consolidator(
    l2=Depends(get_l2),
    clusterer=Depends(get_clusterer),
    classifier=Depends(get_action_classifier),
    dispatcher=Depends(get_action_dispatcher),
    miner=Depends(get_skill_miner),
    pg=Depends(get_postgres), o=Depends(get_openrouter),
) -> ConsolidatorService:
    return ConsolidatorService(
        l2=l2,
        clusterer=clusterer, classifier=classifier,
        dispatcher=dispatcher, skill_miner=miner,
        db=pg, embedder=o,
    )


async def auth_required(
    request: Request,
    authorization: str = Header(None),
    pg: PostgresAdapter = Depends(get_postgres),
) -> Tenant:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    api_key = authorization.removeprefix("Bearer ").strip()
    t = await resolve_tenant(pg, api_key)
    if not t:
        raise HTTPException(status_code=401, detail="Invalid api_key")
    # Expose resolved tenant on request.state so audit middleware can read it
    # after the handler completes (middleware runs in finally block post-response).
    request.state.tenant = t
    # v0.4 Phase A Task 4: per-tenant rate limit check. Runs here (inside
    # auth_required) so tenant.rate_limit_rpm is available. Raises 429 with
    # Retry-After header if the tenant exceeds their rpm quota.
    check_rate_limit(t)
    return t
