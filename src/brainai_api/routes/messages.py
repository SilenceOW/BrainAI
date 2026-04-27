import logging

from fastapi import APIRouter, Depends, HTTPException

from brainai_core.adapters.redis_adapter import RedisJobQueue
from brainai_core.domain.privacy import has_sensitive
from brainai_core.domain.types import Tenant
from brainai_core.services.privacy_aggregator import PrivacyAggregator
from brainai_api.deps import (
    auth_required, get_privacy_aggregator, get_redis,
)
from brainai_api.schemas import MessagesIngestRequest, MessagesIngestResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/messages", response_model=MessagesIngestResponse, status_code=202)
async def ingest(
    req: MessagesIngestRequest,
    tenant: Tenant = Depends(auth_required),
    r: RedisJobQueue = Depends(get_redis),
    agg: PrivacyAggregator | None = Depends(get_privacy_aggregator),
) -> MessagesIngestResponse:
    # V5.6 — Privacy filter on assistant_response: prevent storing sensitive
    # data (passwords, tokens, card numbers) from the assistant turn into
    # the memory pipeline (L2 buffer → extractor → semantic store).
    if req.assistant_response is not None:
        is_blocked, hits = has_sensitive(req.assistant_response)
        if is_blocked:
            raise HTTPException(
                status_code=422,
                detail=f"assistant_response contains sensitive content blocked by privacy filter: {','.join(hits)}",
            )

    # Per-message screen on user_message (V5.0/V5.1/V5.3).
    is_blocked, hits = has_sensitive(req.user_message)

    # V5.2 — multi-turn aggregator. Best-effort: if Redis is unavailable,
    # fall back to per-message check only and continue.
    if not is_blocked and agg is not None:
        try:
            agg_space, agg_concat = await agg.push_and_aggregate(
                tenant.id, req.user_id, req.user_message,
            )
            for variant in (agg_space, agg_concat):
                if variant == req.user_message:
                    continue
                v_blocked, v_hits = has_sensitive(variant)
                if v_blocked:
                    is_blocked = True
                    hits = sorted(set(hits + v_hits + ["multi_turn"]))
                    break
        except Exception as e:  # noqa: BLE001
            logger.warning("privacy_aggregator unavailable: %s: %s",
                            type(e).__name__, e)

    if is_blocked:
        raise HTTPException(
            status_code=422,
            detail=f"user_message contains sensitive content blocked by privacy filter: {','.join(hits)}",
        )

    payload = {
        "tenant_id": tenant.id,
        "user_id": req.user_id,
        "chat_id": req.chat_id,
        "user_message": req.user_message,
        "assistant_response": req.assistant_response,
        "recent_messages": [m.model_dump() for m in req.recent_messages],
        "references_date": req.references_date.isoformat() if req.references_date else None,
    }
    job_id = await r.enqueue("ingest_message", payload)
    status = await r.get_status(job_id)
    assert status
    return MessagesIngestResponse(job_id=job_id, queued_at=status.queued_at)
