from fastapi import APIRouter, Depends, HTTPException

from brainai_core.adapters.redis_adapter import RedisJobQueue
from brainai_core.domain.privacy import has_sensitive
from brainai_core.domain.types import Tenant
from brainai_api.deps import auth_required, get_redis
from brainai_api.schemas import MessagesIngestRequest, MessagesIngestResponse

router = APIRouter()


@router.post("/messages", response_model=MessagesIngestResponse, status_code=202)
async def ingest(req: MessagesIngestRequest,
                  tenant: Tenant = Depends(auth_required),
                  r: RedisJobQueue = Depends(get_redis)) -> MessagesIngestResponse:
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
