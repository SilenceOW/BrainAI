from fastapi import APIRouter, Depends, HTTPException

from brainai_core.domain.privacy import has_sensitive
from brainai_core.domain.types import (
    MemoryType, RetrieveRequest, Tenant,
)
from brainai_core.services.retriever import RetrieverService
from brainai_api.deps import auth_required, get_retriever
from brainai_api.schemas import (
    MemoryItem, RecallRequest, RecallResponse,
)

router = APIRouter()


@router.post("/recall", response_model=RecallResponse)
async def recall(
    req: RecallRequest,
    tenant: Tenant = Depends(auth_required),
    retriever: RetrieverService = Depends(get_retriever),
) -> RecallResponse:
    # V5.4 — Privacy filter on recall query: prevent sensitive data
    # from being sent to embedding/reranker third-party APIs.
    is_blocked, hits = has_sensitive(req.query)
    if is_blocked:
        raise HTTPException(
            status_code=422,
            detail=f"recall query contains sensitive content blocked by privacy filter: {','.join(hits)}",
        )

    types = ([MemoryType(t) for t in req.memory_types]
             if req.memory_types else None)
    rr = RetrieveRequest(
        tenant_id=tenant.id, user_id=req.user_id, query=req.query,
        k=req.k, memory_types=types, as_of=req.as_of,
        include_invalidated=req.include_invalidated,
    )
    result = await retriever.retrieve(rr)
    return RecallResponse(
        memories=[MemoryItem.from_memory(m) for m in result.memories],
        cost_usd=result.cost_usd, latency_ms=result.latency_ms,
    )
