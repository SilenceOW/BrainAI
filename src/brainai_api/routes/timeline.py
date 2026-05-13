"""Timeline endpoint for Memory Timeline UI in Control Panel."""

import base64
import json
from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from brainai_api.deps import auth_required, get_retriever
from brainai_api.schemas import MemoryItem, TimelineResponse
from brainai_core.domain.types import MemoryType, Tenant
from brainai_core.services.retriever import RetrieverService

router = APIRouter()

_VALID_TYPES = {t.value for t in MemoryType}


def _encode_cursor(created_at: datetime, mem_id: UUID) -> str:
    payload = {
        "after_created_at": created_at.isoformat(),
        "after_id": str(mem_id),
    }
    return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()


def _decode_cursor(cursor: str) -> tuple[datetime, UUID]:
    try:
        payload = json.loads(base64.urlsafe_b64decode(cursor.encode()))
        return (
            datetime.fromisoformat(payload["after_created_at"]),
            UUID(payload["after_id"]),
        )
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid cursor: {exc}")


@router.get("/v1/memories/{user_id}/timeline", response_model=TimelineResponse)
async def get_timeline(
    user_id: str,
    from_: datetime | None = Query(None, alias="from"),
    to: datetime | None = Query(None),
    memory_types: str | None = Query(None, description="comma-separated"),
    include_invalidated: bool = Query(True),
    limit: int = Query(100, ge=1, le=500),
    cursor: str | None = Query(None),
    tenant: Tenant = Depends(auth_required),
    retriever: RetrieverService = Depends(get_retriever),
) -> TimelineResponse:
    types_filter: list[MemoryType] | None = None
    if memory_types:
        type_list = [t.strip() for t in memory_types.split(",") if t.strip()]
        invalid = set(type_list) - _VALID_TYPES
        if invalid:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid memory_types: {sorted(invalid)}",
            )
        types_filter = [MemoryType(t) for t in type_list]

    cursor_created_at: datetime | None = None
    cursor_id: UUID | None = None
    if cursor:
        cursor_created_at, cursor_id = _decode_cursor(cursor)

    # Fetch limit + 1 to detect has_more
    raw = await retriever.list_timeline(
        tenant_id=tenant.id, user_id=user_id,
        from_dt=from_, to_dt=to,
        memory_types=types_filter,
        include_invalidated=include_invalidated,
        limit=limit + 1,
        cursor_created_at=cursor_created_at,
        cursor_id=cursor_id,
    )

    has_more = len(raw) > limit
    page = raw[:limit]
    next_cursor: str | None = None
    if has_more and page:
        last = page[-1]
        next_cursor = _encode_cursor(last.created_at, last.id)

    return TimelineResponse(
        memories=[MemoryItem.from_memory(m) for m in page],
        next_cursor=next_cursor,
        has_more=has_more,
    )
