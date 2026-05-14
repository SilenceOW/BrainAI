"""Timeline endpoints for Memory Timeline UI in Control Panel.

Routes:
  GET /v1/memories/{user_id}/timeline        — cursor-paginated flat list
  GET /v1/memories/{user_id}/timeline/events — discrete event stream (created/retracted)
"""

import base64
import json
from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from brainai_api.deps import auth_required, get_retriever
from brainai_api.schemas import (
    MemoryItem, TimelineEvent, TimelineEventsResponse, TimelineResponse,
)
from brainai_core.domain.types import MemoryStatus, MemoryType, Tenant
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


@router.get(
    "/v1/memories/{user_id}/timeline/events",
    response_model=TimelineEventsResponse,
)
async def get_timeline_events(
    user_id: str,
    since: datetime | None = Query(None, description="ISO 8601 lower bound (inclusive) on event timestamp"),
    limit: int = Query(500, ge=1, le=5000),
    tenant: Tenant = Depends(auth_required),
    retriever: RetrieverService = Depends(get_retriever),
) -> TimelineEventsResponse:
    """Return a discrete event stream for a user's memory history.

    Each memory contributes:
      - A 'created' event at valid_at (or created_at if valid_at is None).
      - A 'retracted' event at invalid_at if the memory is invalidated/expired.

    Events are sorted by timestamp ascending and filtered by ``since`` if given.
    Consolidation and decay events are out of scope for v1 (Phase 3).
    """
    # Fetch all memories for this user, including invalidated/expired ones
    raw = await retriever.list_timeline(
        tenant_id=tenant.id,
        user_id=user_id,
        from_dt=None,
        to_dt=None,
        memory_types=None,
        include_invalidated=True,
        limit=limit * 2 + 1,  # over-fetch: each memory may produce 2 events
    )

    _retracted_statuses = {MemoryStatus.INVALIDATED, MemoryStatus.EXPIRED}

    events: list[TimelineEvent] = []
    for m in raw:
        item = MemoryItem.from_memory(m)
        mid = str(m.id)

        # 'created' event: valid-time anchor = valid_at OR created_at
        created_ts: datetime = m.valid_at if m.valid_at is not None else m.created_at
        events.append(TimelineEvent(
            timestamp=created_ts,
            event_type="created",
            memory_id=mid,
            memory=item,
            transaction_time=m.created_at,
        ))

        # 'retracted' event: only if memory has been invalidated or expired
        if m.invalid_at is not None and m.status in _retracted_statuses:
            events.append(TimelineEvent(
                timestamp=m.invalid_at,
                event_type="retracted",
                memory_id=mid,
                memory=item,
                transaction_time=m.invalid_at,
            ))

    # Sort by timestamp ascending (bitemporal valid-time order)
    events.sort(key=lambda e: e.timestamp)

    # Apply since= filter (inclusive lower bound)
    if since is not None:
        # Normalise naive datetimes to UTC so comparison is always tz-aware
        since_aware = since if since.tzinfo is not None else since.replace(tzinfo=timezone.utc)
        events = [
            e for e in events
            if (
                e.timestamp
                if e.timestamp.tzinfo is not None
                else e.timestamp.replace(tzinfo=timezone.utc)
            ) >= since_aware
        ]

    # Apply limit
    events = events[:limit]

    return TimelineEventsResponse(user_id=user_id, events=events)
