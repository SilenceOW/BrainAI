"""GET /v1/brain/status — real consolidation snapshot for authenticated tenant.

SECURITY: auth required (Bearer token via auth_required). Filters exclusively
by tenant.id from auth context — no cross-tenant data exposure possible.
No synthetic/random data — all values are computed from real DB rows.

Previously this endpoint was intentionally unauthenticated and included a
synthetic SSE particle stream (using random.choice/uniform). Both have been
removed as part of v0.4 security hardening (Phase A, Task 2).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query

from brainai_api.deps import auth_required, get_postgres
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import Tenant

router = APIRouter(prefix="/v1/brain", tags=["brain"])


@router.get("/status")
async def get_brain_status(
    tenant: Annotated[Tenant, Depends(auth_required)],
    pg: PostgresAdapter = Depends(get_postgres),
    limit: int = Query(10, le=50),
) -> dict[str, Any]:
    """Return real status snapshot for the authenticated tenant.

    SECURITY: auth required, filters by tenant.id from auth context only.
    Returns real DB data — no synthetic or randomly-generated values.

    Schema notes (consolidation_runs actual columns):
    - started_at / ended_at: present; duration_ms computed via EXTRACT
    - l2_processed, memories_created, memories_updated: real counters
    - NO duration_ms, memories_processed, completed_at, items_processed,
      clusters_count columns — those were references to non-existent columns
      in the prior demo implementation.
    """
    runs = await pg.fetch(
        """
        SELECT
            id,
            tenant_id,
            user_id,
            status,
            started_at,
            ended_at,
            l2_processed,
            memories_created,
            memories_updated,
            CASE
                WHEN ended_at IS NOT NULL
                    THEN EXTRACT(EPOCH FROM (ended_at - started_at)) * 1000
                ELSE EXTRACT(EPOCH FROM (NOW() - started_at)) * 1000
            END::bigint AS duration_ms
        FROM consolidation_runs
        WHERE tenant_id = $1
        ORDER BY started_at DESC
        LIMIT $2
        """,
        tenant.id,
        limit,
    )

    l2_row = await pg.fetchrow(
        """
        SELECT COUNT(*) AS cnt FROM l2_buffer
        WHERE tenant_id = $1 AND status = 'pending'
        """,
        tenant.id,
    )
    l2_pending = int(l2_row["cnt"]) if l2_row else 0

    mem_row = await pg.fetchrow(
        """
        SELECT COUNT(*) AS cnt FROM memories
        WHERE tenant_id = $1
          AND is_active
          AND invalid_at IS NULL
          AND (expired_at IS NULL OR expired_at > NOW())
        """,
        tenant.id,
    )
    active_memories = int(mem_row["cnt"]) if mem_row else 0

    return {
        "tenant_id": str(tenant.id),
        "snapshot_at": datetime.now(timezone.utc).isoformat(),
        "l2_pending": l2_pending,
        "active_memories": active_memories,
        "recent_runs": [
            {
                "id": str(r["id"]),
                "tenant_id": str(r["tenant_id"]),
                "user_id": r["user_id"],
                "status": r["status"],
                "started_at": r["started_at"].isoformat() if r["started_at"] else None,
                "ended_at": r["ended_at"].isoformat() if r["ended_at"] else None,
                "duration_ms": r["duration_ms"],
                "l2_processed": r["l2_processed"],
                "memories_created": r["memories_created"],
                "memories_updated": r["memories_updated"],
            }
            for r in runs
        ],
    }
