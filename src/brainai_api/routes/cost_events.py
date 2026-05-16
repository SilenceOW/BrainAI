"""GET /v1/cost-events — aggregated cost breakdown for Usage screen.

SECURITY: filters exclusively by tenant.id from auth context.
Does NOT accept org_slug or tenant_id from query parameters —
doing so would be a cross-tenant leak (any bearer token could read
any tenant's cost data by passing their org_slug).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from brainai_api.deps import auth_required, get_postgres
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.cost_events import aggregate_cost_breakdown
from brainai_core.domain.types import Tenant

router = APIRouter(tags=["cost-events"])


class BreakdownEntryOut(BaseModel):
    key: str
    category: str
    cost_usd: float
    count: int


class CostEventsResponse(BaseModel):
    org_slug: str
    range: dict
    total_usd: float
    breakdown_by_stage: list[BreakdownEntryOut]
    breakdown_by_agent: list[BreakdownEntryOut]
    breakdown_by_model: list[BreakdownEntryOut]


@router.get("/cost-events", response_model=CostEventsResponse)
async def get_cost_events(
    days: int = Query(30, ge=1, le=365),
    tenant: Tenant = Depends(auth_required),
    pg: PostgresAdapter = Depends(get_postgres),
) -> CostEventsResponse:
    """List cost events for the authenticated tenant only.

    SECURITY: filters by tenant.id from auth context. Does NOT accept
    org_slug or tenant_id from query (would be a cross-tenant leak).
    """
    until = datetime.now(timezone.utc)
    since = until - timedelta(days=days)

    rows = await pg.fetch(
        """
        SELECT pipeline_stage, agent, model, cost_usd, occurred_at
        FROM cost_events
        WHERE org_slug = $1 AND occurred_at >= $2
        ORDER BY occurred_at DESC
        """,
        tenant.id,
        since,
    )
    events = [dict(r) for r in rows]
    agg = aggregate_cost_breakdown(events)

    def to_out(entries):
        return [
            BreakdownEntryOut(
                key=e.key, category=e.category, cost_usd=e.cost_usd, count=e.count
            )
            for e in entries
        ]

    return CostEventsResponse(
        org_slug=tenant.id,
        range={"from": since.isoformat(), "to": until.isoformat()},
        total_usd=agg["total_usd"],
        breakdown_by_stage=to_out(agg["by_stage"]),
        breakdown_by_agent=to_out(agg["by_agent"]),
        breakdown_by_model=to_out(agg["by_model"]),
    )
