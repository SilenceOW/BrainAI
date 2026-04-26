from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import Tenant
from brainai_core.layers.l3_episodic import _row_to_memory
from brainai_api.deps import auth_required, get_postgres
from brainai_api.schemas import (
    ForgetRequest, ForgetResponse, MemoryItem,
)

router = APIRouter()


@router.get("/memories")
async def list_memories(
    user_id: str = Query(...),
    memory_type: Literal["episodic", "semantic", "procedural", "strategy",
                          "guardrail", "prospective"] | None = None,
    limit: int = Query(50, ge=1, le=500),
    include_inactive: bool = False,
    tenant: Tenant = Depends(auth_required),
    pg: PostgresAdapter = Depends(get_postgres),
):
    sql_parts = ["SELECT * FROM memories WHERE tenant_id=$1 AND user_id=$2"]
    args: list = [tenant.id, user_id]
    if not include_inactive:
        sql_parts.append("AND is_active")
    if memory_type:
        sql_parts.append("AND memory_type=$3")
        args.append(memory_type)
    sql_parts.append(f"ORDER BY created_at DESC LIMIT ${len(args)+1}")
    args.append(limit)
    rows = await pg.fetch(" ".join(sql_parts), *args)
    items = [_row_to_memory(r) for r in rows]
    return {
        "memories": [
            MemoryItem(
                id=str(m.id), memory_type=m.memory_type.value, content=m.content,
                confidence=m.confidence, significance=m.significance,
                valid_at=m.valid_at, invalid_at=m.invalid_at, metadata=m.metadata,
            ).model_dump()
            for m in items
        ],
    }


@router.post("/forget", response_model=ForgetResponse)
async def forget(
    req: ForgetRequest,
    tenant: Tenant = Depends(auth_required),
    pg: PostgresAdapter = Depends(get_postgres),
) -> ForgetResponse:
    forgotten: list[str] = []
    if req.memory_id:
        await pg.execute(
            "UPDATE memories SET is_active=FALSE "
            "WHERE id=$1 AND tenant_id=$2 AND user_id=$3",
            UUID(req.memory_id), tenant.id, req.user_id,
        )
        forgotten.append(req.memory_id)
    elif req.query:
        # Phase 2: simple substring search; Phase 3+ uses retriever
        rows = await pg.fetch(
            "SELECT id FROM memories WHERE tenant_id=$1 AND user_id=$2 "
            "AND is_active AND content ILIKE $3 LIMIT 3",
            tenant.id, req.user_id, f"%{req.query}%",
        )
        for r in rows:
            await pg.execute("UPDATE memories SET is_active=FALSE WHERE id=$1", r["id"])
            forgotten.append(str(r["id"]))
    return ForgetResponse(forgotten=forgotten)
