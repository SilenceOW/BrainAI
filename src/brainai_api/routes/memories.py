from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

from asyncpg.exceptions import UniqueViolationError
from fastapi import APIRouter, Depends, HTTPException, Query

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.privacy import has_sensitive
from brainai_core.domain.types import Memory, MemoryType, Tenant
from brainai_core.layers.l3_episodic import _row_to_memory
from brainai_core.services.layer_router import LayerRouter
from brainai_api.deps import (
    auth_required, get_layer_router, get_openrouter, get_postgres,
)
from brainai_api.schemas import (
    BulkImportItem, BulkImportItemResult, BulkImportRequest, BulkImportResponse,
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
        "memories": [MemoryItem.from_memory(m).model_dump() for m in items],
    }


@router.post("/forget", response_model=ForgetResponse)
async def forget(
    req: ForgetRequest,
    tenant: Tenant = Depends(auth_required),
    pg: PostgresAdapter = Depends(get_postgres),
) -> ForgetResponse:
    forgotten: list[str] = []
    if req.memory_id:
        rows = await pg.fetch(
            "UPDATE memories SET is_active=FALSE, invalid_at=NOW() "
            "WHERE id=$1 AND tenant_id=$2 AND user_id=$3 AND is_active "
            "RETURNING id",
            UUID(req.memory_id), tenant.id, req.user_id,
        )
        for r in rows:
            forgotten.append(str(r["id"]))
    elif req.query:
        # Phase 2: retrieve by embedding similarity; ILIKE removed (bitemporal RETRACT).
        # For now: exact-match only (no ILIKE) — retriever integration is Phase 3+.
        rows = await pg.fetch(
            "SELECT id FROM memories WHERE tenant_id=$1 AND user_id=$2 "
            "AND is_active AND content = $3 LIMIT 3",
            tenant.id, req.user_id, req.query,
        )
        for r in rows:
            await pg.execute(
                "UPDATE memories SET is_active=FALSE, invalid_at=NOW() WHERE id=$1",
                r["id"],
            )
            forgotten.append(str(r["id"]))
    return ForgetResponse(forgotten=forgotten)


@router.post("/memories/{memory_id}/forget")
async def forget_memory(
    memory_id: UUID,
    tenant: Tenant = Depends(auth_required),
    pg: PostgresAdapter = Depends(get_postgres),
):
    """Soft-delete via bitemporal RETRACT (invalid_at + is_active=false).

    Scoped to authenticated tenant. Replaces ILIKE substring delete.
    """
    row = await pg.fetchrow(
        """
        UPDATE memories
        SET invalid_at = NOW(),
            is_active = FALSE
        WHERE id = $1
          AND tenant_id = $2
          AND invalid_at IS NULL
        RETURNING id, memory_type, content
        """,
        memory_id, tenant.id,
    )
    if not row:
        raise HTTPException(404, "memory not found or already retracted")
    return {"id": str(memory_id), "status": "retracted"}


# ─────────────── Phase 2.5: bulk-import ───────────────


_BULK_IMPORT_MAX_ITEMS = 100


async def _find_existing_by_client_id(
    pg: PostgresAdapter, tenant_id: str, client_id: str,
) -> UUID | None:
    row = await pg.fetchrow(
        "SELECT id FROM memories WHERE tenant_id=$1 AND client_id=$2 LIMIT 1",
        tenant_id, client_id,
    )
    return row["id"] if row else None


def _build_memory(
    item: BulkImportItem, tenant_id: str, embedding: list[float],
) -> Memory:
    now = datetime.utcnow()
    return Memory(
        id=uuid4(),
        tenant_id=tenant_id,
        user_id=item.user_id,
        memory_type=MemoryType(item.memory_type),
        content=item.content,
        embedding=embedding,
        confidence=item.confidence,
        significance=item.significance,
        source=item.source,
        created_at=now,
        valid_at=item.valid_at,
        invalid_at=item.invalid_at,
        expired_at=None,
        updated_at=now,
        canonical_entity=item.canonical_entity,
        entity_variants=list(item.entity_variants),
        metadata=dict(item.metadata),
        last_referenced=None,
        reference_count=0,
        is_active=True,
        source_l2_ids=[],
    )


@router.post("/memories", response_model=BulkImportResponse)
async def bulk_import_memories(
    req: BulkImportRequest,
    tenant: Tenant = Depends(auth_required),
    pg: PostgresAdapter = Depends(get_postgres),
    o: OpenRouterAdapter = Depends(get_openrouter),
    router_: LayerRouter = Depends(get_layer_router),
) -> BulkImportResponse:
    if len(req.items) > _BULK_IMPORT_MAX_ITEMS:
        raise HTTPException(
            status_code=413,
            detail=f"too many items: {len(req.items)} > {_BULK_IMPORT_MAX_ITEMS}",
        )

    results: list[BulkImportItemResult] = []
    created = duplicate = rejected = 0

    for item in req.items:
        # 1. Privacy filter
        is_blocked, hits = has_sensitive(item.content)
        if is_blocked:
            results.append(BulkImportItemResult(
                client_id=item.client_id, id=None, status="rejected",
                error=f"sensitive content blocked: {','.join(hits)}",
            ))
            rejected += 1
            continue

        # 2. Idempotency check
        if item.client_id:
            existing_id = await _find_existing_by_client_id(
                pg, tenant.id, item.client_id,
            )
            if existing_id is not None:
                results.append(BulkImportItemResult(
                    client_id=item.client_id, id=str(existing_id),
                    status="duplicate",
                ))
                duplicate += 1
                continue

        # 3. Embed
        try:
            embedding = await o.embed(item.content)
        except Exception as e:  # noqa: BLE001
            results.append(BulkImportItemResult(
                client_id=item.client_id, id=None, status="rejected",
                error=f"embedding failed: {type(e).__name__}: {e}",
            ))
            rejected += 1
            continue

        # 4. Layer dispatch + 5. build Memory + 6. insert
        store = router_.route(item.memory_type)
        memory = _build_memory(item, tenant.id, embedding)
        try:
            new_id = await store.insert(memory, client_id=item.client_id)
        except UniqueViolationError:
            existing_id = await _find_existing_by_client_id(
                pg, tenant.id, item.client_id or "",
            )
            if existing_id is not None:
                results.append(BulkImportItemResult(
                    client_id=item.client_id, id=str(existing_id),
                    status="duplicate",
                ))
                duplicate += 1
                continue
            raise
        except Exception as e:  # noqa: BLE001
            results.append(BulkImportItemResult(
                client_id=item.client_id, id=None, status="rejected",
                error=f"db insert failed: {type(e).__name__}: {e}",
            ))
            rejected += 1
            continue

        results.append(BulkImportItemResult(
            client_id=item.client_id, id=str(new_id), status="created",
        ))
        created += 1

    return BulkImportResponse(
        results=results,
        created_count=created,
        duplicate_count=duplicate,
        rejected_count=rejected,
    )
