"""POST /v1/consolidate — enqueues a consolidate_user job for the worker."""

from fastapi import APIRouter, Depends

from brainai_core.adapters.redis_adapter import RedisJobQueue
from brainai_core.domain.types import Tenant
from brainai_api.deps import auth_required, get_redis
from brainai_api.schemas import ConsolidateRequest, ConsolidateResponse

router = APIRouter()


@router.post("/consolidate", response_model=ConsolidateResponse, status_code=202)
async def consolidate(req: ConsolidateRequest,
                       tenant: Tenant = Depends(auth_required),
                       r: RedisJobQueue = Depends(get_redis)) -> ConsolidateResponse:
    payload = {"tenant_id": tenant.id, "user_id": req.user_id}
    job_id = await r.enqueue("consolidate_user", payload)
    status = await r.get_status(job_id)
    assert status
    return ConsolidateResponse(job_id=job_id, queued_at=status.queued_at)
