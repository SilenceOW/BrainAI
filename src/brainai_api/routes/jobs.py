from fastapi import APIRouter, Depends, HTTPException

from brainai_core.adapters.redis_adapter import RedisJobQueue
from brainai_core.domain.types import Tenant
from brainai_api.deps import auth_required, get_redis
from brainai_api.schemas import JobStatusResponse

router = APIRouter()


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def job_status(job_id: str,
                      tenant: Tenant = Depends(auth_required),
                      r: RedisJobQueue = Depends(get_redis)):
    s = await r.get_status(job_id, require_tenant_id=tenant.id)
    if not s:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    return JobStatusResponse(
        job_id=s.job_id, status=s.status,
        result=s.result, error=s.error,
        queued_at=s.queued_at, completed_at=s.completed_at,
    )
