from fastapi import APIRouter, Depends, HTTPException

from brainai_core.domain.types import Tenant
from brainai_api.deps import auth_required

router = APIRouter()


@router.post("/consolidate", status_code=501)
async def consolidate(payload: dict,
                       tenant: Tenant = Depends(auth_required)):
    raise HTTPException(
        status_code=501,
        detail="ConsolidatorService is not implemented in Phase 2 (targets Phase 3).",
    )
