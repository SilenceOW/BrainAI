from fastapi import APIRouter, Depends

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.adapters.redis_adapter import RedisJobQueue
from brainai_api.deps import get_postgres, get_redis
from brainai_api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(pg: PostgresAdapter = Depends(get_postgres),
                  r: RedisJobQueue = Depends(get_redis)) -> HealthResponse:
    components: dict[str, str] = {}
    try:
        await pg.fetch("SELECT 1")
        components["postgres"] = "ok"
    except Exception as e:
        components["postgres"] = f"error: {e}"
    try:
        if r._r is not None:
            await r._r.ping()
            components["redis"] = "ok"
        else:
            components["redis"] = "not connected"
    except Exception as e:
        components["redis"] = f"error: {e}"
    components["openrouter"] = "ok"  # not actively pinged

    status = "ok" if all(v == "ok" for v in components.values()) else "degraded"
    return HealthResponse(status=status, components=components)  # type: ignore[arg-type]
