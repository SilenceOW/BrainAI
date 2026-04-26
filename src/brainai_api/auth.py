"""Auth: resolve api_key → Tenant via tenants table."""

import hashlib

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import Tenant


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


async def resolve_tenant(pg: PostgresAdapter, api_key: str) -> Tenant | None:
    h = hash_api_key(api_key)
    row = await pg.fetchrow(
        "SELECT id, name, plan, rate_limit_rpm FROM tenants WHERE api_key_hash = $1",
        h,
    )
    if not row:
        return None
    return Tenant(
        id=row["id"], name=row["name"],
        plan=row["plan"], rate_limit_rpm=row["rate_limit_rpm"],
    )
