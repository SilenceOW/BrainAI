"""Auth: resolve api_key → Tenant via tenants table.

V2.6 hardening: SHA-256 hashes are compared in Postgres, which is fast and
not strictly constant-time at the storage layer; the dominant timing factor
is index lookup on api_key_hash. We additionally use secrets.compare_digest
when verifying that the resolved row's hash matches the provided key —
this stops Python from short-circuiting on byte mismatch in the
Python-side verify path.
"""

import hashlib
import secrets

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import Tenant


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


async def resolve_tenant(pg: PostgresAdapter, api_key: str) -> Tenant | None:
    h = hash_api_key(api_key)
    row = await pg.fetchrow(
        "SELECT id, name, plan, rate_limit_rpm, api_key_hash "
        "FROM tenants WHERE api_key_hash = $1",
        h,
    )
    if not row:
        return None
    # Defensive constant-time compare on the Python side. Postgres already
    # used the index to find this row, but we re-verify to ensure no
    # short-circuit byte compare leaks information should the index path
    # ever change.
    if not secrets.compare_digest(row["api_key_hash"], h):
        return None
    return Tenant(
        id=row["id"], name=row["name"],
        plan=row["plan"], rate_limit_rpm=row["rate_limit_rpm"],
    )
