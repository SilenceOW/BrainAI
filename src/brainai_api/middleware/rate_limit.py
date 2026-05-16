"""Per-tenant rate limiting via in-process sliding window counter.

The check runs inside `auth_required` after the tenant is resolved so that
`tenant.rate_limit_rpm` is available. This sidesteps slowapi's key-function
ordering problem (slowapi's key_func fires before FastAPI Depends resolution,
so request.state.tenant is not yet populated at that point).

Architecture:
  - `_counters`: dict[tenant_id → deque[float]] of request timestamps (epoch s)
  - Window: 60 seconds (1 minute)
  - Thread-safety: single asyncio event loop — no locking needed
  - Unauthenticated traffic: not covered here (auth middleware raises 401 first)

slowapi is declared as a package dependency (pyproject.toml) and the module-level
`limiter` singleton is exposed so app.py can attach it to app.state for
any future decorator-based routes. The actual enforcement uses
`check_rate_limit()` called from auth_required.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque

from fastapi import HTTPException
from fastapi import Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from brainai_core.domain.types import Tenant


# ── in-process sliding window store ──────────────────────────────────────────
_WINDOW_SECONDS = 60.0

# tenant_id → deque of float timestamps (epoch seconds)
_counters: dict[str, deque[float]] = defaultdict(deque)


def check_rate_limit(tenant: Tenant) -> None:
    """Raise HTTP 429 if tenant has exceeded rate_limit_rpm in the last minute.

    Call this from inside auth_required (or any route dependency) after the
    Tenant object is resolved — that guarantees rate_limit_rpm is populated.

    Raises:
        HTTPException(429) with Retry-After header if limit exceeded.
    """
    now = time.monotonic()
    window_start = now - _WINDOW_SECONDS
    bucket = _counters[tenant.id]

    # Evict timestamps outside the sliding window
    while bucket and bucket[0] < window_start:
        bucket.popleft()

    if len(bucket) >= tenant.rate_limit_rpm:
        # Earliest request in the window expires in `retry_after` seconds
        retry_after = max(1, int(_WINDOW_SECONDS - (now - bucket[0])) + 1)
        raise HTTPException(
            status_code=429,
            detail={
                "error": "rate_limit_exceeded",
                "retry_after_s": retry_after,
            },
            headers={"Retry-After": str(retry_after)},
        )

    bucket.append(now)


# ── slowapi singleton (attached to app.state for future decorator use) ────────

def tenant_key(request: Request) -> str:
    """Bucket key — tenant.id if authed, else client IP."""
    tenant = getattr(request.state, "tenant", None)
    if tenant is not None:
        return f"tenant:{tenant.id}"
    return f"ip:{get_remote_address(request)}"


# Module-level singleton; attached to app.state in app.py
limiter = Limiter(key_func=tenant_key, default_limits=["60/minute"])
