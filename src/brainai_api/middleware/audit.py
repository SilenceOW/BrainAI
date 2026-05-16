"""Structured per-request audit logging to Postgres `audit_log` table.

Captures: method, path, status, latency, authenticated tenant/user (if any),
client IP, user-agent. Failures inside the middleware NEVER fail the request.

The middleware holds a callable that returns the active PostgresAdapter so it
can be registered at module load time (before lifespan runs) without needing
an already-connected pool.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Awaitable, Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from brainai_core.adapters.postgres import PostgresAdapter

log = logging.getLogger(__name__)


class AuditLogMiddleware(BaseHTTPMiddleware):
    """Middleware that writes one structured row to `audit_log` per request.

    Accepts either a `PostgresAdapter` instance or a zero-arg callable that
    returns one (lazy accessor). The callable form lets the middleware be
    registered at app-creation time while the pool is still connected at
    lifespan startup (as is the case with the module-level `get_postgres()`
    accessor in deps.py).
    """

    def __init__(self, app, pg: PostgresAdapter | Callable[[], PostgresAdapter]):
        super().__init__(app)
        self._pg_or_getter = pg

    def _pg(self) -> PostgresAdapter:
        if callable(self._pg_or_getter):
            return self._pg_or_getter()
        return self._pg_or_getter

    async def _write_audit_safe(
        self,
        request: Request,
        *,
        status_code: int,
        latency_ms: int,
        request_id: str,
        client_ip: str | None,
        user_agent: str,
        error_text: str | None,
    ) -> None:
        """Insert an audit row; swallows all exceptions so caller is never broken."""
        tenant = getattr(request.state, "tenant", None)
        user_id = getattr(request.state, "user_id", None)
        tenant_id = tenant.id if tenant is not None else None

        try:
            await self._pg().execute(
                """
                INSERT INTO audit_log
                    (tenant_id, user_id, method, path, status_code,
                     latency_ms, request_id, client_ip, user_agent, error)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                """,
                tenant_id, user_id, request.method, request.url.path,
                status_code, latency_ms, request_id, client_ip,
                user_agent, error_text,
            )
        except Exception as audit_err:
            log.exception("audit log write failed: %s", audit_err)

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = request_id
        client_ip = request.client.host if request.client else None
        user_agent = (request.headers.get("user-agent") or "")[:512]

        start = time.perf_counter()
        try:
            response: Response = await call_next(request)
            status_code = response.status_code
        except Exception as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            await self._write_audit_safe(
                request,
                status_code=500,
                latency_ms=latency_ms,
                request_id=request_id,
                client_ip=client_ip,
                user_agent=user_agent,
                error_text=f"{type(exc).__name__}: {exc}"[:512],
            )
            raise

        latency_ms = int((time.perf_counter() - start) * 1000)
        await self._write_audit_safe(
            request,
            status_code=status_code,
            latency_ms=latency_ms,
            request_id=request_id,
            client_ip=client_ip,
            user_agent=user_agent,
            error_text=None,
        )
        # Propagate request_id to client for log correlation
        response.headers["x-request-id"] = request_id
        return response
