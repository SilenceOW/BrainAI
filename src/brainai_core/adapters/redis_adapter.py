"""Redis-backed job queue. Uses a list for queueing and hashes for job state.
Simpler than full RQ for our needs; if RQ becomes needed (Phase 5+), swap in."""

import json
from datetime import datetime
from uuid import uuid4

import redis.asyncio as redis

from brainai_core.domain.types import JobStatus

QUEUE_KEY = "brainai:jobs:queue"
STATUS_PREFIX = "brainai:jobs:status:"


class RedisJobQueue:
    def __init__(self, url: str):
        self.url = url
        self._r: redis.Redis | None = None

    async def connect(self) -> None:
        self._r = redis.from_url(self.url, decode_responses=True)

    async def close(self) -> None:
        if self._r:
            await self._r.aclose()
            self._r = None

    async def enqueue(self, job_type: str, payload: dict) -> str:
        assert self._r
        job_id = str(uuid4())
        now = datetime.utcnow().isoformat()
        body = json.dumps({"job_id": job_id, "job_type": job_type, "payload": payload})
        await self._r.rpush(QUEUE_KEY, body)
        tenant_id = payload.get("tenant_id", "")
        await self._r.hset(STATUS_PREFIX + job_id, mapping={
            "status": "queued",
            "queued_at": now,
            "result": "",
            "error": "",
            "tenant_id": tenant_id,
        })
        return job_id

    async def dequeue(self, timeout: int = 5) -> dict | None:
        """Worker side. BLPOP with timeout (seconds). Returns parsed body or None."""
        assert self._r
        res = await self._r.blpop(QUEUE_KEY, timeout=timeout)
        if not res:
            return None
        _, body = res
        return json.loads(body)

    async def mark_in_progress(self, job_id: str) -> None:
        assert self._r
        await self._r.hset(STATUS_PREFIX + job_id, "status", "in_progress")

    async def mark_done(self, job_id: str, result: dict) -> None:
        assert self._r
        await self._r.hset(STATUS_PREFIX + job_id, mapping={
            "status": "done",
            "result": json.dumps(result),
            "completed_at": datetime.utcnow().isoformat(),
        })

    async def mark_failed(self, job_id: str, error: str) -> None:
        assert self._r
        await self._r.hset(STATUS_PREFIX + job_id, mapping={
            "status": "failed",
            "error": error,
            "completed_at": datetime.utcnow().isoformat(),
        })

    async def get_status(self, job_id: str,
                          require_tenant_id: str | None = None) -> JobStatus | None:
        """Optionally enforces tenant scope. If require_tenant_id is set
        and the stored tenant_id doesn't match, returns None (callers map to 404)."""
        assert self._r
        h = await self._r.hgetall(STATUS_PREFIX + job_id)
        if not h:
            return None
        if require_tenant_id is not None:
            stored = h.get("tenant_id", "")
            if stored != require_tenant_id:
                return None
        result_json = h.get("result", "")
        completed_str = h.get("completed_at", "")
        return JobStatus(
            job_id=job_id,
            status=h.get("status", "queued"),  # type: ignore[arg-type]
            result=json.loads(result_json) if result_json else None,
            error=h.get("error") or None,
            queued_at=datetime.fromisoformat(h["queued_at"]),
            completed_at=datetime.fromisoformat(completed_str) if completed_str else None,
        )
