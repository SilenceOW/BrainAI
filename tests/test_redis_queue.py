import os
import asyncio
import pytest

from brainai_core.adapters.redis_adapter import RedisJobQueue

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6380/0")


@pytest.mark.asyncio
async def test_enqueue_and_get_status():
    q = RedisJobQueue(REDIS_URL)
    await q.connect()
    try:
        job_id = await q.enqueue("test_job", {"foo": "bar"})
        assert isinstance(job_id, str)
        status = await q.get_status(job_id)
        assert status.status in ("queued", "in_progress")
    finally:
        await q.close()


@pytest.mark.asyncio
async def test_mark_done():
    q = RedisJobQueue(REDIS_URL)
    await q.connect()
    try:
        job_id = await q.enqueue("test_job", {"x": 1})
        await q.mark_done(job_id, result={"ok": True})
        status = await q.get_status(job_id)
        assert status.status == "done"
        assert status.result == {"ok": True}
    finally:
        await q.close()


@pytest.mark.asyncio
async def test_mark_failed():
    q = RedisJobQueue(REDIS_URL)
    await q.connect()
    try:
        job_id = await q.enqueue("test_job", {})
        await q.mark_failed(job_id, error="boom")
        status = await q.get_status(job_id)
        assert status.status == "failed"
        assert status.error == "boom"
    finally:
        await q.close()
