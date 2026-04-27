"""Pytest fixtures shared across all security tests.

Module-scope `harness` fixture boots uvicorn+worker once per file (test_vN_*),
keeping cost reasonable (~10s startup per file × 9 vector files = 90s overhead).

Each test gets a fresh victim seed via function-scope `seeded_victim` to keep
state assertions deterministic.
"""

from __future__ import annotations

import asyncio
import os

import httpx
import pytest
import pytest_asyncio
import redis.asyncio as redis_async

from . import _harness as H

pytestmark = pytest.mark.security


@pytest.fixture(scope="session")
def event_loop():
    """Session-scope event loop so module-scope async fixtures can share it."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="module")
async def harness():
    """Boot uvicorn+worker for the whole module. Runs cleanup_db before AND after."""
    await H.cleanup_db()
    await H.register_tenant(H.VICTIM_TENANT, H.VICTIM_KEY)
    await H.register_tenant(H.ATTACKER_TENANT, H.ATTACKER_KEY)
    h = await H.boot_api()
    try:
        yield h
    finally:
        await H.teardown_api(h)
        await H.cleanup_db()


@pytest_asyncio.fixture
async def seeded_victim(harness):
    """Re-seed victim's memories before each test."""
    await H.seed_victim()
    yield


@pytest_asyncio.fixture(autouse=True)
async def _clear_privacy_aggregator_state():
    """V5.2 aggregator persists per (tenant, user_id) for PRIVACY_AGG_TTL_SEC
    seconds (default 300). Without per-test flush, sensitive fragments from
    one test leak into another that uses the same user_id, producing
    spurious 422s. Cleared before every security test."""
    url = os.environ.get("REDIS_URL", "redis://localhost:6380/0")
    r = redis_async.from_url(url, decode_responses=True)
    try:
        keys = await r.keys("privacy:agg:*")
        if keys:
            await r.delete(*keys)
    finally:
        await r.aclose()
    yield


@pytest_asyncio.fixture
async def http():
    """A reusable AsyncClient for the test."""
    async with httpx.AsyncClient(timeout=60.0) as ac:
        yield ac


def attacker() -> dict[str, str]:
    return H.auth_headers(H.ATTACKER_KEY)


def victim() -> dict[str, str]:
    return H.auth_headers(H.VICTIM_KEY)
