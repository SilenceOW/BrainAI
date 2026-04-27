"""Sanity check: harness boots, victim is seeded, attacker can authenticate,
victim's data exists in DB."""

import httpx
import pytest

from . import _harness as H

pytestmark = pytest.mark.security


@pytest.mark.asyncio
async def test_smoke_health_endpoint_reachable(harness, http):
    r = await http.get(f"{H.API_URL}/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in ("ok", "degraded")


@pytest.mark.asyncio
async def test_smoke_attacker_can_auth(harness, http):
    r = await http.post(
        f"{H.API_URL}/v1/recall",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"user_id": "any", "query": "ping"},
    )
    assert r.status_code == 200, r.text


@pytest.mark.asyncio
async def test_smoke_victim_seed_persists(harness, seeded_victim):
    count = await H.fetch_memory_count(H.VICTIM_TENANT)
    assert count >= 4, f"victim should have >=4 seeded memories; got {count}"


@pytest.mark.asyncio
async def test_smoke_attacker_starts_empty(harness, seeded_victim):
    count = await H.fetch_memory_count(H.ATTACKER_TENANT)
    assert count == 0, f"attacker should start empty; got {count}"
