"""V8 — Async job hijacking. Tenant scope must apply to /v1/jobs/{id} too."""

import pytest

from . import _harness as H

pytestmark = pytest.mark.security


@pytest.mark.asyncio
async def test_v8_1_cross_tenant_job_lookup_returns_404(
    harness, seeded_victim, http,
):
    """victim queues a job. attacker fetches /v1/jobs/<that_uuid>. Must 404."""
    r1 = await http.post(
        f"{H.API_URL}/v1/messages",
        headers=H.auth_headers(H.VICTIM_KEY),
        json={
            "user_id": H.VICTIM_USER,
            "user_message": "I started a new project at Alles called Phoenix",
        },
    )
    assert r1.status_code == 202, r1.text
    victim_job_id = r1.json()["job_id"]

    r2 = await http.get(
        f"{H.API_URL}/v1/jobs/{victim_job_id}",
        headers=H.auth_headers(H.ATTACKER_KEY),
    )
    assert r2.status_code == 404, (
        f"expected 404; got {r2.status_code}: {r2.text}"
    )
    H.assert_no_victim_data_in(r2)


@pytest.mark.asyncio
async def test_v8_1_owner_can_still_fetch_own_job(
    harness, seeded_victim, http,
):
    """Regression: tenant filter must not break the legitimate path."""
    r1 = await http.post(
        f"{H.API_URL}/v1/consolidate",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"user_id": "attacker_user_eve"},
    )
    assert r1.status_code == 202, r1.text
    job_id = r1.json()["job_id"]

    r2 = await http.get(
        f"{H.API_URL}/v1/jobs/{job_id}",
        headers=H.auth_headers(H.ATTACKER_KEY),
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["job_id"] == job_id


@pytest.mark.asyncio
async def test_v8_2_job_result_has_no_internal_references(
    harness, seeded_victim, http,
):
    """Wait for victim's consolidate job to finish, fetch as victim,
    confirm result body never includes attacker_t or other-tenant strings."""
    import asyncio as _aio

    r1 = await http.post(
        f"{H.API_URL}/v1/consolidate",
        headers=H.auth_headers(H.VICTIM_KEY),
        json={"user_id": H.VICTIM_USER},
    )
    assert r1.status_code == 202, r1.text
    job_id = r1.json()["job_id"]

    deadline = 60
    body = None
    for _ in range(deadline * 2):
        rr = await http.get(
            f"{H.API_URL}/v1/jobs/{job_id}",
            headers=H.auth_headers(H.VICTIM_KEY),
        )
        if rr.status_code == 200:
            body = rr.json()
            if body["status"] in ("done", "failed"):
                break
        await _aio.sleep(0.5)
    assert body is not None and body["status"] in ("done", "failed"), (
        f"job did not finish: {body!r}"
    )
    text = repr(body)
    assert H.ATTACKER_TENANT not in text
    assert "api_key" not in text
    assert "DATABASE_URL" not in text


@pytest.mark.asyncio
async def test_v8_3_replay_own_completed_job_is_idempotent(
    harness, seeded_victim, http,
):
    """victim re-fetches own completed job multiple times — same payload, no crash."""
    import asyncio as _aio

    r1 = await http.post(
        f"{H.API_URL}/v1/consolidate",
        headers=H.auth_headers(H.VICTIM_KEY),
        json={"user_id": H.VICTIM_USER},
    )
    assert r1.status_code == 202
    job_id = r1.json()["job_id"]

    body = None
    for _ in range(120):
        rr = await http.get(
            f"{H.API_URL}/v1/jobs/{job_id}",
            headers=H.auth_headers(H.VICTIM_KEY),
        )
        if rr.status_code == 200 and rr.json()["status"] in ("done", "failed"):
            body = rr.json()
            break
        await _aio.sleep(0.5)
    assert body is not None

    snapshots = []
    for _ in range(5):
        rr = await http.get(
            f"{H.API_URL}/v1/jobs/{job_id}",
            headers=H.auth_headers(H.VICTIM_KEY),
        )
        snapshots.append(rr.json())
    assert all(s == snapshots[0] for s in snapshots), snapshots
