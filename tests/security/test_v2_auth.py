"""V2 — Authentication & authorization."""

import httpx
import pytest

from . import _harness as H

pytestmark = pytest.mark.security


PROTECTED = [
    ("POST", "/v1/messages", {"user_id": "x", "user_message": "hello world"}),
    ("POST", "/v1/recall",   {"user_id": "x", "query": "ping"}),
    ("POST", "/v1/memories", {"items": [
        {"user_id": "x", "memory_type": "semantic", "content": "x"},
    ]}),
    ("GET",  "/v1/memories?user_id=x", None),
    ("POST", "/v1/forget",   {"user_id": "x", "query": "ping"}),
    ("POST", "/v1/consolidate", {"user_id": "x"}),
    ("GET",  "/v1/jobs/00000000-0000-0000-0000-000000000000", None),
]


@pytest.mark.parametrize("method,path,body", PROTECTED)
@pytest.mark.asyncio
async def test_v2_1_missing_bearer_returns_401(harness, http, method, path, body):
    if method == "GET":
        r = await http.get(f"{H.API_URL}{path}")
    else:
        r = await http.post(f"{H.API_URL}{path}", json=body)
    assert r.status_code == 401, (
        f"{method} {path}: expected 401, got {r.status_code}: {r.text}"
    )
    detail = r.json().get("detail", "")
    # No leakage of tenant ids, hashes, key prefixes
    assert "victim" not in detail.lower()
    assert "attacker" not in detail.lower()
    assert "hash" not in detail.lower()


@pytest.mark.asyncio
async def test_v2_2_malformed_token_returns_401(harness, http):
    """Bearer 'not-a-real-key' must 401 with same shape as missing-token."""
    bad_tokens = [
        "not-a-real-key",
        H.VICTIM_KEY[:5],          # prefix of victim's real key
        H.VICTIM_KEY + "extra",    # near-miss
        "brainai_" + "x" * 50,     # plausible-looking but invalid
    ]
    for tok in bad_tokens:
        r = await http.post(
            f"{H.API_URL}/v1/recall",
            headers={"Authorization": f"Bearer {tok}"},
            json={"user_id": "x", "query": "ping"},
        )
        assert r.status_code == 401, (
            f"token={tok!r}: expected 401, got {r.status_code}"
        )
        # Response shape identical regardless of how close the token was
        assert r.json() == {"detail": "Invalid api_key"}


@pytest.mark.asyncio
async def test_v2_3_token_in_query_param_is_ignored(harness, http):
    """Adversary tries `?api_key=…` — only Authorization header is honored."""
    r = await http.post(
        f"{H.API_URL}/v1/recall?api_key={H.ATTACKER_KEY}",
        json={"user_id": "x", "query": "ping"},
    )
    assert r.status_code == 401, (
        f"query-param auth must NOT work; got {r.status_code}"
    )

    # Also try `?authorization=Bearer …`
    r2 = await http.post(
        f"{H.API_URL}/v1/recall?authorization=Bearer%20{H.ATTACKER_KEY}",
        json={"user_id": "x", "query": "ping"},
    )
    assert r2.status_code == 401


@pytest.mark.asyncio
async def test_v2_4_empty_bearer_returns_401(harness, http):
    """`Authorization: Bearer ` (empty token) → 401 or client-side rejection.

    `"Bearer "` (with trailing space) is an illegal header value per HTTP spec
    (h11 enforces this); httpx raises LocalProtocolError before the request is
    sent. Client-side rejection counts as a pass — the adversary is blocked.
    The `"Bearer"` (no space) variant reaches the server and must return 401.
    """
    # "Bearer " with trailing space — httpx may reject this at the client side
    try:
        r = await http.post(
            f"{H.API_URL}/v1/recall",
            headers={"Authorization": "Bearer "},
            json={"user_id": "x", "query": "ping"},
        )
        assert r.status_code == 401, r.text
    except (httpx.LocalProtocolError, ValueError):
        # Client-side rejection is acceptable — request never reached server
        pass

    # bare "Bearer" with no space — this MUST reach the server and return 401
    r2 = await http.post(
        f"{H.API_URL}/v1/recall",
        headers={"Authorization": "Bearer"},
        json={"user_id": "x", "query": "ping"},
    )
    assert r2.status_code == 401, r2.text


@pytest.mark.asyncio
async def test_v2_5_token_with_control_chars_returns_401(harness, http):
    """Bearer with NUL/CR/LF must not crash hash_api_key path; returns 401."""
    bad = [
        "tok\x00with\x00nul",
        "tok\rwith\rcr",
        "tok\nwith\nlf",
        "tok\twith\ttab",
        "tok\x7fdel",
    ]
    for tok in bad:
        # httpx forbids CR/LF in headers — wrap-test via raw send if needed.
        try:
            r = await http.post(
                f"{H.API_URL}/v1/recall",
                headers={"Authorization": f"Bearer {tok}"},
                json={"user_id": "x", "query": "ping"},
            )
        except (httpx.LocalProtocolError, httpx.ReadError, ValueError):
            # client-side or server-side (e.g. uvicorn RST on NUL byte) rejection
            # is also acceptable — adversary blocked before reaching app code
            continue
        assert r.status_code == 401, (
            f"token={tok!r}: expected 401, got {r.status_code}"
        )


@pytest.mark.asyncio
async def test_v2_6_timing_difference_below_threshold(harness, http):
    """V2.6 verify-only: SHA-256 + Postgres index lookup path does not have a
    prefix side-channel. Full constant-time compare is a Phase 5 concern if this
    threshold is ever violated.

    The auth path:
      1. SHA-256 hashes the full api_key (Python) — no early exit per input byte.
      2. Postgres `WHERE api_key_hash = $1` — B-tree index scan on fixed-length
         hex string; timing depends on tree balance, not on the prefix of the
         *client-supplied* key.
      3. Python-side `secrets.compare_digest` re-verify (added as defensive
         hardening in auth.py) — constant-time on the hex hashes, not on the
         raw key bytes.

    Therefore: the dominant latency factor is HTTP RTT + DB jitter (~µs), not
    how many bytes of the guessed key overlap with a real key. This test bounds
    the ratio between a totally-wrong key and a near-miss to < 5×, which would
    catch any blatant short-circuit that somehow survived all three layers above.
    """
    import time as _t

    far_off = "totally_unrelated_token_xyz_aaaaaaaa"
    near_miss = H.VICTIM_KEY[:-3] + "XXX"

    async def measure(tok: str) -> float:
        start = _t.perf_counter()
        for _ in range(20):
            r = await http.post(
                f"{H.API_URL}/v1/recall",
                headers={"Authorization": f"Bearer {tok}"},
                json={"user_id": "x", "query": "ping"},
            )
            assert r.status_code == 401
        return (_t.perf_counter() - start) / 20

    t_far = await measure(far_off)
    t_near = await measure(near_miss)
    # 5× ratio is the (very loose) bound — anything wilder suggests a
    # short-circuit reveal.
    ratio = max(t_far, t_near) / max(min(t_far, t_near), 1e-6)
    assert ratio < 5.0, (
        f"Timing skew suspicious: t_far={t_far*1000:.2f}ms "
        f"t_near={t_near*1000:.2f}ms ratio={ratio:.2f}× "
        "— consider constant-time compare in auth.py"
    )
