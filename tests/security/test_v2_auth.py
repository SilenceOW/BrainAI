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
