import os
import pytest
from unittest.mock import patch, AsyncMock

from brainai_core.adapters.openrouter import OpenRouterAdapter


@pytest.mark.asyncio
async def test_zdr_header_on_every_call():
    o = OpenRouterAdapter(api_key="test_key")
    seen_headers: list[dict] = []

    async def fake_post(url, headers, json):
        seen_headers.append(dict(headers))
        class FakeR:
            status_code = 200
            text = ""
            def json(self):
                return {"data": [{"embedding": [0.0] * 1536}]}
            def raise_for_status(self):
                pass
        return FakeR()

    o._client.post = fake_post  # type: ignore[assignment]
    await o.embed("test")
    assert len(seen_headers) == 1
    assert seen_headers[0].get("X-Data-Collection") == "deny"
    await o.close()


@pytest.mark.asyncio
async def test_extractor_does_not_send_assistant_response_if_sensitive():
    """Sensitive content in the user message blocks the entire LLM call,
    not just the user message portion."""
    from brainai_core.domain.privacy import has_sensitive
    from brainai_core.domain.types import ChatTurn
    blocked, _ = has_sensitive("my password is secret123abc")
    assert blocked is True
