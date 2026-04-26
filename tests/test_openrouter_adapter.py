import os
import pytest

from brainai_core.adapters.openrouter import OpenRouterAdapter

API_KEY = os.environ["OPENROUTER_API_KEY"]


@pytest.mark.asyncio
async def test_embed_returns_1536_dim():
    o = OpenRouterAdapter(api_key=API_KEY)
    try:
        emb = await o.embed("hello world")
        assert isinstance(emb, list)
        assert len(emb) == 1536
        assert all(isinstance(x, float) for x in emb[:5])
    finally:
        await o.close()


@pytest.mark.asyncio
async def test_chat_completion_returns_text():
    o = OpenRouterAdapter(api_key=API_KEY)
    try:
        text, usage = await o.chat_completion(
            model="anthropic/claude-haiku-4.5",
            messages=[{"role": "user", "content": "Reply with exactly the word OK"}],
            max_tokens=10,
            temperature=0.0,
        )
        assert "OK" in text
        assert usage["prompt_tokens"] > 0
        assert usage["completion_tokens"] > 0
    finally:
        await o.close()


@pytest.mark.asyncio
async def test_zdr_header_set():
    o = OpenRouterAdapter(api_key=API_KEY)
    assert o.default_headers.get("X-Data-Collection") == "deny"
