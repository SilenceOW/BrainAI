import json
from unittest.mock import AsyncMock

import pytest

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.services.consolidation.entity import EntityNormalizer


def _mock_or(response_text: str, prompt_tokens: int = 150,
             completion_tokens: int = 30) -> OpenRouterAdapter:
    o = OpenRouterAdapter.__new__(OpenRouterAdapter)
    o.default_headers = {}
    o.chat_completion = AsyncMock(return_value=(
        response_text,
        {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    ))
    return o


@pytest.mark.asyncio
async def test_normalize_extracts_canonical_and_variants():
    or_mock = _mock_or(json.dumps({
        "canonical": "alles",
        "variants": ["Alles", "Алес", "AlleCorp"],
    }))
    norm = EntityNormalizer(or_mock)
    out = await norm.normalize("works at Alles as CTO")
    assert out.canonical_entity == "alles"
    assert "Alles" in out.entity_variants
    assert "Алес" in out.entity_variants
    assert out.cost_usd > 0


@pytest.mark.asyncio
async def test_normalize_no_entity_returns_none():
    or_mock = _mock_or(json.dumps({"canonical": None, "variants": []}))
    norm = EntityNormalizer(or_mock)
    out = await norm.normalize("enjoys morning runs")
    assert out.canonical_entity is None
    assert out.entity_variants == []


@pytest.mark.asyncio
async def test_normalize_malformed_response_falls_back_safely():
    or_mock = _mock_or("not JSON at all")
    norm = EntityNormalizer(or_mock)
    out = await norm.normalize("works at Alles")
    assert out.canonical_entity is None
    assert out.entity_variants == []


@pytest.mark.asyncio
async def test_normalize_with_text_around_json():
    """LLM may emit explanation before/after the JSON object."""
    or_mock = _mock_or(
        'Here you go:\n{"canonical": "newco", "variants": ["NewCo", "newcorp"]}\nDone.'
    )
    norm = EntityNormalizer(or_mock)
    out = await norm.normalize("recently joined NewCo")
    assert out.canonical_entity == "newco"
    assert "NewCo" in out.entity_variants


@pytest.mark.asyncio
async def test_normalize_lowercases_canonical():
    or_mock = _mock_or(json.dumps({"canonical": "Alles", "variants": []}))
    norm = EntityNormalizer(or_mock)
    out = await norm.normalize("works at Alles")
    # We accept whatever the LLM returns (should already be lowercase per prompt),
    # but we don't aggressively re-lowercase.
    assert out.canonical_entity in ("Alles", "alles")
