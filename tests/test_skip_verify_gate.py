import json
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.domain.types import Cluster, L2Item, L2Status, MemoryType
from brainai_core.services.consolidation.skip_verify import SkipVerifyGate, VERIFY_PROMPT_TEMPLATE


def _mock_or(response_text: str, prompt_tokens: int = 250,
             completion_tokens: int = 1) -> OpenRouterAdapter:
    o = OpenRouterAdapter.__new__(OpenRouterAdapter)
    o.default_headers = {}
    o.chat_completion = AsyncMock(return_value=(
        response_text,
        {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    ))
    return o


def _cluster_with(contents_and_confs: list[tuple[str, float]]) -> Cluster:
    items = []
    for content, conf in contents_and_confs:
        items.append(L2Item(
            id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
            candidate_type=MemoryType.SEMANTIC, content=content,
            embedding=[0.0] * 1536, metadata={},
            emotional_weight=0.0,
            initial_confidence=conf, current_confidence=conf,
            reinforcement_count=0, is_correction=False,
            created_at=datetime.utcnow(), last_reinforced_at=None,
            expires_at=datetime.utcnow(), status=L2Status.PENDING,
        ))
    return Cluster(items=items, centroid=[0.0] * 1536,
                   memory_type=MemoryType.SEMANTIC, max_reinforcement=0)


def test_needs_verify_triggers_on_high_conf_or_size_2():
    gate = SkipVerifyGate(_mock_or("SKIP"))
    # Single item, low conf → no trigger
    assert gate.needs_verify(_cluster_with([("a", 0.40)])) is False
    # Single item, conf >= 0.55 → trigger
    assert gate.needs_verify(_cluster_with([("a", 0.55)])) is True
    # 2 items, low conf → trigger
    assert gate.needs_verify(_cluster_with([("a", 0.40), ("b", 0.40)])) is True


@pytest.mark.asyncio
async def test_verify_returns_skip_on_haiku_skip():
    or_mock = _mock_or("SKIP")
    gate = SkipVerifyGate(or_mock)
    cluster = _cluster_with([("I think I might learn Spanish someday", 0.55)])
    decision, cost, latency = await gate.verify(cluster)
    assert decision == "SKIP"
    assert cost > 0


@pytest.mark.asyncio
async def test_verify_returns_content_on_haiku_content():
    or_mock = _mock_or("CONTENT")
    gate = SkipVerifyGate(or_mock)
    cluster = _cluster_with([("I think I started at NewCo Monday", 0.50)])
    decision, _, _ = await gate.verify(cluster)
    assert decision == "CONTENT"


@pytest.mark.asyncio
async def test_verify_defaults_to_content_on_error():
    """Defensive bias: any error / malformed response → CONTENT (rescue)."""
    or_mock = OpenRouterAdapter.__new__(OpenRouterAdapter)
    or_mock.default_headers = {}
    or_mock.chat_completion = AsyncMock(side_effect=RuntimeError("boom"))
    gate = SkipVerifyGate(or_mock)
    cluster = _cluster_with([("ambiguous text", 0.55)])
    decision, _, _ = await gate.verify(cluster)
    assert decision == "CONTENT"


@pytest.mark.asyncio
async def test_verify_handles_extra_punctuation():
    or_mock = _mock_or("Reply: SKIP.")
    gate = SkipVerifyGate(or_mock)
    cluster = _cluster_with([("hedged statement", 0.55)])
    decision, _, _ = await gate.verify(cluster)
    assert decision == "SKIP"


def test_frozen_prompt_template_signature():
    """If this test fails the prompt was modified — bump prompt_version!"""
    # Hashable invariant — recompute on any deliberate change.
    assert "Tentative phrasing alone does NOT make a real event SKIP" in VERIFY_PROMPT_TEMPLATE
    assert "Reply with ONE word: SKIP or CONTENT." in VERIFY_PROMPT_TEMPLATE
    # Categories must be present
    for cat in ["new job", "cessation:", "diagnosis", "move", "engagement", "new degree"]:
        assert cat in VERIFY_PROMPT_TEMPLATE
