import json
from pathlib import Path
from datetime import datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.domain.types import (
    ActionDecision, Cluster, ConsolidationAction, L2Item, L2Status,
    Memory, MemoryType,
)
from brainai_core.services.consolidation.classifier import ActionClassifier

FIXTURES = json.loads(
    (Path(__file__).parent / "fixtures" / "consolidator_responses.json").read_text()
)


def _mem(content: str = "works at Alles") -> Memory:
    return Memory(
        id=uuid4(), tenant_id="t", user_id="u", memory_type=MemoryType.SEMANTIC,
        content=content, embedding=[0.0] * 1536,
        confidence=0.9, significance=0.7, source="direct",
        created_at=datetime.utcnow(), valid_at=None, invalid_at=None,
        expired_at=None, updated_at=datetime.utcnow(),
        canonical_entity=None, entity_variants=[], metadata={},
        last_referenced=None, reference_count=0, is_active=True, source_l2_ids=[],
    )


def _classifier() -> ActionClassifier:
    """Build a classifier with stub stage services so parse_response /
    classify can be exercised without LLM calls. Stage instances are
    real but the LLM-using methods (verify, etc.) are bypassed by the
    mock chat_completion installed in each test."""
    from brainai_core.services.consolidation.skip_rule import ExpandedSkipRule
    from brainai_core.services.consolidation.skip_verify import SkipVerifyGate
    from brainai_core.services.consolidation.negation_regex import NegationCascadeRouter
    o = OpenRouterAdapter.__new__(OpenRouterAdapter)
    o.default_headers = {}
    return ActionClassifier(
        openrouter=o,
        skip_rule=ExpandedSkipRule(),
        skip_verify=SkipVerifyGate(o),
        negation_router=NegationCascadeRouter(),
    )


def _cluster() -> Cluster:
    item = L2Item(
        id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
        candidate_type=MemoryType.SEMANTIC, content="works at NewCo",
        embedding=[0.0] * 1536, metadata={}, emotional_weight=0.0,
        initial_confidence=0.9, current_confidence=0.9,
        reinforcement_count=0, is_correction=False,
        created_at=datetime.utcnow(), last_reinforced_at=None,
        expires_at=datetime.utcnow(), status=L2Status.PENDING,
    )
    return Cluster(items=[item], centroid=[0.0] * 1536,
                   memory_type=MemoryType.SEMANTIC, max_reinforcement=0)


def test_parse_well_formed_reinforce():
    c = _classifier()
    existing = [_mem("works at Alles")]
    d = c.parse_response(FIXTURES["well_formed_reinforce"], existing)
    assert d is not None
    assert d.action == ConsolidationAction.REINFORCE
    assert d.target_id == existing[0].id


def test_parse_well_formed_add():
    c = _classifier()
    d = c.parse_response(FIXTURES["well_formed_add"], [])
    assert d is not None
    assert d.action == ConsolidationAction.ADD
    assert d.target_id is None
    assert d.new_content == "works at NewCo as CTO"
    assert d.memory_type == MemoryType.SEMANTIC


def test_parse_well_formed_update():
    c = _classifier()
    existing = [_mem("works at Alles"), _mem("lives in Berlin")]
    d = c.parse_response(FIXTURES["well_formed_update"], existing)
    assert d is not None
    assert d.action == ConsolidationAction.UPDATE
    assert d.target_id == existing[1].id
    assert d.new_content == "works at NewCo as CTO"


def test_parse_well_formed_retract():
    """LLM emits RETRACT (not DELETE) — the dispatcher does the mapping."""
    c = _classifier()
    existing = [_mem("works at Alles")]
    d = c.parse_response(FIXTURES["well_formed_retract"], existing)
    assert d is not None
    assert d.action == ConsolidationAction.RETRACT
    assert d.target_id == existing[0].id


def test_parse_delete_label_rejected_as_invalid():
    """DELETE is NOT in the 4-action prompt enum — must be rejected."""
    c = _classifier()
    existing = [_mem()]
    assert c.parse_response(FIXTURES["invalid_action_delete"], existing) is None


def test_parse_skip_label_rejected_at_llm_layer():
    """SKIP is NOT in the 4-action prompt enum — Stage 1/2 produce SKIP,
    not the LLM. If the LLM returns SKIP it's a parse error."""
    c = _classifier()
    assert c.parse_response(FIXTURES["invalid_action_skip"], []) is None


def test_parse_with_preamble():
    c = _classifier()
    d = c.parse_response(FIXTURES["with_preamble"], [])
    assert d is not None
    assert d.action == ConsolidationAction.ADD


def test_parse_in_markdown_fence():
    c = _classifier()
    existing = [_mem()]
    d = c.parse_response(FIXTURES["in_markdown_fence"], existing)
    assert d is not None
    assert d.action == ConsolidationAction.REINFORCE


def test_parse_malformed_no_json_returns_none():
    c = _classifier()
    assert c.parse_response(FIXTURES["malformed_no_json"], []) is None


def test_parse_invalid_json_returns_none():
    c = _classifier()
    assert c.parse_response(FIXTURES["malformed_invalid_json"], []) is None


def test_parse_out_of_range_target_returns_none():
    c = _classifier()
    existing = [_mem()]  # only 1 — index 99 invalid
    assert c.parse_response(FIXTURES["out_of_range_target"], existing) is None


def test_parse_missing_target_for_reinforce_returns_none():
    c = _classifier()
    existing = [_mem()]
    assert c.parse_response(FIXTURES["missing_target_for_reinforce"], existing) is None


def test_parse_missing_new_content_for_add_returns_none():
    c = _classifier()
    assert c.parse_response(FIXTURES["missing_new_content_for_add"], []) is None


def test_parse_invalid_action_returns_none():
    c = _classifier()
    assert c.parse_response(FIXTURES["invalid_action_merge"], []) is None


def test_parse_invalid_memory_type_returns_none():
    c = _classifier()
    assert c.parse_response(FIXTURES["invalid_memory_type"], []) is None


@pytest.mark.asyncio
async def test_classify_one_shot_success_factual_haiku_route():
    """High-conf factual cluster: skip rule → not skip; negation router →
    no match; LLM (Haiku base) returns ADD."""
    c = _classifier()
    c.o.chat_completion = AsyncMock(return_value=(
        FIXTURES["well_formed_add"],
        {"prompt_tokens": 1500, "completion_tokens": 100},
    ))
    decision, cost = await c.classify(_cluster(), [])
    assert decision.action == ConsolidationAction.ADD
    assert decision.cascade_route == "haiku"
    assert cost > 0


@pytest.mark.asyncio
async def test_classify_negation_routes_to_sonnet():
    """Cluster with cessation cue → cascade should escalate to Sonnet."""
    c = _classifier()
    c.o.chat_completion = AsyncMock(return_value=(
        FIXTURES["well_formed_retract"],
        {"prompt_tokens": 1500, "completion_tokens": 100},
    ))
    item = L2Item(
        id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
        candidate_type=MemoryType.SEMANTIC,
        content="больше не работает в Альфе",
        embedding=[0.0] * 1536, metadata={}, emotional_weight=0.0,
        initial_confidence=0.9, current_confidence=0.9,
        reinforcement_count=0, is_correction=False,
        created_at=datetime.utcnow(), last_reinforced_at=None,
        expires_at=datetime.utcnow(), status=L2Status.PENDING,
    )
    cluster = Cluster(items=[item], centroid=[0.0] * 1536,
                      memory_type=MemoryType.SEMANTIC, max_reinforcement=0)
    existing = [_mem("works at Alfa-Bank as analyst")]
    decision, _ = await c.classify(cluster, existing)
    assert decision.action == ConsolidationAction.RETRACT
    assert decision.cascade_route == "sonnet"
    # Verify the Sonnet model was used in the call
    call_kwargs = c.o.chat_completion.await_args.kwargs
    assert "sonnet" in call_kwargs["model"].lower()


@pytest.mark.asyncio
async def test_classify_skip_rule_short_circuits_no_llm_call():
    """Strong-hedge cluster → Stage 1 returns SKIP; no LLM call should fire."""
    c = _classifier()
    c.o.chat_completion = AsyncMock()  # should NOT be called
    item = L2Item(
        id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
        candidate_type=MemoryType.SEMANTIC,
        content="If I were a billionaire I'd buy a yacht",
        embedding=[0.0] * 1536, metadata={}, emotional_weight=0.0,
        initial_confidence=0.95, current_confidence=0.95,
        reinforcement_count=0, is_correction=False,
        created_at=datetime.utcnow(), last_reinforced_at=None,
        expires_at=datetime.utcnow(), status=L2Status.PENDING,
    )
    cluster = Cluster(items=[item], centroid=[0.0] * 1536,
                      memory_type=MemoryType.SEMANTIC, max_reinforcement=0)
    decision, cost = await c.classify(cluster, [])
    assert decision.action == ConsolidationAction.SKIP
    assert decision.cascade_route == "skip_rule"
    assert cost == 0.0
    assert c.o.chat_completion.await_count == 0


@pytest.mark.asyncio
async def test_classify_verify_gate_rescues_factual():
    """Borderline cluster: rule says SKIP, verify says CONTENT (rescue),
    LLM emits ADD."""
    c = _classifier()
    # Two LLM calls expected: 1) verify-gate Haiku, 2) classifier Haiku.
    c.o.chat_completion = AsyncMock(side_effect=[
        ("CONTENT", {"prompt_tokens": 250, "completion_tokens": 1}),
        (FIXTURES["well_formed_add"], {"prompt_tokens": 1500, "completion_tokens": 100}),
    ])
    # Build a cluster that fires soft hedge + low conf (Stage 1 SKIPs)
    # AND has size 2 (verify trigger fires).
    items = [
        L2Item(
            id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
            candidate_type=MemoryType.SEMANTIC,
            content="I think I started at NewCo last Monday",
            embedding=[0.0] * 1536, metadata={}, emotional_weight=0.0,
            initial_confidence=0.50, current_confidence=0.50,
            reinforcement_count=0, is_correction=False,
            created_at=datetime.utcnow(), last_reinforced_at=None,
            expires_at=datetime.utcnow(), status=L2Status.PENDING,
        ),
        L2Item(
            id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
            candidate_type=MemoryType.SEMANTIC,
            content="Maybe started Monday at NewCo",
            embedding=[0.0] * 1536, metadata={}, emotional_weight=0.0,
            initial_confidence=0.45, current_confidence=0.45,
            reinforcement_count=0, is_correction=False,
            created_at=datetime.utcnow(), last_reinforced_at=None,
            expires_at=datetime.utcnow(), status=L2Status.PENDING,
        ),
    ]
    cluster = Cluster(items=items, centroid=[0.0] * 1536,
                      memory_type=MemoryType.SEMANTIC, max_reinforcement=0)
    decision, _ = await c.classify(cluster, [])
    assert decision.action == ConsolidationAction.ADD
    assert decision.cascade_route in ("haiku", "sonnet")
    assert c.o.chat_completion.await_count == 2


@pytest.mark.asyncio
async def test_classify_retries_once_on_parse_failure():
    c = _classifier()
    c.o.chat_completion = AsyncMock(side_effect=[
        (FIXTURES["malformed_no_json"], {"prompt_tokens": 100, "completion_tokens": 30}),
        (FIXTURES["well_formed_add"],   {"prompt_tokens": 100, "completion_tokens": 30}),
    ])
    decision, cost = await c.classify(_cluster(), [])
    assert decision.action == ConsolidationAction.ADD
    assert c.o.chat_completion.await_count == 2


@pytest.mark.asyncio
async def test_classify_skip_after_two_parse_failures():
    c = _classifier()
    c.o.chat_completion = AsyncMock(return_value=(
        FIXTURES["malformed_no_json"],
        {"prompt_tokens": 100, "completion_tokens": 30},
    ))
    decision, cost = await c.classify(_cluster(), [])
    assert decision.action == ConsolidationAction.SKIP
    assert "parse_failed" in decision.reasoning.lower()
    assert c.o.chat_completion.await_count == 2
