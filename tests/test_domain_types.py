from datetime import datetime
from uuid import uuid4

from brainai_core.domain.types import (
    ChatTurn, L2Candidate, L2Item, Memory, MemoryType,
    L2Status, Tenant, JobStatus, RetrieveRequest, RetrievalResult, Message,
)


def test_chat_turn_immutable():
    turn = ChatTurn(
        user_id="u1", chat_id=None,
        user_message="hi",
        assistant_response=None,
        recent_messages=[],
        references_date=None,
    )
    try:
        turn.user_id = "u2"  # type: ignore[misc]
    except Exception:
        return
    raise AssertionError("ChatTurn must be frozen")


def test_memory_type_enum_values():
    assert MemoryType.EPISODIC.value == "episodic"
    assert MemoryType.SEMANTIC.value == "semantic"
    assert MemoryType.PROCEDURAL.value == "procedural"
    assert MemoryType.STRATEGY.value == "strategy"
    assert MemoryType.GUARDRAIL.value == "guardrail"
    assert MemoryType.PROSPECTIVE.value == "prospective"


def test_l2_candidate_constructable():
    c = L2Candidate(
        candidate_type=MemoryType.SEMANTIC,
        content="works at Alles",
        metadata={},
        initial_confidence=0.9,
        emotional_weight=0.3,
        is_correction=False,
        source_message_id=None,
    )
    assert c.content == "works at Alles"


def test_retrieve_request_defaults():
    r = RetrieveRequest(tenant_id="t1", user_id="u1", query="where work")
    assert r.k == 5
    assert r.pool_k == 15
    assert r.memory_types is None
    assert r.as_of is None
    assert r.include_invalidated is False


def test_tenant_value_object():
    t = Tenant(id="t1", name="Acme", plan="pro", rate_limit_rpm=120)
    assert t.id == "t1"
