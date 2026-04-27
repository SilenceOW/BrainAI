from datetime import datetime
from uuid import uuid4

import pytest

from brainai_core.domain.types import Cluster, L2Item, L2Status, Memory, MemoryType
from brainai_core.services.consolidation.classifier import ActionClassifier


def _l2(content: str, conf: float = 0.9, reinforced: int = 0,
        ew: float = 0.0, correction: bool = False) -> L2Item:
    return L2Item(
        id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
        candidate_type=MemoryType.SEMANTIC, content=content,
        embedding=[0.0] * 1536, metadata={}, emotional_weight=ew,
        initial_confidence=conf, current_confidence=conf,
        reinforcement_count=reinforced, is_correction=correction,
        created_at=datetime.utcnow(), last_reinforced_at=None,
        expires_at=datetime.utcnow(), status=L2Status.PENDING,
    )


def _mem(content: str, mtype: MemoryType = MemoryType.SEMANTIC,
         valid_at: datetime | None = None,
         invalid_at: datetime | None = None) -> Memory:
    return Memory(
        id=uuid4(), tenant_id="t", user_id="u", memory_type=mtype,
        content=content, embedding=[0.0] * 1536,
        confidence=0.9, significance=0.7, source="direct",
        created_at=datetime.utcnow(), valid_at=valid_at,
        invalid_at=invalid_at, expired_at=None, updated_at=datetime.utcnow(),
        canonical_entity=None, entity_variants=[], metadata={},
        last_referenced=None, reference_count=0, is_active=True, source_l2_ids=[],
    )


def test_prompt_contains_candidates_and_existing():
    cluster = Cluster(
        items=[_l2("works at NewCo", 0.9, 1)],
        centroid=[0.0] * 1536,
        memory_type=MemoryType.SEMANTIC, max_reinforcement=1,
    )
    existing = [_mem("works at Alles as CTO")]
    cls = ActionClassifier.__new__(ActionClassifier)
    cls.base_model = "anthropic/claude-haiku-4.5"
    cls.escalation_model = "anthropic/claude-sonnet-4.5"
    p = cls.build_prompt(cluster, existing)
    assert "works at NewCo" in p
    assert "works at Alles as CTO" in p
    assert "REINFORCE" in p
    assert "ADD" in p
    assert "UPDATE" in p
    assert "RETRACT" in p
    # Critical: SKIP and DELETE must NOT appear in the LLM prompt — SKIP
    # comes from Stage 1/2; RETRACT is mapped to DELETE only at storage.
    assert "DELETE" not in p
    # SKIP keyword must not be offered as an LLM option (the prompt
    # already says "verified by a rule-based pre-filter").
    assert "REINFORCE / ADD / UPDATE / RETRACT" in p \
        or "REINFORCE/ADD/UPDATE/RETRACT" in p \
        or 'REINFORCE|ADD|UPDATE|RETRACT' in p
    assert "[1]" in p  # existing facts numbered


def test_prompt_includes_cluster_stats():
    cluster = Cluster(
        items=[_l2("a", 0.9, 0, ew=0.7), _l2("b", 0.8, 2, ew=0.3, correction=True)],
        centroid=[0.0] * 1536,
        memory_type=MemoryType.SEMANTIC, max_reinforcement=2,
    )
    cls = ActionClassifier.__new__(ActionClassifier)
    cls.base_model = "anthropic/claude-haiku-4.5"
    cls.escalation_model = "anthropic/claude-sonnet-4.5"
    p = cls.build_prompt(cluster, [])
    assert "max_reinforcement:   2" in p
    assert "any_correction:      True" in p
    assert "memory_type:         semantic" in p


def test_prompt_handles_empty_existing_facts():
    cluster = Cluster(
        items=[_l2("first fact ever")],
        centroid=[0.0] * 1536,
        memory_type=MemoryType.SEMANTIC, max_reinforcement=0,
    )
    cls = ActionClassifier.__new__(ActionClassifier)
    cls.base_model = "anthropic/claude-haiku-4.5"
    cls.escalation_model = "anthropic/claude-sonnet-4.5"
    p = cls.build_prompt(cluster, [])
    assert "(none)" in p or "no existing memories" in p.lower()


def test_prompt_orders_existing_facts_stably():
    cluster = Cluster(
        items=[_l2("c")],
        centroid=[0.0] * 1536,
        memory_type=MemoryType.SEMANTIC, max_reinforcement=0,
    )
    existing = [_mem("first"), _mem("second"), _mem("third")]
    cls = ActionClassifier.__new__(ActionClassifier)
    cls.base_model = "anthropic/claude-haiku-4.5"
    cls.escalation_model = "anthropic/claude-sonnet-4.5"
    p = cls.build_prompt(cluster, existing)
    # Numbering must reflect input order
    assert p.index("[1]") < p.index("[2]") < p.index("[3]")
    assert "first" in p.split("[2]")[0]
    assert "second" in p.split("[3]")[0]


def test_prompt_includes_pre_filter_preamble():
    """The 4-action RETRACT prompt has an explicit pre-filter pre-amble
    so the LLM doesn't try to choose SKIP."""
    cluster = Cluster(
        items=[_l2("works at NewCo")],
        centroid=[0.0] * 1536,
        memory_type=MemoryType.SEMANTIC, max_reinforcement=0,
    )
    cls = ActionClassifier.__new__(ActionClassifier)
    cls.base_model = "anthropic/claude-haiku-4.5"
    cls.escalation_model = "anthropic/claude-sonnet-4.5"
    p = cls.build_prompt(cluster, [])
    assert "rule-based pre-filter" in p
