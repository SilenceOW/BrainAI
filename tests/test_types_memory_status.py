"""Tests for Memory.status computed property and MemoryStatus enum."""

from datetime import datetime
from uuid import uuid4

from brainai_core.domain.types import Memory, MemoryStatus, MemoryType


def _make_memory(invalid_at=None, expired_at=None) -> Memory:
    return Memory(
        id=uuid4(), tenant_id="t", user_id="u",
        memory_type=MemoryType.SEMANTIC,
        content="x", embedding=[0.0] * 1536,
        confidence=0.9, significance=0.5, source="direct",
        created_at=datetime.utcnow(),
        valid_at=None, invalid_at=invalid_at, expired_at=expired_at,
        updated_at=datetime.utcnow(),
        canonical_entity=None, entity_variants=[], metadata={},
        last_referenced=None, reference_count=0, is_active=True,
        source_l2_ids=[],
    )


def test_status_active_when_both_null():
    m = _make_memory()
    assert m.status == MemoryStatus.ACTIVE
    assert m.status.value == "active"


def test_status_invalidated_when_invalid_at_set():
    m = _make_memory(invalid_at=datetime(2026, 4, 1))
    assert m.status == MemoryStatus.INVALIDATED
    assert m.status.value == "invalidated"


def test_status_expired_when_expired_at_set():
    m = _make_memory(expired_at=datetime(2026, 4, 1))
    assert m.status == MemoryStatus.EXPIRED
    assert m.status.value == "expired"


def test_status_expired_takes_precedence_over_invalidated():
    """expired_at + invalid_at both set → expired wins (lifecycle terminal)."""
    m = _make_memory(
        invalid_at=datetime(2026, 4, 1),
        expired_at=datetime(2026, 4, 2),
    )
    assert m.status == MemoryStatus.EXPIRED
