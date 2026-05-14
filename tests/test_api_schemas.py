import pytest
from datetime import datetime, timezone
from uuid import uuid4
from pydantic import ValidationError

from brainai_api.schemas import (
    MessagesIngestRequest, MessagesIngestResponse,
    MemoryItem,
    RecallRequest, RecallResponse,
    ForgetRequest, JobStatusResponse,
    HealthResponse,
)


def test_messages_request_minimal():
    req = MessagesIngestRequest(user_id="u1", user_message="hi")
    assert req.user_id == "u1"
    assert req.recent_messages == []


def test_messages_request_validation_empty_user_message():
    with pytest.raises(ValidationError):
        MessagesIngestRequest(user_id="u1", user_message="")


def test_recall_request_defaults():
    req = RecallRequest(user_id="u1", query="what")
    assert req.k == 5
    assert req.memory_types is None


def test_forget_request_either_id_or_query():
    ForgetRequest(user_id="u1", memory_id="00000000-0000-0000-0000-000000000000")
    ForgetRequest(user_id="u1", query="something")
    with pytest.raises(ValidationError):
        ForgetRequest(user_id="u1")  # neither


from brainai_api.schemas import (
    BulkImportItem, BulkImportRequest,
    BulkImportItemResult, BulkImportResponse,
)


class TestBulkImportItem:
    def test_minimal_valid_item(self):
        it = BulkImportItem(user_id="u1", memory_type="semantic", content="x")
        assert it.confidence == 0.9
        assert it.significance == 0.5
        assert it.source == "direct"
        assert it.metadata == {}
        assert it.entity_variants == []
        assert it.client_id is None

    def test_rejects_unknown_memory_type(self):
        with pytest.raises(ValidationError):
            BulkImportItem(user_id="u1", memory_type="wrong", content="x")

    def test_rejects_empty_content(self):
        with pytest.raises(ValidationError):
            BulkImportItem(user_id="u1", memory_type="semantic", content="")

    def test_rejects_too_many_entity_variants(self):
        with pytest.raises(ValidationError):
            BulkImportItem(
                user_id="u1", memory_type="semantic", content="x",
                entity_variants=[f"v{i}" for i in range(21)],
            )

    def test_confidence_bounds(self):
        with pytest.raises(ValidationError):
            BulkImportItem(user_id="u1", memory_type="semantic",
                           content="x", confidence=1.5)


class TestBulkImportRequest:
    def test_rejects_empty_items(self):
        with pytest.raises(ValidationError):
            BulkImportRequest(items=[])

    def test_rejects_over_100_items(self):
        item = {"user_id": "u1", "memory_type": "semantic", "content": "x"}
        with pytest.raises(ValidationError):
            BulkImportRequest(items=[item] * 101)

    def test_accepts_100_items(self):
        item = {"user_id": "u1", "memory_type": "semantic", "content": "x"}
        req = BulkImportRequest(items=[item] * 100)
        assert len(req.items) == 100


class TestBulkImportResponse:
    def test_serializes_with_counts(self):
        r = BulkImportResponse(
            results=[
                BulkImportItemResult(client_id="a", id="11", status="created"),
                BulkImportItemResult(client_id="b", id="22", status="duplicate"),
                BulkImportItemResult(status="rejected", error="sensitive"),
            ],
            created_count=1, duplicate_count=1, rejected_count=1,
        )
        d = r.model_dump()
        assert d["created_count"] == 1
        assert d["rejected_count"] == 1
        assert d["results"][2]["error"] == "sensitive"


class TestMemoryItemNewFields:
    """Tests for canonical_entity / entity_variants / metadata on MemoryItem."""

    _VALID_AT = datetime(2024, 1, 1, tzinfo=timezone.utc)

    def _make_item(self, **kwargs):
        defaults = dict(
            id=str(uuid4()),
            memory_type="semantic",
            content="works at Alles as CTO",
            status="active",
            valid_at=self._VALID_AT,
            invalid_at=None,
            confidence=0.9,
            significance=0.5,
        )
        defaults.update(kwargs)
        return MemoryItem(**defaults)

    def test_defaults_are_none_and_empty(self):
        item = self._make_item()
        assert item.canonical_entity is None
        assert item.entity_variants == []
        assert item.metadata == {}

    def test_canonical_entity_roundtrip(self):
        item = self._make_item(
            canonical_entity="Маша Волкова",
            entity_variants=["Маша", "Masha"],
            metadata={"graph_x": 100, "graph_y": 200},
        )
        s = item.model_dump_json()
        assert "canonical_entity" in s
        assert "Маша" in s

        item2 = MemoryItem.model_validate_json(s)
        assert item2.canonical_entity == "Маша Волкова"
        assert item2.entity_variants == ["Маша", "Masha"]
        assert item2.metadata == {"graph_x": 100, "graph_y": 200}

    def test_canonical_entity_none_serializes(self):
        item = self._make_item(canonical_entity=None)
        d = item.model_dump()
        assert "canonical_entity" in d
        assert d["canonical_entity"] is None

    def test_entity_variants_populated(self):
        item = self._make_item(entity_variants=["Alles", "Alles Inc"])
        assert item.entity_variants == ["Alles", "Alles Inc"]

    def test_metadata_arbitrary_values(self):
        meta = {"edges_to": ["mem-id-1", "mem-id-2"], "graph_x": 42.5, "graph_y": -7}
        item = self._make_item(metadata=meta)
        assert item.metadata["edges_to"] == ["mem-id-1", "mem-id-2"]
        assert item.metadata["graph_x"] == 42.5

    def test_from_memory_populates_new_fields(self):
        """from_memory() must carry canonical_entity / entity_variants / metadata."""
        from dataclasses import dataclass
        from datetime import datetime
        from uuid import uuid4
        from brainai_core.domain.types import Memory, MemoryType, MemoryStatus

        mem = Memory(
            id=uuid4(),
            tenant_id="t1",
            user_id="u1",
            memory_type=MemoryType.SEMANTIC,
            content="test entity fact",
            embedding=[0.0],
            confidence=0.88,
            significance=0.6,
            source="direct",
            created_at=datetime.utcnow(),
            valid_at=None,
            invalid_at=None,
            expired_at=None,
            updated_at=datetime.utcnow(),
            canonical_entity="Андрей",
            entity_variants=["Андрей Колесников", "Andrey"],
            metadata={"graph_x": 10, "graph_y": 20},
            last_referenced=None,
            reference_count=0,
            is_active=True,
            source_l2_ids=[],
        )
        item = MemoryItem.from_memory(mem)
        assert item.canonical_entity == "Андрей"
        assert item.entity_variants == ["Андрей Колесников", "Andrey"]
        assert item.metadata == {"graph_x": 10, "graph_y": 20}

    def test_from_memory_handles_none_entity(self):
        """from_memory() with no canonical_entity should yield None / empty list."""
        from datetime import datetime
        from uuid import uuid4
        from brainai_core.domain.types import Memory, MemoryType

        mem = Memory(
            id=uuid4(),
            tenant_id="t1",
            user_id="u1",
            memory_type=MemoryType.EPISODIC,
            content="had coffee",
            embedding=[0.0],
            confidence=0.5,
            significance=0.3,
            source="direct",
            created_at=datetime.utcnow(),
            valid_at=None,
            invalid_at=None,
            expired_at=None,
            updated_at=datetime.utcnow(),
            canonical_entity=None,
            entity_variants=[],
            metadata={},
            last_referenced=None,
            reference_count=0,
            is_active=True,
            source_l2_ids=[],
        )
        item = MemoryItem.from_memory(mem)
        assert item.canonical_entity is None
        assert item.entity_variants == []
        assert item.metadata == {}
