import pytest
from datetime import datetime
from pydantic import ValidationError

from brainai_api.schemas import (
    MessagesIngestRequest, MessagesIngestResponse,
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
