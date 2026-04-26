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
