"""Pydantic v2 request/response models for the BrainAI API."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class MessageItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class MessagesIngestRequest(BaseModel):
    user_id: str = Field(min_length=1)
    chat_id: str | None = None
    user_message: str = Field(min_length=1)
    assistant_response: str | None = None
    recent_messages: list[MessageItem] = Field(default_factory=list)
    references_date: datetime | None = None


class MessagesIngestResponse(BaseModel):
    job_id: str
    queued_at: datetime


class RecallRequest(BaseModel):
    user_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    memory_types: list[Literal["episodic", "semantic", "procedural",
                                "strategy", "guardrail", "prospective"]] | None = None
    as_of: datetime | None = Field(None, alias="references_date")
    include_invalidated: bool = False

    model_config = ConfigDict(populate_by_name=True)


class MemoryItem(BaseModel):
    id: str
    memory_type: str
    content: str
    confidence: float
    significance: float
    valid_at: datetime | None
    invalid_at: datetime | None
    expired_at: datetime | None = None
    status: Literal["active", "invalidated", "expired"]
    canonical_entity: str | None = None
    entity_variants: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_memory(cls, m) -> "MemoryItem":
        """Build MemoryItem from domain Memory, computing status field."""
        return cls(
            id=str(m.id),
            memory_type=m.memory_type.value,
            content=m.content,
            confidence=m.confidence,
            significance=m.significance,
            valid_at=m.valid_at,
            invalid_at=m.invalid_at,
            expired_at=m.expired_at,
            status=m.status.value,
            canonical_entity=m.canonical_entity,
            entity_variants=list(m.entity_variants) if m.entity_variants else [],
            metadata=m.metadata or {},
        )


class RecallResponse(BaseModel):
    memories: list[MemoryItem]
    cost_usd: float
    latency_ms: float


class ForgetRequest(BaseModel):
    user_id: str = Field(min_length=1)
    memory_id: str | None = None
    query: str | None = None

    @model_validator(mode="after")
    def _at_least_one(self):
        if not self.memory_id and not self.query:
            raise ValueError("Either memory_id or query must be provided")
        return self


class ForgetResponse(BaseModel):
    forgotten: list[str]


class JobStatusResponse(BaseModel):
    job_id: str
    status: Literal["queued", "in_progress", "done", "failed"]
    result: dict | None = None
    error: str | None = None
    queued_at: datetime
    completed_at: datetime | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    components: dict[str, str]


# ── Phase 2.5: bulk import ─────────────────────────────────────────

class BulkImportItem(BaseModel):
    """One memory to bulk-insert. Each item processed independently —
    a per-item failure does NOT fail the whole batch."""
    user_id: str = Field(min_length=1, max_length=128)
    memory_type: Literal[
        "episodic", "semantic", "procedural", "strategy",
        "guardrail", "prospective"
    ]
    content: str = Field(min_length=1, max_length=4000)

    valid_at: datetime | None = None
    invalid_at: datetime | None = None

    canonical_entity: str | None = Field(default=None, max_length=256)
    entity_variants: list[str] = Field(default_factory=list, max_length=20)

    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    significance: float = Field(default=0.5, ge=0.0, le=1.0)
    source: Literal["direct", "inferred", "confirmed"] = "direct"

    metadata: dict = Field(default_factory=dict)

    client_id: str | None = Field(default=None, min_length=1, max_length=128)


class BulkImportRequest(BaseModel):
    items: list[BulkImportItem] = Field(min_length=1, max_length=100)


class BulkImportItemResult(BaseModel):
    client_id: str | None = None
    id: str | None = None
    status: Literal["created", "duplicate", "rejected"]
    error: str | None = None


class BulkImportResponse(BaseModel):
    results: list[BulkImportItemResult]
    created_count: int
    duplicate_count: int
    rejected_count: int


class ConsolidateRequest(BaseModel):
    user_id: str = Field(min_length=1)


class ConsolidateResponse(BaseModel):
    job_id: str
    queued_at: datetime


class TimelineResponse(BaseModel):
    memories: list[MemoryItem]
    next_cursor: str | None = None
    has_more: bool


# ── Phase 1.5 Task 7b: bitemporal event stream ────────────────────────────

class TimelineEvent(BaseModel):
    """One discrete memory lifecycle event (created or retracted).

    ``timestamp`` is the valid-time anchor of the event:
      - 'created'   → memory.valid_at if set, else memory.created_at
      - 'retracted' → memory.invalid_at

    ``transaction_time`` is the system-time when the fact was recorded
    (always memory.created_at for 'created'; memory.invalid_at for 'retracted').
    """
    timestamp: datetime
    event_type: Literal["created", "retracted"]
    memory_id: str
    memory: MemoryItem
    transaction_time: datetime


class TimelineEventsResponse(BaseModel):
    user_id: str
    events: list[TimelineEvent]
