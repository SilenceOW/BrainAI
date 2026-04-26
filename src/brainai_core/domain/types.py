"""Immutable value objects shared across brainai_core."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Literal
from uuid import UUID


class MemoryType(str, Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    STRATEGY = "strategy"
    GUARDRAIL = "guardrail"
    PROSPECTIVE = "prospective"


class L2Status(str, Enum):
    PENDING = "pending"
    CONSOLIDATED = "consolidated"
    DISCARDED = "discarded"
    EXPIRED = "expired"


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class ChatTurn:
    user_id: str
    chat_id: str | None
    user_message: str
    assistant_response: str | None
    recent_messages: list[Message]
    references_date: datetime | None


@dataclass(frozen=True)
class L2Candidate:
    candidate_type: MemoryType
    content: str
    metadata: dict
    initial_confidence: float
    emotional_weight: float
    is_correction: bool
    source_message_id: UUID | None


@dataclass(frozen=True)
class L2Item:
    id: UUID
    tenant_id: str
    user_id: str
    chat_id: str
    candidate_type: MemoryType
    content: str
    embedding: list[float]
    metadata: dict
    emotional_weight: float
    initial_confidence: float
    current_confidence: float
    reinforcement_count: int
    is_correction: bool
    created_at: datetime
    last_reinforced_at: datetime | None
    expires_at: datetime
    status: L2Status


@dataclass(frozen=True)
class Memory:
    id: UUID
    tenant_id: str
    user_id: str
    memory_type: MemoryType
    content: str
    embedding: list[float]
    confidence: float
    significance: float
    source: str
    created_at: datetime
    valid_at: datetime | None
    invalid_at: datetime | None
    expired_at: datetime | None
    updated_at: datetime
    canonical_entity: str | None
    entity_variants: list[str]
    metadata: dict
    last_referenced: datetime | None
    reference_count: int
    is_active: bool
    source_l2_ids: list[UUID]


@dataclass(frozen=True)
class Tenant:
    id: str
    name: str
    plan: str
    rate_limit_rpm: int


@dataclass(frozen=True)
class JobStatus:
    job_id: str
    status: Literal["queued", "in_progress", "done", "failed"]
    result: dict | None
    error: str | None
    queued_at: datetime
    completed_at: datetime | None


@dataclass(frozen=True)
class RetrieveRequest:
    tenant_id: str
    user_id: str
    query: str
    k: int = 5
    pool_k: int = 15
    memory_types: list[MemoryType] | None = None
    references_date: datetime | None = None


@dataclass(frozen=True)
class RetrievalResult:
    memories: list[Memory]
    cost_usd: float
    latency_ms: float
    debug: dict = field(default_factory=dict)
