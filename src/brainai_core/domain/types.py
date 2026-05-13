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


class MemoryStatus(str, Enum):
    ACTIVE = "active"
    INVALIDATED = "invalidated"
    EXPIRED = "expired"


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

    @property
    def status(self) -> "MemoryStatus":
        """Computed from bitemporal columns. expired > invalidated > active."""
        if self.expired_at is not None:
            return MemoryStatus.EXPIRED
        if self.invalid_at is not None:
            return MemoryStatus.INVALIDATED
        return MemoryStatus.ACTIVE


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
    as_of: datetime | None = None
    include_invalidated: bool = False


@dataclass(frozen=True)
class RetrievalResult:
    memories: list[Memory]
    cost_usd: float
    latency_ms: float
    debug: dict = field(default_factory=dict)


class ConsolidationAction(str, Enum):
    """All possible action values across the pipeline.

    LLM-emittable (4 values, validated by B2 R2.H1):
      REINFORCE | ADD | UPDATE | RETRACT.
    Pipeline-only (set by stages, never emitted by LLM):
      SKIP      — Stage 1/2 rule/verify or parse-fail fallback.
      DELETE    — storage-side mapping of RETRACT, returned by
                  `ActionDispatcher.apply` for backwards-compat with
                  external API consumers (counts.delete telemetry).

    The classifier's parse_response treats SKIP / DELETE in LLM output
    as parse errors — see ActionClassifier._LLM_ACTIONS.
    """
    REINFORCE = "REINFORCE"
    ADD = "ADD"
    UPDATE = "UPDATE"
    RETRACT = "RETRACT"
    SKIP = "SKIP"
    DELETE = "DELETE"


@dataclass(frozen=True)
class SkipDecision:
    """Output of the SKIP sub-pipeline (ExpandedSkipRule + SkipVerifyGate).

    action='skip'    → cluster will become SKIP at orchestrator level.
    action='content' → cluster proceeds to negation cascade + 4-action LLM.

    source='rule'         → ExpandedSkipRule decided.
    source='verify_gate'  → SkipVerifyGate (Haiku binary) decided.
    source='default'      → rule said NOT_SKIP, no verify needed.
    """
    action: Literal["skip", "content"]
    source: Literal["rule", "verify_gate", "default"]
    reason: str = ""


@dataclass(frozen=True)
class Cluster:
    """Group of L2 items semantically similar (cosine ≥ threshold)
    AND sharing memory_type. Constructed by ClusteringService."""
    items: list[L2Item]
    centroid: list[float]
    memory_type: MemoryType
    max_reinforcement: int

    @property
    def avg_confidence(self) -> float:
        if not self.items:
            return 0.0
        return sum(i.current_confidence for i in self.items) / len(self.items)

    @property
    def total_emotional_weight(self) -> float:
        return sum(i.emotional_weight for i in self.items)

    @property
    def any_correction(self) -> bool:
        return any(i.is_correction for i in self.items)

    @property
    def representative_content(self) -> str:
        if not self.items:
            return ""
        return max(self.items, key=lambda i: i.current_confidence).content


@dataclass(frozen=True)
class ActionDecision:
    """4-stage classifier sub-pipeline output for one cluster.

    `action` is one of REINFORCE | ADD | UPDATE | RETRACT | SKIP.
    `cascade_route` records which stage produced the decision so Phase 4
    can recalibrate trigger thresholds against real-data distribution.
    """
    action: ConsolidationAction
    target_id: UUID | None
    new_content: str | None
    memory_type: MemoryType | None
    reasoning: str
    raw_response: str
    cascade_route: Literal["skip_rule", "verify_gate", "haiku", "sonnet"] = "haiku"


@dataclass(frozen=True)
class EntityNormalization:
    """EntityNormalizer.normalize() output."""
    canonical_entity: str | None
    entity_variants: list[str]
    cost_usd: float


@dataclass(frozen=True)
class ConsolidationActionCounts:
    """delete is populated from RETRACT-action clusters after the API
    boundary mapping in ActionDispatcher.apply()."""
    reinforce: int = 0
    add: int = 0
    update: int = 0
    delete: int = 0
    skip: int = 0
    failed: int = 0


@dataclass(frozen=True)
class ConsolidationRunResult:
    run_id: UUID
    tenant_id: str
    user_id: str
    started_at: datetime
    ended_at: datetime
    items_classified: int
    counts: ConsolidationActionCounts
    skills_proposed: int
    cost_usd: float
    status: Literal["success", "partial", "failed", "skipped"]
    error_message: str | None
