"""Pydantic v2 request/response models for the BrainAI API."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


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
    references_date: datetime | None = None


class MemoryItem(BaseModel):
    id: str
    memory_type: str
    content: str
    confidence: float
    significance: float
    valid_at: datetime | None
    invalid_at: datetime | None
    metadata: dict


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
