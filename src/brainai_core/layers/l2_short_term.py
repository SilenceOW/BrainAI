"""L2 short-term buffer — per-user 24h candidate accumulator.
Owns reinforcement detection (B1 hybrid: embedding gate + Haiku judge),
decay (Ebbinghaus), expiry, and CRUD."""

import json
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import L2Candidate, L2Item, L2Status, MemoryType

DEFAULT_TTL_HOURS = 24
DEFAULT_DECAY_HOURLY = 0.95
CAPACITY_PER_USER = 500
REINFORCE_DELTA = 0.05
REINFORCE_HIGH = 0.95   # cosine ≥ → auto-reinforce
REINFORCE_LOW = 0.75    # cosine < → auto-new
RESCUE_CONFIDENCE = 0.6


class L2BufferCapacityError(Exception):
    pass


class L2ShortTermBuffer:
    def __init__(self, db: PostgresAdapter, openrouter: OpenRouterAdapter,
                 ttl_hours: int = DEFAULT_TTL_HOURS,
                 decay_hourly: float = DEFAULT_DECAY_HOURLY,
                 capacity: int = CAPACITY_PER_USER):
        self.db = db
        self.openrouter = openrouter
        self.ttl_hours = ttl_hours
        self.decay_hourly = decay_hourly
        self.capacity = capacity

    async def insert(self, candidate: L2Candidate, tenant_id: str,
                     user_id: str, chat_id: str) -> UUID:
        # Capacity check
        count = await self.db.fetchrow(
            "SELECT COUNT(*) AS c FROM l2_buffer "
            "WHERE tenant_id = $1 AND user_id = $2 AND status = 'pending'",
            tenant_id, user_id,
        )
        if count["c"] >= self.capacity:
            raise L2BufferCapacityError(
                f"User {user_id} has reached L2 capacity ({self.capacity})"
            )

        emb = await self.openrouter.embed(candidate.content)
        expires_at = datetime.utcnow() + timedelta(hours=self.ttl_hours)
        emb_str = "[" + ",".join(str(x) for x in emb) + "]"

        row = await self.db.fetchrow(
            """
            INSERT INTO l2_buffer
                (tenant_id, user_id, chat_id, candidate_type, content,
                 embedding, metadata, emotional_weight, initial_confidence,
                 current_confidence, reinforcement_count, is_correction,
                 expires_at, status)
            VALUES ($1, $2, $3, $4, $5, $6::vector, $7::jsonb, $8, $9, $10, 0, $11, $12, 'pending')
            RETURNING id
            """,
            tenant_id, user_id, chat_id, candidate.candidate_type.value,
            candidate.content, emb_str, json.dumps(candidate.metadata),
            candidate.emotional_weight, candidate.initial_confidence,
            candidate.initial_confidence, candidate.is_correction, expires_at,
        )
        return row["id"]

    async def get_pending(self, tenant_id: str, user_id: str,
                          limit: int = 1000) -> list[L2Item]:
        rows = await self.db.fetch(
            """
            SELECT id, tenant_id, user_id, chat_id, candidate_type, content,
                   embedding, metadata, emotional_weight, initial_confidence,
                   current_confidence, reinforcement_count, is_correction,
                   created_at, last_reinforced_at, expires_at, status
            FROM l2_buffer
            WHERE tenant_id = $1 AND user_id = $2 AND status = 'pending'
            ORDER BY created_at
            LIMIT $3
            """,
            tenant_id, user_id, limit,
        )
        return [self._row_to_item(r) for r in rows]

    def _row_to_item(self, r) -> L2Item:
        emb = r["embedding"]
        # asyncpg returns vector as string "[1.0, 2.0, ...]" by default — parse it
        if isinstance(emb, str):
            emb = [float(x) for x in emb.strip("[]").split(",")]
        md = r["metadata"]
        if isinstance(md, str):
            md = json.loads(md)
        return L2Item(
            id=r["id"],
            tenant_id=r["tenant_id"],
            user_id=r["user_id"],
            chat_id=r["chat_id"],
            candidate_type=MemoryType(r["candidate_type"]),
            content=r["content"],
            embedding=list(emb),
            metadata=dict(md or {}),
            emotional_weight=r["emotional_weight"],
            initial_confidence=r["initial_confidence"],
            current_confidence=r["current_confidence"],
            reinforcement_count=r["reinforcement_count"],
            is_correction=r["is_correction"],
            created_at=r["created_at"],
            last_reinforced_at=r["last_reinforced_at"],
            expires_at=r["expires_at"],
            status=L2Status(r["status"]),
        )
