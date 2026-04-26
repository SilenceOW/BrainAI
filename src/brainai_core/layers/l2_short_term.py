"""L2 short-term buffer — per-user 24h candidate accumulator.
Owns reinforcement detection (B1 hybrid: embedding gate + Haiku judge),
decay (Ebbinghaus), expiry, and CRUD."""

import json
import re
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

        # B1 hybrid reinforcement detection
        match = await self._find_similar(emb, tenant_id, user_id, k=3)
        if match:
            top_id, top_content, top_sim = match[0]
            if top_sim >= REINFORCE_HIGH:
                await self.reinforce(top_id)
                return top_id
            if REINFORCE_LOW <= top_sim < REINFORCE_HIGH:
                # Ambiguous zone — Haiku judge
                action = await self._judge_ambiguous(candidate.content, top_content)
                if action == "reinforce":
                    await self.reinforce(top_id)
                    return top_id
                # else fall through to INSERT (new or contradict treated as new for now)

        return await self._insert_new(candidate, tenant_id, user_id, chat_id, emb)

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

    async def reinforce(self, l2_id: UUID, delta: float = REINFORCE_DELTA) -> None:
        await self.db.execute(
            """
            UPDATE l2_buffer
            SET reinforcement_count = reinforcement_count + 1,
                current_confidence = LEAST(1.0, current_confidence + $2),
                last_reinforced_at = NOW(),
                expires_at = NOW() + ($3 * INTERVAL '1 hour')
            WHERE id = $1
            """,
            l2_id, delta, self.ttl_hours,
        )

    async def get_recent_for_retrieval(self, tenant_id: str, user_id: str,
                                       hours: int = 6) -> list[L2Item]:
        rows = await self.db.fetch(
            """
            SELECT id, tenant_id, user_id, chat_id, candidate_type, content,
                   embedding, metadata, emotional_weight, initial_confidence,
                   current_confidence, reinforcement_count, is_correction,
                   created_at, last_reinforced_at, expires_at, status
            FROM l2_buffer
            WHERE tenant_id = $1 AND user_id = $2 AND status = 'pending'
              AND last_reinforced_at IS NOT NULL
              AND last_reinforced_at > NOW() - ($3 * INTERVAL '1 hour')
              AND current_confidence > 0.6
            ORDER BY last_reinforced_at DESC
            """,
            tenant_id, user_id, hours,
        )
        return [self._row_to_item(r) for r in rows]

    async def mark_consolidated(self, ids: list[UUID]) -> None:
        if not ids:
            return
        await self.db.execute(
            "UPDATE l2_buffer SET status = 'consolidated' WHERE id = ANY($1::uuid[])",
            ids,
        )

    async def mark_expired(self, ids: list[UUID]) -> None:
        if not ids:
            return
        await self.db.execute(
            "UPDATE l2_buffer SET status = 'expired' WHERE id = ANY($1::uuid[])",
            ids,
        )

    async def mark_discarded(self, ids: list[UUID]) -> None:
        if not ids:
            return
        await self.db.execute(
            "UPDATE l2_buffer SET status = 'discarded' WHERE id = ANY($1::uuid[])",
            ids,
        )

    async def apply_hourly_decay(self) -> int:
        """Apply Ebbinghaus-style decay to all pending rows. Mark as discarded
        if confidence falls below 0.2. Returns count of rows decayed."""
        # First decay all pending rows
        decay_result = await self.db.execute(
            """
            UPDATE l2_buffer
            SET current_confidence =
                current_confidence * POWER(
                    $1::REAL,
                    EXTRACT(EPOCH FROM (NOW() - COALESCE(last_reinforced_at, created_at))) / 3600
                )
            WHERE status = 'pending'
            """,
            self.decay_hourly,
        )
        # Then discard ones that fell below threshold
        await self.db.execute(
            """
            UPDATE l2_buffer
            SET status = 'discarded'
            WHERE status = 'pending' AND current_confidence < 0.2
            """,
        )
        try:
            return int(decay_result.split()[-1])
        except Exception:
            return 0

    async def expire_due(self) -> int:
        """For pending rows past expires_at: rescue if confidence > 0.6 (extend),
        otherwise mark expired. Returns count expired."""
        # Step 1: rescue
        await self.db.execute(
            """
            UPDATE l2_buffer
            SET expires_at = NOW() + ($1 * INTERVAL '1 hour')
            WHERE status = 'pending'
              AND expires_at < NOW()
              AND current_confidence > $2
            """,
            self.ttl_hours, RESCUE_CONFIDENCE,
        )
        # Step 2: expire the rest
        result = await self.db.execute(
            """
            UPDATE l2_buffer
            SET status = 'expired'
            WHERE status = 'pending' AND expires_at < NOW()
            """,
        )
        try:
            return int(result.split()[-1])
        except Exception:
            return 0

    async def _find_similar(self, embedding: list[float], tenant_id: str,
                            user_id: str, k: int = 3
                            ) -> list[tuple[UUID, str, float]]:
        """Returns [(id, content, similarity)] for top-k pending L2 items."""
        emb_str = "[" + ",".join(str(x) for x in embedding) + "]"
        rows = await self.db.fetch(
            """
            SELECT id, content,
                   1 - (embedding <=> $1::vector) AS similarity
            FROM l2_buffer
            WHERE tenant_id = $2 AND user_id = $3 AND status = 'pending'
            ORDER BY embedding <=> $1::vector
            LIMIT $4
            """,
            emb_str, tenant_id, user_id, k,
        )
        return [(r["id"], r["content"], float(r["similarity"])) for r in rows]

    async def _insert_new(self, candidate, tenant_id, user_id, chat_id, emb) -> UUID:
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

    async def _judge_ambiguous(self, new_content: str, existing_content: str
                                ) -> Literal["reinforce", "new", "contradict"]:
        prompt = f"""Two statements about the same user:

Existing: {existing_content}
New:      {new_content}

Decide ONE: reinforce (same fact, possibly rephrased), new (different fact), contradict (opposes).

Output ONLY JSON: {{"action": "reinforce|new|contradict"}}"""
        text, _ = await self.openrouter.chat_completion(
            model="anthropic/claude-haiku-4.5",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=50,
        )
        m = re.search(r"\{.*?\}", text, re.DOTALL)
        if not m:
            return "new"
        try:
            data = json.loads(m.group(0))
            action = data.get("action", "new")
            if action in ("reinforce", "new", "contradict"):
                return action  # type: ignore[return-value]
        except Exception:
            pass
        return "new"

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
