"""Multi-turn privacy aggregator — closes V5.2 (split-across-messages).

Sliding window of last N user_messages per (tenant, user) in Redis. On each
new message, returns two aggregates:

- space-join:  catches sentence-boundary splits ('my password' + 'is X')
- concat-join: catches character-boundary splits ('my pass' + 'word is X')

Caller (``routes/messages.py``) runs ``has_sensitive()`` on each aggregate
and blocks the request if either matches.

Storage: Redis list ``privacy:agg:{tenant}:{user}`` updated atomically via
pipeline (LPUSH + LTRIM + EXPIRE + LRANGE in one round-trip).
"""

import redis.asyncio as redis


KEY_PREFIX = "privacy:agg:"


class PrivacyAggregator:
    def __init__(
        self, redis_client: redis.Redis, *, window_n: int, ttl_sec: int,
    ) -> None:
        self._r = redis_client
        self._n = window_n
        self._ttl = ttl_sec

    @staticmethod
    def _key(tenant_id: str, user_id: str) -> str:
        return f"{KEY_PREFIX}{tenant_id}:{user_id}"

    async def push_and_aggregate(
        self, tenant_id: str, user_id: str, msg: str,
    ) -> tuple[str, str]:
        """Push msg, trim to window_n, return (space_join, concat_join) in
        chronological order (oldest first)."""
        key = self._key(tenant_id, user_id)
        pipe = self._r.pipeline()
        pipe.lpush(key, msg)
        pipe.ltrim(key, 0, self._n - 1)
        pipe.expire(key, self._ttl)
        pipe.lrange(key, 0, -1)
        results = await pipe.execute()
        # LPUSH stores newest at index 0; reverse to chronological order.
        items = list(reversed(results[-1]))
        return (" ".join(items), "".join(items))

    async def reset(self, tenant_id: str, user_id: str) -> None:
        await self._r.delete(self._key(tenant_id, user_id))
