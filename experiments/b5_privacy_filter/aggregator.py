"""B5 — V5.2 fix: multi-turn aggregator (in-memory for experiment).

Production version targets Redis with TTL+LTRIM. Here we use a simple
defaultdict to keep the experiment self-contained.

Window = last N user_messages per (tenant, user). On each new message:
  1. push to window
  2. concatenate last N with separator " "
  3. caller tests aggregate via has_sensitive_v03_text()

API mirrors the planned Redis adapter exactly so production swap is
trivial.
"""

from collections import defaultdict, deque


class InMemoryAggregator:
    def __init__(self, window_n: int = 5):
        self.window_n = window_n
        self._buf: dict[tuple[str, str], deque[str]] = defaultdict(
            lambda: deque(maxlen=window_n)
        )

    def push_and_aggregate(
        self, tenant_id: str, user_id: str, msg: str,
    ) -> tuple[str, str]:
        """Returns two aggregates: space-joined and empty-string-joined.
        Caller checks both — empty-join catches splits at character/word
        boundary (e.g., 'my pass' + 'word is hunter2'); space-join catches
        natural multi-message sentences."""
        key = (tenant_id, user_id)
        self._buf[key].append(msg)
        items = list(self._buf[key])
        return (" ".join(items), "".join(items))

    def reset(self, tenant_id: str | None = None, user_id: str | None = None) -> None:
        if tenant_id and user_id:
            self._buf.pop((tenant_id, user_id), None)
        else:
            self._buf.clear()
