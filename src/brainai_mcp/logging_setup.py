"""JSONL append-only logger. One line per event.

v0.2 event types (semantic categories):
  ── v0.1 (still emitted) ──
    server_start / server_stop / tool_call / tool_error / health_*

  ── v0.2 — extractor (online, per-message) ──
    extract_called      — extractor invoked
    extract_skipped     — message didn't yield candidates (greeting, hedged, etc)
    extract_candidates  — N candidates produced for L2

  ── v0.2 — L2 buffer ──
    l2_insert           — candidate inserted
    l2_reinforced       — match → confidence++
    l2_decayed          — hourly decay applied
    l2_expired          — TTL passed, status='expired'

  ── v0.2 — consolidation ──
    consolidate_start   — pipeline run begin
    consolidate_classified
    consolidate_conflict_detected
    consolidate_resolved      — Sonnet picked one of 5 actions
    consolidate_stored        — INSERT into memories
    consolidate_skill_created
    consolidate_pruned
    consolidate_end           — total stats

  ── v0.2 — retrieval ──
    retrieve_called           — query received
    retrieve_pool             — top-15 returned by vector
    retrieve_reranked         — top-5 after rerank
    retrieve_graph_expanded   — N edges followed

  ── v0.2 — decay (background) ──
    decay_l2 / decay_ltm
"""

import json
import time
from pathlib import Path
from typing import Any

from brainai_mcp.config import CONFIG


class JSONLLogger:
    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, **fields: Any) -> None:
        entry = {"ts": time.time(), **fields}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str, ensure_ascii=False) + "\n")


LOGGER = JSONLLogger(CONFIG.log_path)
