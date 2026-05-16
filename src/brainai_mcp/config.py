"""Load + validate env vars. Sole place that touches os.environ."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    # ── v0.4 — REST client (MCP HTTP contract) ────────────────────
    api_base_url: str             # BRAINAI_API_URL, e.g. http://localhost:8080
    api_key: str                  # BRAINAI_API_KEY — required
    timeout_s: float              # BRAINAI_MCP_TIMEOUT_S, default 30.0

    # ── core (v0.1) — DEPRECATED: used by REST API server, not MCP ─
    # MCP tools no longer read these; kept for backward compat with
    # any callers that import CONFIG directly.
    openrouter_api_key: str
    database_url: str
    user_id: str
    log_path: str
    embedding_model: str
    similarity_threshold: float
    db_pool_size: int
    openrouter_base_url: str

    # ── v0.2 — model routing — DEPRECATED for MCP ─────────────────
    extractor_model: str          # Memory Extractor (B1 winner: mem0-style on Haiku)
    consolidation_model: str      # Sonnet for conflict resolution + skill mining
    rerank_model: str             # B-graph winner: DeepSeek-V3 for top-15→5 rerank

    # ── v0.2 — pipeline behaviour — DEPRECATED for MCP ────────────
    l2_ttl_hours: int             # how long L2 candidates live before expiry (default 24)
    l2_decay_hourly: float        # multiplicative decay per hour without reinforcement
    l2_consolidation_threshold: int  # trigger consolidation when L2 has ≥ N pending
    consolidation_cron_hour: int  # daily cron hour (UTC), default 3 AM (analog of sleep)

    # ── v0.2 — retrieval — DEPRECATED for MCP ─────────────────────
    retrieve_top_k: int           # final top-k after rerank (default 5)
    retrieve_pool_k: int          # top-k from vector before rerank (default 15)
    retrieve_min_confidence: float  # filter out low-confidence facts (default 0.4)
    entity_boost: float           # +sim boost for canonical_entity match (default 0.2)


def _required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ConfigError(
            f"Missing required env var {name!r}. "
            f"Copy .env.example to .env and fill in values."
        )
    return value


def _optional(name: str, default: str = "") -> str:
    """Return env var value or default (no error if missing)."""
    return os.environ.get(name, default)


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def load_config() -> Config:
    """Build and return a fresh Config from current environment."""
    return Config(
        # v0.4 — REST client
        api_base_url=os.environ.get("BRAINAI_API_URL", "http://localhost:8080"),
        api_key=_required("BRAINAI_API_KEY"),
        timeout_s=_float("BRAINAI_MCP_TIMEOUT_S", 30.0),

        # core (deprecated for MCP)
        openrouter_api_key=_optional("OPENROUTER_API_KEY"),
        database_url=_optional("DATABASE_URL"),
        user_id=os.environ.get("BRAINAI_USER_ID", "local"),
        log_path=os.environ.get("BRAINAI_LOG_PATH", "logs/v0.2.jsonl"),
        embedding_model=os.environ.get(
            "BRAINAI_EMBEDDING_MODEL", "openai/text-embedding-3-small"
        ),
        similarity_threshold=_float("BRAINAI_SIMILARITY_THRESHOLD", 0.60),
        db_pool_size=_int("BRAINAI_DB_POOL_SIZE", 5),
        openrouter_base_url=os.environ.get(
            "BRAINAI_OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        ),

        # v0.2 — model routing (deprecated for MCP)
        extractor_model=os.environ.get(
            "BRAINAI_EXTRACTOR_MODEL", "anthropic/claude-haiku-4.5"
        ),
        consolidation_model=os.environ.get(
            "BRAINAI_CONSOLIDATION_MODEL", "anthropic/claude-sonnet-4.5"
        ),
        rerank_model=os.environ.get(
            "BRAINAI_RERANK_MODEL", "deepseek/deepseek-chat"
        ),

        # v0.2 — pipeline (deprecated for MCP)
        l2_ttl_hours=_int("BRAINAI_L2_TTL_HOURS", 24),
        l2_decay_hourly=_float("BRAINAI_L2_DECAY_HOURLY", 0.95),
        l2_consolidation_threshold=_int("BRAINAI_L2_CONSOLIDATION_THRESHOLD", 50),
        consolidation_cron_hour=_int("BRAINAI_CONSOLIDATION_CRON_HOUR", 3),

        # v0.2 — retrieval (deprecated for MCP)
        retrieve_top_k=_int("BRAINAI_RETRIEVE_TOP_K", 5),
        retrieve_pool_k=_int("BRAINAI_RETRIEVE_POOL_K", 15),
        retrieve_min_confidence=_float("BRAINAI_RETRIEVE_MIN_CONFIDENCE", 0.4),
        entity_boost=_float("BRAINAI_ENTITY_BOOST", 0.2),
    )


# Module-level singleton — only valid when all env vars present.
# NOTE: MCP tools use load_config() per BrainAIClient instantiation so they
# pick up env vars set after module import (important for tests).
try:
    CONFIG = load_config()
except ConfigError:
    # Allow import without full env — tests and partial imports are fine.
    CONFIG = None  # type: ignore[assignment]
