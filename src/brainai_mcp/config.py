"""Load + validate env vars. Sole place that touches os.environ."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    # ── core (v0.1) ────────────────────────────────────────────────
    openrouter_api_key: str
    database_url: str
    user_id: str
    log_path: str
    embedding_model: str
    similarity_threshold: float
    db_pool_size: int
    openrouter_base_url: str

    # ── v0.2 — model routing ──────────────────────────────────────
    extractor_model: str          # Memory Extractor (B1 winner: mem0-style on Haiku)
    consolidation_model: str      # Sonnet for conflict resolution + skill mining
    rerank_model: str             # B-graph winner: DeepSeek-V3 for top-15→5 rerank

    # ── v0.2 — pipeline behaviour ─────────────────────────────────
    l2_ttl_hours: int             # how long L2 candidates live before expiry (default 24)
    l2_decay_hourly: float        # multiplicative decay per hour without reinforcement
    l2_consolidation_threshold: int  # trigger consolidation when L2 has ≥ N pending
    consolidation_cron_hour: int  # daily cron hour (UTC), default 3 AM (analog of sleep)

    # ── v0.2 — retrieval ──────────────────────────────────────────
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


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


CONFIG = Config(
    # core
    openrouter_api_key=_required("OPENROUTER_API_KEY"),
    database_url=_required("DATABASE_URL"),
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

    # v0.2 — model routing
    extractor_model=os.environ.get(
        "BRAINAI_EXTRACTOR_MODEL", "anthropic/claude-haiku-4.5"
    ),
    consolidation_model=os.environ.get(
        "BRAINAI_CONSOLIDATION_MODEL", "anthropic/claude-sonnet-4.5"
    ),
    rerank_model=os.environ.get(
        "BRAINAI_RERANK_MODEL", "deepseek/deepseek-chat"
    ),

    # v0.2 — pipeline
    l2_ttl_hours=_int("BRAINAI_L2_TTL_HOURS", 24),
    l2_decay_hourly=_float("BRAINAI_L2_DECAY_HOURLY", 0.95),
    l2_consolidation_threshold=_int("BRAINAI_L2_CONSOLIDATION_THRESHOLD", 50),
    consolidation_cron_hour=_int("BRAINAI_CONSOLIDATION_CRON_HOUR", 3),

    # v0.2 — retrieval
    retrieve_top_k=_int("BRAINAI_RETRIEVE_TOP_K", 5),
    retrieve_pool_k=_int("BRAINAI_RETRIEVE_POOL_K", 15),
    retrieve_min_confidence=_float("BRAINAI_RETRIEVE_MIN_CONFIDENCE", 0.4),
    entity_boost=_float("BRAINAI_ENTITY_BOOST", 0.2),
)
