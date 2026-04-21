"""Load + validate env vars. Sole place that touches os.environ."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    openrouter_api_key: str
    database_url: str
    user_id: str
    log_path: str
    embedding_model: str
    similarity_threshold: float
    db_pool_size: int
    openrouter_base_url: str


def _required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ConfigError(
            f"Missing required env var {name!r}. "
            f"Copy .env.example to .env and fill in values."
        )
    return value


CONFIG = Config(
    openrouter_api_key=_required("OPENROUTER_API_KEY"),
    database_url=_required("DATABASE_URL"),
    user_id=os.environ.get("BRAINAI_USER_ID", "local"),
    log_path=os.environ.get("BRAINAI_LOG_PATH", "logs/v0.1.jsonl"),
    embedding_model=os.environ.get(
        "BRAINAI_EMBEDDING_MODEL", "openai/text-embedding-3-small"
    ),
    similarity_threshold=float(
        os.environ.get("BRAINAI_SIMILARITY_THRESHOLD", "0.60")
    ),
    db_pool_size=int(os.environ.get("BRAINAI_DB_POOL_SIZE", "5")),
    openrouter_base_url=os.environ.get(
        "BRAINAI_OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
    ),
)
