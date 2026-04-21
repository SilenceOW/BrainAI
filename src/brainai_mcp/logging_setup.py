"""JSONL append-only logger. One line per tool-call."""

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
            f.write(json.dumps(entry, default=str) + "\n")


LOGGER = JSONLLogger(CONFIG.log_path)
