"""OpenRouter embeddings client with 1 retry and last-success cache for health_check."""

import asyncio
import time

from openai import AsyncOpenAI, APIError, APITimeoutError, RateLimitError

from brainai_mcp.config import CONFIG


class EmbeddingsClient:
    def __init__(self) -> None:
        self._client = AsyncOpenAI(
            api_key=CONFIG.openrouter_api_key,
            base_url=CONFIG.openrouter_base_url,
            timeout=10.0,
        )
        self._last_success_ts: float | None = None

    async def embed(self, text: str) -> list[float]:
        """Returns 1536-dim vector. Raises on permanent failure; retries once on transient."""
        for attempt in (1, 2):
            try:
                resp = await self._client.embeddings.create(
                    model=CONFIG.embedding_model,
                    input=text,
                )
                self._last_success_ts = time.time()
                return list(resp.data[0].embedding)
            except (RateLimitError, APITimeoutError):
                if attempt == 1:
                    await asyncio.sleep(1.5)
                    continue
                raise
            except APIError as e:
                status = getattr(e, "status_code", None)
                if status and 500 <= status < 600 and attempt == 1:
                    await asyncio.sleep(1.5)
                    continue
                raise
        raise RuntimeError("embed retry loop exited without result")

    @property
    def last_success_ts(self) -> float | None:
        return self._last_success_ts


EMBEDDINGS = EmbeddingsClient()
