"""OpenRouter HTTP client with ZDR header by default. Used by extractor + reranker.
Embeddings: text-embedding-3-small (1536-dim, pgvector-compatible).
Chat: any OpenRouter-listed model (Haiku/Sonnet/DeepSeek)."""

import asyncio
import random
from typing import Any

import httpx

BASE_URL = "https://openrouter.ai/api/v1"
EMBED_MODEL = "openai/text-embedding-3-small"


class OpenRouterAdapter:
    def __init__(self, api_key: str, base_url: str = BASE_URL, timeout: float = 30.0):
        self.api_key = api_key
        self.base_url = base_url
        self.default_headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Data-Collection": "deny",
            "HTTP-Referer": "https://brainai.local",
            "X-Title": "BrainAI v0.2",
        }
        self._client = httpx.AsyncClient(timeout=timeout)

    async def close(self) -> None:
        await self._client.aclose()

    async def embed(self, text: str, model: str = EMBED_MODEL,
                    retries: int = 6) -> list[float]:
        last_err = None
        for attempt in range(retries):
            try:
                r = await self._client.post(
                    f"{self.base_url}/embeddings",
                    headers=self.default_headers,
                    json={"model": model, "input": text},
                )
                if r.status_code == 200:
                    data = r.json()
                    if "data" in data:
                        return data["data"][0]["embedding"]
                    last_err = f"missing 'data' field: {r.text[:120]}"
                else:
                    last_err = f"HTTP {r.status_code}: {r.text[:120]}"
            except Exception as e:
                last_err = str(e)
            await asyncio.sleep(0.5 * (attempt + 1) + random.random() * 0.3)
        raise RuntimeError(f"embed failed after {retries} retries: {last_err}")

    async def chat_completion(self, model: str, messages: list[dict[str, str]],
                              max_tokens: int = 500, temperature: float = 0.0,
                              **extra: Any) -> tuple[str, dict[str, int]]:
        r = await self._client.post(
            f"{self.base_url}/chat/completions",
            headers=self.default_headers,
            json={
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                **extra,
            },
        )
        r.raise_for_status()
        data = r.json()
        text = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage", {})
        return text, {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }
