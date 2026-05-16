"""Async HTTP client for BrainAI REST API — used by MCP tools."""

from __future__ import annotations

import httpx
from typing import Any

from brainai_mcp.config import load_config


class BrainAIClient:
    """Async context-manager HTTP client to the BrainAI REST API."""

    def __init__(self, config=None):
        self.config = config or load_config()
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "BrainAIClient":
        self._client = httpx.AsyncClient(
            base_url=self.config.api_base_url,
            headers={"Authorization": f"Bearer {self.config.api_key}"},
            timeout=self.config.timeout_s,
        )
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def post(self, path: str, json: dict) -> dict[str, Any]:
        assert self._client is not None, "use as async context manager"
        r = await self._client.post(path, json=json)
        r.raise_for_status()
        return r.json()

    async def get(self, path: str, params: dict | None = None) -> dict[str, Any]:
        assert self._client is not None, "use as async context manager"
        r = await self._client.get(path, params=params or {})
        r.raise_for_status()
        return r.json()
