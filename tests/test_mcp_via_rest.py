"""MCP tools must call REST API, not Postgres directly.

Strategy: monkeypatch httpx so we capture outgoing requests, assert each tool
emits the right REST call shape.
"""

from __future__ import annotations

import os
import pytest
from unittest.mock import AsyncMock


@pytest.fixture(autouse=True)
def _mcp_env(monkeypatch):
    """Set required env for MCP config loading."""
    monkeypatch.setenv("BRAINAI_API_URL", "http://test")
    monkeypatch.setenv("BRAINAI_API_KEY", "k-test")
    monkeypatch.setenv("BRAINAI_MCP_TIMEOUT_S", "5")


@pytest.mark.asyncio
async def test_remember_calls_post_messages(monkeypatch):
    captured = {}

    async def fake_post(self, url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        resp = AsyncMock()
        resp.status_code = 200
        resp.json = lambda: {"job_id": "j1", "session_id": "s1"}
        resp.raise_for_status = lambda: None
        return resp

    monkeypatch.setattr("httpx.AsyncClient.post", fake_post)

    from brainai_mcp.tools.remember import remember
    result = await remember(user_id="u1", text="hello")
    assert captured["url"].endswith("/v1/messages") or "/v1/messages" in captured["url"]
    body = captured["json"]
    assert body["content"] == "hello"
    assert body["user_id"] == "u1"


@pytest.mark.asyncio
async def test_recall_calls_post_recall(monkeypatch):
    captured = {}

    async def fake_post(self, url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        resp = AsyncMock()
        resp.status_code = 200
        resp.json = lambda: {"memories": [], "guardrails": {"system_block": ""}}
        resp.raise_for_status = lambda: None
        return resp

    monkeypatch.setattr("httpx.AsyncClient.post", fake_post)

    from brainai_mcp.tools.recall import recall
    await recall(user_id="u1", query="what do I like")
    assert "/v1/recall" in captured["url"]


@pytest.mark.asyncio
async def test_list_memories_calls_get_memories(monkeypatch):
    captured = {}

    async def fake_get(self, url, **kwargs):
        captured["url"] = url
        captured["params"] = kwargs.get("params")
        resp = AsyncMock()
        resp.status_code = 200
        resp.json = lambda: {"memories": []}
        resp.raise_for_status = lambda: None
        return resp

    monkeypatch.setattr("httpx.AsyncClient.get", fake_get)

    from brainai_mcp.tools.list_memories import list_memories
    await list_memories(user_id="u1", memory_type="semantic", limit=20)
    assert "/v1/memories" in captured["url"]
    params = captured["params"] or {}
    assert params.get("user_id") == "u1"


@pytest.mark.asyncio
async def test_health_check_calls_get_health(monkeypatch):
    captured = {}

    async def fake_get(self, url, **kwargs):
        captured["url"] = url
        resp = AsyncMock()
        resp.status_code = 200
        resp.json = lambda: {"status": "ok"}
        resp.raise_for_status = lambda: None
        return resp

    monkeypatch.setattr("httpx.AsyncClient.get", fake_get)

    from brainai_mcp.tools.health_check import health_check
    await health_check()
    assert "/v1/health" in captured["url"]


def test_no_direct_db_imports():
    """MCP tools must not import asyncpg / local embedder."""
    import importlib, sys
    for mod_name in [
        "brainai_mcp.tools.remember",
        "brainai_mcp.tools.recall",
        "brainai_mcp.tools.list_memories",
        "brainai_mcp.tools.health_check",
    ]:
        if mod_name in sys.modules:
            del sys.modules[mod_name]
        mod = importlib.import_module(mod_name)
        with open(mod.__file__) as f:
            src = f.read()
        assert "asyncpg" not in src, f"{mod_name} imports asyncpg directly"
        assert "from brainai_mcp.db" not in src, f"{mod_name} imports local db"
        assert "from brainai_mcp.embeddings" not in src, f"{mod_name} imports local embeddings"


def test_deleted_modules_absent():
    """Verify db.py, embeddings.py, v02/ no longer exist."""
    import os
    base = os.path.join(os.path.dirname(__file__), "..", "src", "brainai_mcp")
    base = os.path.abspath(base)
    assert not os.path.exists(os.path.join(base, "db.py"))
    assert not os.path.exists(os.path.join(base, "embeddings.py"))
    assert not os.path.exists(os.path.join(base, "v02"))
