"""MCP tool: recall — POSTs to /v1/recall."""

from __future__ import annotations

from brainai_mcp.api_client import BrainAIClient


async def recall(
    user_id: str,
    query: str,
    top_k: int = 5,
    # Legacy fields preserved for MCP interface backward compat
    type: str | None = None,
    k: int | None = None,
) -> dict:
    """Retrieve memories from BrainAI REST API via semantic search."""
    effective_top_k = k if k is not None else top_k
    body: dict = {"user_id": user_id, "query": query, "top_k": effective_top_k}
    if type is not None:
        body["type"] = type
    async with BrainAIClient() as client:
        return await client.post("/v1/recall", json=body)


async def run_recall(query: str, type: str | None, k: int) -> str:
    """Adapter called by server.py — maps legacy sig to REST call."""
    from brainai_mcp.config import load_config
    config = load_config()
    result = await recall(user_id=config.user_id, query=query, type=type, k=k)
    memories = result.get("memories", [])
    guardrails = result.get("guardrails", {})
    system_block = guardrails.get("system_block", "") if guardrails else ""

    if system_block:
        return system_block

    if not memories:
        return "No relevant memories found for this query."

    lines = [f"Found {len(memories)} relevant memories:\n"]
    for i, mem in enumerate(memories, 1):
        content = mem.get("content", "")
        mem_type = mem.get("type", "?")
        confidence = mem.get("confidence", 0.0)
        lines.append(f"{i}. [{mem_type}, conf={confidence:.2f}]\n   \"{content}\"\n")
    return "\n".join(lines)
