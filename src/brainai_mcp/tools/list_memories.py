"""MCP tool: list_memories — GET /v1/memories?user_id=..."""

from __future__ import annotations

from brainai_mcp.api_client import BrainAIClient


async def list_memories(
    user_id: str,
    memory_type: str | None = None,
    limit: int = 100,
    # Legacy field alias for server.py compat
    type: str | None = None,
) -> dict:
    """List memories from BrainAI REST API."""
    effective_type = type if type is not None else memory_type
    params: dict = {"user_id": user_id, "limit": limit}
    if effective_type:
        params["type"] = effective_type
    async with BrainAIClient() as client:
        return await client.get("/v1/memories", params=params)


async def run_list_memories(type: str | None, limit: int) -> str:
    """Adapter called by server.py — maps legacy sig to REST call."""
    from brainai_mcp.config import load_config
    config = load_config()
    result = await list_memories(user_id=config.user_id, type=type, limit=limit)
    memories = result.get("memories", [])

    if not memories:
        return "No memories stored yet."

    filter_note = f" (type={type})" if type else ""
    lines = [f"{len(memories)} memories{filter_note}, newest first:\n"]
    for i, mem in enumerate(memories, 1):
        content = mem.get("content", "")
        mem_type = mem.get("type", "?")
        confidence = mem.get("confidence", 0.0)
        created_at = mem.get("created_at", "")
        lines.append(
            f"{i}. [{mem_type}, {created_at}, conf={confidence:.2f}]\n"
            f'   "{content}"\n'
        )
    return "\n".join(lines)
