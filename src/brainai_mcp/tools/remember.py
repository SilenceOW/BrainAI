"""MCP tool: remember — POSTs to /v1/messages."""

from __future__ import annotations

from brainai_mcp.api_client import BrainAIClient


async def remember(
    user_id: str,
    text: str,
    role: str = "user",
    # Legacy fields preserved for MCP interface backward compat
    content: str | None = None,
    type: str | None = None,
    confidence: float | None = None,
) -> dict:
    """Submit a message to BrainAI's ingestion pipeline via REST API."""
    # Normalise: server.py passes content/type/confidence; tests pass text
    body_content = content if content is not None else text
    body: dict = {"user_id": user_id, "role": role, "content": body_content}
    if type is not None:
        body["type"] = type
    if confidence is not None:
        body["confidence"] = confidence
    async with BrainAIClient() as client:
        return await client.post("/v1/messages", json=body)


async def run_remember(content: str, type: str, confidence: float) -> str:
    """Adapter called by server.py — maps legacy sig to REST call."""
    from brainai_mcp.config import load_config
    config = load_config()
    result = await remember(
        user_id=config.user_id,
        text=content,
        content=content,
        type=type,
        confidence=confidence,
    )
    job_id = result.get("job_id", "?")
    return f"Stored (job_id={job_id}, type={type}, confidence={confidence})"
