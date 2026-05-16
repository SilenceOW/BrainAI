"""MCP tool: health_check — GET /v1/health."""

from __future__ import annotations

from brainai_mcp.api_client import BrainAIClient


async def health_check() -> dict:
    """Check BrainAI REST API health."""
    async with BrainAIClient() as client:
        return await client.get("/v1/health")


async def run_health_check() -> str:
    """Adapter called by server.py — returns human-readable status."""
    try:
        result = await health_check()
        status = result.get("status", "unknown")
        components = result.get("components", {})
        lines = [f"BrainAI REST API — Health Check\n  Status: {status}"]
        for name, info in components.items():
            if isinstance(info, dict):
                comp_status = info.get("status", "?")
                detail = info.get("detail", "")
                lines.append(f"  {name}: {comp_status}" + (f" ({detail})" if detail else ""))
            else:
                lines.append(f"  {name}: {info}")
        overall = "HEALTHY" if status == "ok" else "DEGRADED"
        lines.append(f"Overall: {overall}")
        return "\n".join(lines)
    except Exception as e:
        return f"BrainAI REST API — Health Check\nOverall: UNREACHABLE ({type(e).__name__}: {e})"
