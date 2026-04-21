"""FastMCP server entry point. Registers tools, manages lifecycle."""

import time
from contextlib import asynccontextmanager
from typing import AsyncIterator
from uuid import uuid4

from mcp.server.fastmcp import FastMCP

from brainai_mcp.db import DB_INSTANCE
from brainai_mcp.logging_setup import LOGGER

# Session-id = one UUID for entire process lifecycle (v0.1 pragmatic, see spec §3.5)
SESSION_ID = str(uuid4())
SERVER_START_TS = time.time()


@asynccontextmanager
async def _lifespan(server: FastMCP) -> AsyncIterator[None]:
    """Startup → yield → shutdown, all within FastMCP's event loop."""
    await DB_INSTANCE.connect()
    LOGGER.log(event="server_start", session_id=SESSION_ID)
    try:
        yield
    finally:
        await DB_INSTANCE.close()
        LOGGER.log(event="server_stop", session_id=SESSION_ID)


mcp = FastMCP("brainai", lifespan=_lifespan)


@mcp.tool()
async def health_check() -> str:
    """Verify BrainAI MCP server operational status. ADMIN/DEBUG tool.

    CALL ONLY when:
      - User asks "are you connected?", "is memory working?", "проверь соединение"
      - Troubleshooting after a failed tool call

    DO NOT call proactively or for normal conversation.

    Returns component-level status: database, embedding service, log file, uptime.
    """
    from brainai_mcp.tools.health_check import run_health_check

    result = await run_health_check()
    return result


# Additional tools registered in later phases.


def run() -> None:
    mcp.run()
