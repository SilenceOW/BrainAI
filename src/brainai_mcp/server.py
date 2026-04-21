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


@mcp.tool()
async def remember(
    content: str,
    type: str,
    confidence: float = 0.9,
) -> str:
    """Store a persistent fact about the user to long-term memory.

    CALL THIS TOOL WHEN the user states something that should persist across
    future conversations:
      - Stable fact about self (name, role, location, tools) → type="identity"
      - Preference (code style, format, tone) → type="preference"
      - Ongoing project they're working on → type="project"
      - Goal or plan → type="goal"
      - Clear decision they've made → type="decision"
      - Explicit "remember that X" / "save this" → best-fit type

    DO NOT call when:
      - User is asking a question (use `recall` instead)
      - Statement is transient / only relevant to current conversation
      - Statement is hedged ("I think...", "maybe...") — low confidence

    Confidence guidance:
      - 0.9+ for direct user statements ("I work at X")
      - 0.6-0.8 for inferred facts ("user seems to prefer Y")
      - Default 0.9 if unsure

    Returns fact_id and confirmation text.
    """
    from brainai_mcp.tools.remember import run_remember

    return await run_remember(content, type, confidence)


@mcp.tool()
async def recall(
    query: str,
    type: str | None = None,
    k: int = 5,
) -> str:
    """Search the user's long-term memory for facts relevant to a query.

    CALL THIS TOOL WHEN:
      - User asks about themselves ("what do I...", "my X", "do you remember...")
      - User asks about their preferences, projects, goals
      - Past context about the user would meaningfully improve the answer

    DO NOT call when:
      - Question is general-knowledge (not about user specifically)
      - Current conversation already contains the answer
      - Question is trivial and adding memory would be noise

    QUERY FORMAT — critical for retrieval quality:
      Stored facts use a normalized third-person phrase form, e.g.
      "works at Alles", "prefers TypeScript over JavaScript", "lives in Moscow".
      Your query must be a SHORT natural-language phrase that semantically
      resembles how the fact was stored. Embedding similarity is measured on
      whole-phrase meaning, NOT keyword overlap.

      Good queries (single focused phrases):
        query="works at"              → employment / workplace facts
        query="TypeScript preference" → language preferences
        query="current project"       → active project facts
        query="where I live"          → location facts

      Bad queries (DO NOT do this):
        query="work job career occupation employment"   (keyword soup — low similarity)
        query="please tell me everything about my job"  (verbose; dilutes signal)
        query="user"                                    (too generic)

      CRITICAL WORKED EXAMPLE:
        User asks: "what do I do for work?"
        Good query="works at"          (matches storage form "works at <X>")
        Bad  query="work job occupation" (3 keywords, low embedding similarity)

      If the first query returns "No relevant memories found", rephrase closer
      to a statement form before concluding no data exists.

    Returns top-k facts ordered by semantic similarity, with confidence scores.
    If no facts found or similarity too low, returns an empty-result message.
    """
    from brainai_mcp.tools.recall import run_recall

    return await run_recall(query, type, k)


@mcp.tool()
async def list_memories(
    type: str | None = None,
    limit: int = 50,
) -> str:
    """List stored memories for the current user. ADMIN/DEBUG tool.

    CALL ONLY when user EXPLICITLY asks to see what's stored:
      - "show me what you remember"
      - "what do you know about me?"
      - "list my memories"
      - "покажи всё что помнишь"

    DO NOT call:
      - For normal conversation (use `recall` for targeted retrieval)
      - Proactively to "give context"
      - As a general summary tool

    Returns chronological list (newest first), optionally filtered by type.
    """
    from brainai_mcp.tools.list_memories import run_list_memories

    return await run_list_memories(type, limit)


def run() -> None:
    mcp.run()
