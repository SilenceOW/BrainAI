"""remember tool — store persistent fact about user to L4."""

from brainai_mcp.config import CONFIG
from brainai_mcp.db import DB_INSTANCE
from brainai_mcp.embeddings import EMBEDDINGS
from brainai_mcp.logging_setup import LOGGER


ALLOWED_TYPES = {"identity", "preference", "project", "goal", "decision"}


async def run_remember(content: str, type: str, confidence: float) -> str:
    from brainai_mcp.server import SESSION_ID

    # Defensive — FastMCP should validate on enum, but useful on integration errors
    if type not in ALLOWED_TYPES:
        return f"Error: type must be one of {sorted(ALLOWED_TYPES)}, got {type!r}"
    if not (0.0 <= confidence <= 1.0):
        return f"Error: confidence must be in [0,1], got {confidence}"
    if not content.strip():
        return "Error: content must not be empty"

    try:
        embedding = await EMBEDDINGS.embed(content)
    except Exception as e:
        LOGGER.log(
            tool="remember",
            session_id=SESSION_ID,
            level="error",
            stage="embedding",
            error=f"{e.__class__.__name__}: {e}",
        )
        return "Failed to store fact: embedding service unavailable. Please try again."

    try:
        fact_id = await DB_INSTANCE.insert_fact(
            user_id=CONFIG.user_id,
            session_id=SESSION_ID,
            content=content,
            type=type,
            confidence=confidence,
            embedding=embedding,
        )
    except Exception as e:
        LOGGER.log(
            tool="remember",
            session_id=SESSION_ID,
            level="error",
            stage="db_insert",
            error=f"{e.__class__.__name__}: {e}",
        )
        return "Failed to store fact: storage error"

    LOGGER.log(
        tool="remember",
        session_id=SESSION_ID,
        user_id=CONFIG.user_id,
        type=type,
        confidence=confidence,
        content_len=len(content),
        fact_id=str(fact_id),
    )
    return f"Stored fact {fact_id} (type={type}, confidence={confidence})"
