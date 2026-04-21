"""list_memories tool — admin/debug dump of all user's facts."""

from brainai_mcp.config import CONFIG
from brainai_mcp.db import DB_INSTANCE
from brainai_mcp.logging_setup import LOGGER


ALLOWED_TYPES = {"identity", "preference", "project", "goal", "decision"}
MAX_LIMIT = 200


async def run_list_memories(type: str | None, limit: int) -> str:
    from brainai_mcp.server import SESSION_ID

    if type is not None and type not in ALLOWED_TYPES:
        return f"Error: type must be one of {sorted(ALLOWED_TYPES)} or omitted"
    if limit < 1 or limit > MAX_LIMIT:
        return f"Error: limit must be in [1, {MAX_LIMIT}], got {limit}"

    try:
        rows = await DB_INSTANCE.list_facts(
            user_id=CONFIG.user_id,
            type_filter=type,
            limit=limit,
        )
    except Exception as e:
        LOGGER.log(
            tool="list_memories",
            session_id=SESSION_ID,
            level="error",
            error=f"{e.__class__.__name__}: {e}",
        )
        return "Failed to list: storage error"

    LOGGER.log(
        tool="list_memories",
        session_id=SESSION_ID,
        user_id=CONFIG.user_id,
        type_filter=type,
        limit=limit,
        returned_count=len(rows),
    )

    if not rows:
        return "No memories stored yet."

    filter_note = f" (type={type})" if type else ""
    lines = [f"{len(rows)} memories{filter_note}, newest first:\n"]
    for i, row in enumerate(rows, 1):
        date = row["created_at"].strftime("%Y-%m-%d %H:%M")
        lines.append(
            f"{i}. [{row['type']}, {date}, conf={row['confidence']:.2f}]\n"
            f'   "{row["content"]}"\n'
        )
    return "\n".join(lines)
