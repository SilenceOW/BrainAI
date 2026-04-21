"""recall tool — search user's L4 memory for facts similar to query."""

from brainai_mcp.config import CONFIG
from brainai_mcp.db import DB_INSTANCE
from brainai_mcp.embeddings import EMBEDDINGS
from brainai_mcp.logging_setup import LOGGER


ALLOWED_TYPES = {"identity", "preference", "project", "goal", "decision"}
MAX_K = 20


async def run_recall(query: str, type: str | None, k: int) -> str:
    from brainai_mcp.server import SESSION_ID

    if type is not None and type not in ALLOWED_TYPES:
        return f"Error: type must be one of {sorted(ALLOWED_TYPES)} or omitted"
    if k < 1 or k > MAX_K:
        return f"Error: k must be in [1, {MAX_K}], got {k}"
    if not query.strip():
        return "Error: query must not be empty"

    try:
        query_vec = await EMBEDDINGS.embed(query)
    except Exception as e:
        LOGGER.log(
            tool="recall",
            session_id=SESSION_ID,
            level="error",
            stage="embedding",
            error=f"{e.__class__.__name__}: {e}",
        )
        return "Failed to recall: embedding service unavailable. Please try again."

    try:
        rows = await DB_INSTANCE.recall_facts(
            user_id=CONFIG.user_id,
            query_vec=query_vec,
            k=k,
            type_filter=type,
        )
    except Exception as e:
        LOGGER.log(
            tool="recall",
            session_id=SESSION_ID,
            level="error",
            stage="db_query",
            error=f"{e.__class__.__name__}: {e}",
        )
        return "Failed to recall: storage error"

    # Filter by similarity threshold
    filtered = [r for r in rows if r["similarity"] >= CONFIG.similarity_threshold]

    LOGGER.log(
        tool="recall",
        session_id=SESSION_ID,
        user_id=CONFIG.user_id,
        query_len=len(query),
        type_filter=type,
        k=k,
        raw_count=len(rows),
        filtered_count=len(filtered),
        top1_similarity=filtered[0]["similarity"] if filtered else None,
    )

    if not filtered:
        return "No relevant memories found for this query."

    lines = [f"Found {len(filtered)} relevant memories (similarity ≥ {CONFIG.similarity_threshold:.2f}):\n"]
    for i, row in enumerate(filtered, 1):
        date = row["created_at"].strftime("%Y-%m-%d")
        lines.append(
            f"{i}. [{row['type']}, {date}, conf={row['confidence']:.2f}]\n"
            f'   "{row["content"]}"\n'
            f"   → similarity {row['similarity']:.2f}\n"
        )
    return "\n".join(lines)
