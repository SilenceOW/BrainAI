"""health_check tool — component-level server status report."""

import os
import time

from brainai_mcp.config import CONFIG
from brainai_mcp.db import DB_INSTANCE
from brainai_mcp.embeddings import EMBEDDINGS
from brainai_mcp.logging_setup import LOGGER


EMBED_CACHE_STALE_SEC = 5 * 60  # 5 min


async def _check_db() -> tuple[str, str]:
    """Returns (status, detail)."""
    try:
        latency_ms = await DB_INSTANCE.ping()
        used, total = await DB_INSTANCE.pool_stats()
        return "OK", f"latency {latency_ms:.1f}ms, pool {used}/{total} active"
    except Exception as e:
        return "FAIL", f"{type(e).__name__}: {e}"


async def _check_embeddings() -> tuple[str, str]:
    """Returns (status, detail). Uses cached success; pings if stale."""
    now = time.time()
    last = EMBEDDINGS.last_success_ts
    if last is not None and (now - last) < EMBED_CACHE_STALE_SEC:
        ago = now - last
        return "OK", f"{CONFIG.embedding_model}, last call {ago:.0f}s ago"
    try:
        await EMBEDDINGS.embed("healthcheck")
        return "OK", f"{CONFIG.embedding_model}, just verified"
    except Exception as e:
        return "FAIL", f"{type(e).__name__}"


def _check_log() -> tuple[str, str]:
    path = CONFIG.log_path
    if os.access(os.path.dirname(path) or ".", os.W_OK):
        return "OK", f"{path}, writable"
    return "FAIL", f"{path}, not writable"


async def run_health_check() -> str:
    from brainai_mcp.server import SERVER_START_TS, SESSION_ID

    db_status, db_detail = await _check_db()
    emb_status, emb_detail = await _check_embeddings()
    log_status, log_detail = _check_log()

    uptime_sec = int(time.time() - SERVER_START_TS)
    hh = uptime_sec // 3600
    mm = (uptime_sec % 3600) // 60
    ss = uptime_sec % 60
    uptime = f"{hh:02d}:{mm:02d}:{ss:02d}"

    overall = "HEALTHY" if all(
        s == "OK" for s in (db_status, emb_status, log_status)
    ) else "DEGRADED"

    report = (
        f"BrainAI MCP v0.1 — Health Check\n"
        f"  Database:       {db_status} ({db_detail})\n"
        f"  Embeddings:     {emb_status} ({emb_detail})\n"
        f"  Log file:       {log_status} ({log_detail})\n"
        f"  Uptime:         {uptime}\n"
        f"  Session ID:     {SESSION_ID[:8]}...\n"
        f"Overall: {overall}"
    )

    LOGGER.log(
        tool="health_check",
        session_id=SESSION_ID,
        overall=overall,
        db=db_status,
        embeddings=emb_status,
        log_file=log_status,
    )
    return report
