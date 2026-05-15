"""Seed v2: load demo archetype data from JSON files into BrainAI Postgres.

JSON shape: { "memories": [...], "edges": [...], "tenant_id", "user_id" }
Each memory gets a fresh UUID; edges resolve via content-prefix matching.
After insertion, edges are denormalized into memories.metadata.edges_to so
the frontend MemoryGraph can render them.

Note: scripts/fix_demo_tenant_isolation.sql and scripts/enrich_demo_graph.sql are
no longer needed — this v2 script handles tenant_id correctly and denormalizes
edges inline. Run this single script on prod to get a complete, self-consistent
seed for all 3 demo archetypes.

Usage:
    cd code && uv run python scripts/seed_demo_data_v2.py            # full seed
    cd code && uv run python scripts/seed_demo_data_v2.py --clear    # wipe only
    cd code && uv run python scripts/seed_demo_data_v2.py --verify   # print counts
"""

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from dotenv import load_dotenv

from brainai_core.adapters.postgres import PostgresAdapter

load_dotenv()

# Fake 1536-dim zero embedding — sufficient for demo (no semantic search needed)
ZERO_EMBEDDING_STR: str = "[" + ",".join(["0.0"] * 1536) + "]"

DEMO_TENANT = "demo-control-panel"
DEMO_USERS = ("masha-volkova", "james-whitfield", "ellie-martinez")
SEED_DIR = Path(__file__).parent / "seed_data"
ARCHETYPE_FILES = ["masha_volkova", "james_whitfield", "ellie_martinez"]


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def parse_ts(iso: str | None) -> datetime | None:
    """Parse ISO 8601 string → timezone-aware datetime. Returns None for falsy input."""
    if not iso:
        return None
    s = iso.replace("Z", "+00:00") if iso.endswith("Z") else iso
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def load_archetypes() -> list[dict]:
    """Read all 3 archetype JSON files from seed_data/."""
    out = []
    for stem in ARCHETYPE_FILES:
        p = SEED_DIR / f"{stem}.json"
        data = json.loads(p.read_text())
        out.append(data)
        print(f"[load] {stem}.json — {len(data['memories'])} memories, {len(data['edges'])} edges")
    return out


def _resolve(prefix: str, content_map: dict[str, UUID]) -> UUID | None:
    """Find UUID where stored key starts-with or contains the first 30 chars of prefix."""
    target = prefix.strip()[:30]
    matches = [u for c, u in content_map.items() if c.startswith(target) or target in c]
    if len(matches) == 1:
        return matches[0]
    return None  # ambiguous (>1) or missing — caller will skip


# ─────────────────────────────────────────────
# Core operations
# ─────────────────────────────────────────────

async def wipe_demo(pool) -> None:
    """Delete all demo memories (and cascade-delete memory_edges via FK)."""
    async with pool.acquire() as con:
        n = await con.fetchval(
            "SELECT COUNT(*) FROM memories WHERE tenant_id = $1 AND user_id = ANY($2)",
            DEMO_TENANT, list(DEMO_USERS),
        )
        await con.execute(
            "DELETE FROM memories WHERE tenant_id = $1 AND user_id = ANY($2)",
            DEMO_TENANT, list(DEMO_USERS),
        )
        print(f"[wipe] Deleted {n} memories (edges cascade-deleted via FK)")


async def seed_one(
    pool,
    archetype: dict,
    all_content_map: dict[str, UUID],
) -> tuple[int, int, int]:
    """Insert one archetype's memories + edges.

    Returns:
        (mem_count, edges_inserted, edges_skipped)
    """
    user_id = archetype["user_id"]
    tenant_id = archetype.get("tenant_id", DEMO_TENANT)
    content_map: dict[str, UUID] = {}

    async with pool.acquire() as con:
        async with con.transaction():
            # ── Memories ──────────────────────────────────────
            for mem in archetype["memories"]:
                mid = uuid4()
                created = parse_ts(mem.get("created_at")) or datetime.now(timezone.utc)
                valid_at = parse_ts(mem.get("valid_at"))
                invalid_at = parse_ts(mem.get("invalid_at"))
                # Some JSONs carry an explicit expired_at field; honour it if present
                expired_at = parse_ts(mem.get("expired_at")) if mem.get("expired_at") else None
                updated_at = valid_at or created

                await con.execute(
                    """
                    INSERT INTO memories (
                        id, user_id, tenant_id, memory_type, content, embedding,
                        confidence, significance, source,
                        created_at, valid_at, invalid_at, expired_at, updated_at,
                        canonical_entity, entity_variants, metadata,
                        last_referenced, reference_count, is_active, source_l2_ids
                    ) VALUES (
                        $1, $2, $3, $4::memory_type, $5, $6::vector,
                        $7, $8, $9,
                        $10, $11, $12, $13, $14,
                        $15, $16, $17::jsonb,
                        NULL, 0, $18, '{}'::uuid[]
                    )
                    """,
                    mid,
                    user_id,
                    tenant_id,
                    mem["memory_type"],
                    mem["content"],
                    ZERO_EMBEDDING_STR,
                    float(mem["confidence"]),
                    float(mem["significance"]),
                    mem["source"],
                    created,
                    valid_at,
                    invalid_at,
                    expired_at,
                    updated_at,
                    mem.get("canonical_entity"),
                    list(mem.get("entity_variants", [])),
                    json.dumps(mem.get("metadata", {})),
                    # is_active is a lifecycle flag (soft-delete) and is
                    # independent of bitemporal retraction. Retracted memories
                    # (invalid_at NOT NULL) must remain is_active=TRUE so the
                    # timeline endpoint includes them in the audit trail.
                    # Status="invalidated" is derived from invalid_at alone.
                    True,
                )
                key = mem["content"][:80]
                content_map[key] = mid
                all_content_map[key] = mid

            # ── Edges ─────────────────────────────────────────
            edges_inserted = 0
            edges_skipped = 0
            for edge in archetype["edges"]:
                from_id = _resolve(edge["from_content"], content_map)
                to_id = _resolve(edge["to_content"], content_map)
                if not from_id or not to_id:
                    edges_skipped += 1
                    print(
                        f"  [skip edge] {edge['from_content'][:35]!r} -> "
                        f"{edge['to_content'][:35]!r}  "
                        f"(from={bool(from_id)} to={bool(to_id)})"
                    )
                    continue
                if from_id == to_id:
                    edges_skipped += 1
                    print(f"  [skip edge] self-loop on {edge['from_content'][:40]!r}")
                    continue
                await con.execute(
                    """
                    INSERT INTO memory_edges
                        (from_id, to_id, edge_type, weight, created_at, tenant_id)
                    VALUES ($1, $2, $3::edge_type, $4, NOW(), $5)
                    ON CONFLICT (from_id, to_id, edge_type) DO NOTHING
                    """,
                    from_id,
                    to_id,
                    edge["edge_type"],
                    float(edge["weight"]),
                    tenant_id,
                )
                edges_inserted += 1

    return (len(archetype["memories"]), edges_inserted, edges_skipped)


async def denormalize(pool) -> None:
    """Aggregate memory_edges into memories.metadata.edges_to for frontend graph rendering."""
    async with pool.acquire() as con:
        await con.execute(
            """
            WITH edge_aggs AS (
                SELECT
                    from_id,
                    jsonb_agg(jsonb_build_object(
                        'to',     to_id::text,
                        'type',   edge_type::text,
                        'weight', weight
                    )) AS edges
                FROM memory_edges
                WHERE tenant_id = $1
                GROUP BY from_id
            )
            UPDATE memories m
               SET metadata = COALESCE(m.metadata, '{}'::jsonb)
                              || jsonb_build_object('edges_to', e.edges)
              FROM edge_aggs e
             WHERE m.id = e.from_id
               AND m.tenant_id = $1
            """,
            DEMO_TENANT,
        )


async def verify(pool) -> None:
    """Print a summary table of seeded rows."""
    async with pool.acquire() as con:
        print(f"\n[verify] tenant_id = {DEMO_TENANT}")

        # Memories per archetype
        rows = await con.fetch(
            """
            SELECT user_id, COUNT(*) AS n
              FROM memories
             WHERE tenant_id = $1 AND user_id = ANY($2)
             GROUP BY user_id
             ORDER BY user_id
            """,
            DEMO_TENANT, list(DEMO_USERS),
        )
        print("[verify] Memories per archetype:")
        for r in rows:
            print(f"  {r['user_id']}: {r['n']}")

        # Outgoing edges per archetype
        rows = await con.fetch(
            """
            SELECT m.user_id, COUNT(*) AS n
              FROM memory_edges e
              JOIN memories m ON m.id = e.from_id
             WHERE e.tenant_id = $1 AND m.user_id = ANY($2)
             GROUP BY m.user_id
             ORDER BY m.user_id
            """,
            DEMO_TENANT, list(DEMO_USERS),
        )
        print("[verify] Edges (outgoing) per archetype:")
        for r in rows:
            print(f"  {r['user_id']}: {r['n']}")

        # Denormalization coverage
        n_with = await con.fetchval(
            "SELECT COUNT(*) FROM memories WHERE tenant_id = $1 AND metadata ? 'edges_to'",
            DEMO_TENANT,
        )
        n_total = await con.fetchval(
            "SELECT COUNT(*) FROM memories WHERE tenant_id = $1 AND user_id = ANY($2)",
            DEMO_TENANT, list(DEMO_USERS),
        )
        print(
            f"[verify] Memories with edges_to populated: {n_with} / {n_total} "
            f"(terminal/sink nodes may have none)"
        )


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

async def main() -> None:
    ap = argparse.ArgumentParser(
        description="BrainAI v2 demo seed — JSON-driven, edges denormalized inline"
    )
    ap.add_argument("--clear", action="store_true", help="Wipe demo data only, do not re-seed")
    ap.add_argument("--verify", action="store_true", help="Print row counts (no mutations)")
    args = ap.parse_args()

    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        raise SystemExit("ERROR: DATABASE_URL environment variable is not set")

    pg = PostgresAdapter(dsn)
    await pg.connect()
    pool = pg._pool  # asyncpg Pool; PostgresAdapter wraps it at ._pool

    try:
        if args.verify:
            await verify(pool)
            return

        if args.clear:
            await wipe_demo(pool)
            return

        # ── Full seed ─────────────────────────────────────────
        await wipe_demo(pool)

        archetypes = load_archetypes()
        all_map: dict[str, UUID] = {}
        total_m = total_e = total_skip = 0

        for a in archetypes:
            print(f"\n[{a['archetype']}] user_id={a['user_id']}")
            m, e, s = await seed_one(pool, a, all_map)
            total_m += m
            total_e += e
            total_skip += s
            print(f"  memories: {m}  edges inserted: {e}  edges skipped: {s}")

        print("\n[denormalize] populating metadata.edges_to from memory_edges ...")
        await denormalize(pool)
        print(
            f"\n[done] {total_m} memories inserted, "
            f"{total_e} edges inserted, "
            f"{total_skip} edges skipped.\n"
        )
        await verify(pool)

    finally:
        await pg.close()


if __name__ == "__main__":
    asyncio.run(main())
