"""Create a demo tenant for Control Panel auth. Idempotent.

Usage: cd code && uv run python scripts/create_demo_tenant.py

Prints the raw API key on stdout — copy to web/.env.local as BRAINAI_API_TOKEN.

Schema note: tenants.id is TEXT (not UUID).
"""
import asyncio
import hashlib
import os
import secrets

import asyncpg
from dotenv import load_dotenv


DEMO_TENANT_ID = "demo-control-panel"  # TEXT pk, not UUID
DEMO_TENANT_NAME = "BrainAI Demo (Control Panel)"
DEMO_PLAN = "demo"
DEMO_RATE_LIMIT = 600


async def main() -> None:
    load_dotenv()
    dsn = os.environ.get("DATABASE_URL") or "postgresql://brainai:brainai@localhost:5433/brainai"

    api_key = "brainai_demo_" + secrets.token_urlsafe(32)
    api_key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()

    conn = await asyncpg.connect(dsn)
    try:
        existing = await conn.fetchrow(
            "SELECT id FROM tenants WHERE id = $1", DEMO_TENANT_ID,
        )
        if existing:
            # Rotate the key on each run for safety
            await conn.execute(
                "UPDATE tenants SET api_key_hash = $1, name = $2, plan = $3, rate_limit_rpm = $4 WHERE id = $5",
                api_key_hash, DEMO_TENANT_NAME, DEMO_PLAN, DEMO_RATE_LIMIT, DEMO_TENANT_ID,
            )
            print("Rotated existing demo tenant.")
        else:
            await conn.execute(
                "INSERT INTO tenants (id, name, plan, rate_limit_rpm, api_key_hash) VALUES ($1, $2, $3, $4, $5)",
                DEMO_TENANT_ID, DEMO_TENANT_NAME, DEMO_PLAN, DEMO_RATE_LIMIT, api_key_hash,
            )
            print("Created new demo tenant.")
    finally:
        await conn.close()

    print()
    print("=" * 70)
    print("DEMO TENANT API KEY (set as BRAINAI_API_TOKEN in web/.env.local):")
    print()
    print(f"  {api_key}")
    print()
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
