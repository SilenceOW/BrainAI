"""Hourly decay + expiry runner.
Run via cron: `0 * * * *  cd /app && uv run python scripts/decay_l2_cron.py`
Or via docker-compose `worker` container's secondary command.
"""

import asyncio
import os

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.layers.l2_short_term import L2ShortTermBuffer


async def main():
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    o = OpenRouterAdapter(api_key=os.environ["OPENROUTER_API_KEY"])
    await pg.connect()
    try:
        l2 = L2ShortTermBuffer(pg, o)
        decayed = await l2.apply_hourly_decay()
        expired = await l2.expire_due()
        print(f"decayed={decayed} expired={expired}")
    finally:
        await pg.close()
        await o.close()


if __name__ == "__main__":
    asyncio.run(main())
