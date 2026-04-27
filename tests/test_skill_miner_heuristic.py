import os
import re
from datetime import datetime, timedelta
from uuid import uuid4

import pytest

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import Memory, MemoryType
from brainai_core.layers.l3_episodic import L3EpisodicStore
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore
from brainai_core.services.consolidation.skill_miner import SkillMiner

DATABASE_URL = os.environ["DATABASE_URL"]
OPENROUTER_KEY = os.environ["OPENROUTER_API_KEY"]


@pytest.fixture
async def miner_fixture():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=OPENROUTER_KEY)
    l3 = L3EpisodicStore(pg)
    l4 = L4SemanticStore(pg, o)
    l5 = L5SkillsStore(pg)
    miner = SkillMiner(l3, l4, l5, o,
                       keywords=["typescript", "react", "python"])
    await pg.execute("DELETE FROM memories WHERE tenant_id='miner_t'")
    yield miner, pg, o
    await pg.execute("DELETE FROM memories WHERE tenant_id='miner_t'")
    await pg.close()
    await o.close()


async def _seed_memory(pg, o, content: str, mtype: MemoryType,
                        metadata: dict | None = None):
    emb = await o.embed(content)
    emb_str = "[" + ",".join(str(x) for x in emb) + "]"
    import json
    await pg.execute(
        """INSERT INTO memories (id, tenant_id, user_id, memory_type, content, embedding,
                                 confidence, significance, source, valid_at, metadata,
                                 canonical_entity)
           VALUES ($1, 'miner_t', 'miner_u', $2, $3, $4::vector, 0.9, 0.7, 'direct', NOW(),
                   $5::jsonb, $6)""",
        uuid4(), mtype.value, content, emb_str, json.dumps(metadata or {}),
        content.split()[2] if "prefers" in content else None,
    )


@pytest.mark.asyncio
async def test_miner_detects_preference_pattern(miner_fixture):
    miner, pg, o = miner_fixture
    for c in ["prefers TypeScript over JavaScript",
              "prefers TypeScript for backend",
              "prefers TypeScript types"]:
        await _seed_memory(pg, o, c, MemoryType.SEMANTIC)
    new_skills = await miner.run("miner_t", "miner_u", days=7)
    assert len(new_skills) >= 1
    skill = new_skills[0]
    assert skill.memory_type == MemoryType.PROCEDURAL
    assert "TypeScript" in skill.content or "typescript" in skill.content.lower()


@pytest.mark.asyncio
async def test_miner_detects_workflow_keyword_pattern(miner_fixture):
    miner, pg, o = miner_fixture
    for content in [
        "completed React component refactor",
        "shipped React feature",
        "debugged React useEffect bug",
    ]:
        await _seed_memory(pg, o, content, MemoryType.EPISODIC,
                           metadata={"keywords": ["react"]})
    new_skills = await miner.run("miner_t", "miner_u", days=14)
    assert len(new_skills) >= 1
    assert any("react" in s.content.lower() for s in new_skills)


@pytest.mark.asyncio
async def test_miner_returns_empty_when_no_pattern(miner_fixture):
    miner, pg, o = miner_fixture
    await _seed_memory(pg, o, "lives in Berlin", MemoryType.SEMANTIC)
    new_skills = await miner.run("miner_t", "miner_u", days=7)
    assert new_skills == []


@pytest.mark.asyncio
async def test_miner_idempotent_across_runs(miner_fixture):
    miner, pg, o = miner_fixture
    for c in ["prefers Python for ML",
              "prefers Python over R",
              "prefers Python ecosystem"]:
        await _seed_memory(pg, o, c, MemoryType.SEMANTIC)
    first = await miner.run("miner_t", "miner_u", days=7)
    second = await miner.run("miner_t", "miner_u", days=7)
    assert len(first) >= 1
    assert second == []  # second run no new skills (already proposed)
