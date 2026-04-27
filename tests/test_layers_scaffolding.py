import os
import pytest
import pytest_asyncio
from datetime import datetime
from uuid import uuid4

from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.domain.types import Memory, MemoryType
from brainai_core.layers.l3_episodic import L3EpisodicStore
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore
from brainai_core.layers.l6_prospective import L6ProspectiveStore


DATABASE_URL = os.environ["DATABASE_URL"]
OPENROUTER_KEY = os.environ["OPENROUTER_API_KEY"]


def _mk_memory(memory_type: MemoryType, content: str, emb: list[float],
                tenant_id="test_t", user_id="test_u") -> Memory:
    return Memory(
        id=uuid4(), tenant_id=tenant_id, user_id=user_id,
        memory_type=memory_type, content=content, embedding=emb,
        confidence=0.9, significance=0.7, source="direct",
        created_at=datetime.utcnow(), valid_at=None, invalid_at=None,
        expired_at=None, updated_at=datetime.utcnow(),
        canonical_entity=None, entity_variants=[], metadata={},
        last_referenced=None, reference_count=0, is_active=True,
        source_l2_ids=[],
    )


@pytest_asyncio.fixture
async def stores():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=OPENROUTER_KEY)
    await pg.execute("DELETE FROM memories WHERE tenant_id = 'test_t'")
    yield {
        "l3": L3EpisodicStore(pg),
        "l4": L4SemanticStore(pg, o),
        "l5": L5SkillsStore(pg),
        "l6": L6ProspectiveStore(pg),
        "pg": pg,
        "o": o,
    }
    await pg.execute("DELETE FROM memories WHERE tenant_id = 'test_t'")
    await pg.close()
    await o.close()


@pytest.mark.asyncio
async def test_l3_insert_and_retrieve(stores):
    emb = await stores["o"].embed("met Sasha at MIPT in 2025")
    mem = _mk_memory(MemoryType.EPISODIC, "met Sasha at MIPT in 2025", emb)
    new_id = await stores["l3"].insert(mem)
    results = await stores["l3"].retrieve_by_vector(emb, "test_t", "test_u", k=5)
    assert len(results) == 1
    assert results[0].id == new_id


@pytest.mark.asyncio
async def test_l4_get_active_identity(stores):
    emb = await stores["o"].embed("name is Andrey")
    mem = _mk_memory(MemoryType.SEMANTIC, "name is Andrey", emb)
    object.__setattr__(mem, "metadata", {"fact_type": "identity"})
    await stores["l4"].insert(mem)
    ids = await stores["l4"].get_active_identity("test_t", "test_u")
    assert len(ids) == 1
    assert ids[0].content == "name is Andrey"


@pytest.mark.asyncio
async def test_l4_entity_normalize_stub(stores):
    canonical, variants = await stores["l4"].entity_normalize(
        "works at Alles", "test_t", "test_u"
    )
    # Phase 2 stub returns first significant token + that token in variants
    assert isinstance(canonical, str)
    assert canonical in variants


@pytest.mark.asyncio
async def test_l5_skill_miner_returns_empty_in_phase2(stores):
    skills = await stores["l5"].skill_miner_run("test_t", "test_u")
    assert skills == []


@pytest.mark.asyncio
async def test_l6_evaluate_triggers_returns_empty_in_phase2(stores):
    triggers = await stores["l6"].evaluate_triggers("test_t", "test_u", datetime.utcnow())
    assert triggers == []


@pytest.mark.asyncio
async def test_l4_find_by_canonical_entity(stores):
    emb = await stores["o"].embed("works at Alles as CTO")
    mem = _mk_memory(MemoryType.SEMANTIC, "works at Alles as CTO", emb)
    object.__setattr__(mem, "canonical_entity", "Alles")
    object.__setattr__(mem, "entity_variants", ["Alles", "Алес", "Alles Inc"])
    await stores["l4"].insert(mem)
    found = await stores["l4"].find_by_canonical_entity("Alles", "test_t", "test_u")
    assert len(found) == 1


@pytest.mark.asyncio
async def test_soft_delete(stores):
    emb = await stores["o"].embed("episodic event")
    mem = _mk_memory(MemoryType.EPISODIC, "episodic event", emb)
    new_id = await stores["l3"].insert(mem)
    await stores["l3"].soft_delete(new_id, "test_t")
    results = await stores["l3"].retrieve_by_vector(emb, "test_t", "test_u", k=5)
    assert len(results) == 0  # is_active=false filters out


@pytest.mark.asyncio
async def test_l3_l6_insert_with_client_id(monkeypatch):
    """Each layer's insert() must accept client_id and round-trip it to the DB."""
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=OPENROUTER_KEY)
    emb = await o.embed("x")

    # No FK constraint on memories.tenant_id (verified in
    # db/migrate_v02_add_tenancy.sql) — column is plain TEXT with DEFAULT,
    # so no tenants row insert is needed.
    await pg.execute("DELETE FROM memories WHERE tenant_id='cid_t'")

    cases = [
        (L3EpisodicStore(pg), MemoryType.EPISODIC, "cid:l3"),
        (L4SemanticStore(pg, o), MemoryType.SEMANTIC, "cid:l4"),
        (L5SkillsStore(pg), MemoryType.PROCEDURAL, "cid:l5"),
        (L6ProspectiveStore(pg), MemoryType.PROSPECTIVE, "cid:l6"),
    ]
    for store, mtype, cid in cases:
        m = Memory(
            id=uuid4(), tenant_id="cid_t", user_id="u1",
            memory_type=mtype, content="x", embedding=emb,
            confidence=0.9, significance=0.5, source="direct",
            created_at=datetime.utcnow(), valid_at=None, invalid_at=None,
            expired_at=None, updated_at=datetime.utcnow(),
            canonical_entity=None, entity_variants=[], metadata={},
            last_referenced=None, reference_count=0, is_active=True,
            source_l2_ids=[],
        )
        new_id = await store.insert(m, client_id=cid)
        row = await pg.fetchrow(
            "SELECT client_id, memory_type FROM memories WHERE id=$1", new_id,
        )
        assert row["client_id"] == cid
        assert row["memory_type"] == mtype.value

    await pg.execute("DELETE FROM memories WHERE tenant_id='cid_t'")
    await pg.close()
    await o.close()
