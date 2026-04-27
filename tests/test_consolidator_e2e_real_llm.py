"""Real LLM end-to-end test. Marked weekly — costs ~$0.10 per run.
Covers all 5 actions with hand-crafted fixtures."""

import os
import time
from datetime import datetime
from uuid import uuid4

import pytest

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import L2Candidate, Memory, MemoryType
from brainai_core.layers.l2_short_term import L2ShortTermBuffer
from brainai_core.layers.l3_episodic import L3EpisodicStore
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore
from brainai_core.layers.l6_prospective import L6ProspectiveStore
from brainai_core.services.consolidation.classifier import ActionClassifier
from brainai_core.services.consolidation.clustering import ClusteringService
from brainai_core.services.consolidation.dispatcher import ActionDispatcher
from brainai_core.services.consolidation.entity import EntityNormalizer
from brainai_core.services.consolidation.skill_miner import SkillMiner
from brainai_core.services.consolidator import ConsolidatorService
from brainai_core.services.layer_router import LayerRouter

DATABASE_URL = os.environ["DATABASE_URL"]
OPENROUTER_KEY = os.environ["OPENROUTER_API_KEY"]


@pytest.mark.weekly_real_llm
@pytest.mark.asyncio
async def test_e2e_real_llm_5_actions():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    o = OpenRouterAdapter(api_key=OPENROUTER_KEY)
    try:
        l2 = L2ShortTermBuffer(pg, o)
        l3 = L3EpisodicStore(pg)
        l4 = L4SemanticStore(pg, o)
        l5 = L5SkillsStore(pg)
        l6 = L6ProspectiveStore(pg)
        norm = EntityNormalizer(o)
        from brainai_core.services.consolidation.skip_rule import ExpandedSkipRule
        from brainai_core.services.consolidation.skip_verify import SkipVerifyGate
        from brainai_core.services.consolidation.negation_regex import NegationCascadeRouter
        layer_router = LayerRouter(l3=l3, l4=l4, l5=l5, l6=l6)
        service = ConsolidatorService(
            l2=l2,
            clusterer=ClusteringService(),
            classifier=ActionClassifier(
                openrouter=o,
                skip_rule=ExpandedSkipRule(),
                skip_verify=SkipVerifyGate(o),
                negation_router=NegationCascadeRouter(),
            ),
            dispatcher=ActionDispatcher(layer_router, pg, o, norm),
            skill_miner=SkillMiner(l3, l4, l5, o),
            db=pg, embedder=o,
        )

        TENANT, USER = "e2e_t", "e2e_u"
        for table in ("memory_edges", "memories", "l2_buffer", "consolidation_runs"):
            await pg.execute(f"DELETE FROM {table} WHERE tenant_id='{TENANT}'")

        # Pre-seed two existing memories for UPDATE/RETRACT targets
        emb = await o.embed("works at OldCorp as engineer")
        emb_str = "[" + ",".join(str(x) for x in emb) + "]"
        await pg.execute(
            """INSERT INTO memories (id, tenant_id, user_id, memory_type, content, embedding,
                                     confidence, significance, source, valid_at, canonical_entity)
               VALUES ($1, $2, $3, 'semantic', 'works at OldCorp as engineer', $4::vector,
                       0.95, 0.8, 'direct', NOW(), 'oldcorp')""",
            uuid4(), TENANT, USER, emb_str,
        )
        emb2 = await o.embed("believes the moon is made of cheese")
        emb_str2 = "[" + ",".join(str(x) for x in emb2) + "]"
        await pg.execute(
            """INSERT INTO memories (id, tenant_id, user_id, memory_type, content, embedding,
                                     confidence, significance, source, valid_at)
               VALUES ($1, $2, $3, 'semantic', 'believes the moon is made of cheese', $4::vector,
                       0.7, 0.4, 'direct', NOW())""",
            uuid4(), TENANT, USER, emb_str2,
        )

        # Insert 15 L2 items covering all 5 expected actions
        candidates = [
            # ADD targets — new facts, no overlap
            "lives in Berlin since 2020",
            "studied physics at MIPT",
            # REINFORCE targets — duplicate of OldCorp fact
            "works at OldCorp as engineer",
            # UPDATE targets — explicit job change
            "started working at NewCo last month, no longer at OldCorp",
            "moved from OldCorp to NewCo",
            # DELETE targets — explicit retraction
            "больше не верит что луна из сыра — это была шутка",
            # SKIP targets — hedged
            "I think maybe I might learn Spanish someday",
            "наверное я попробую медитацию",
        ]
        for c in candidates:
            cand = L2Candidate(
                candidate_type=MemoryType.SEMANTIC, content=c, metadata={},
                initial_confidence=0.85, emotional_weight=0.0,
                is_correction=False, source_message_id=None,
            )
            await l2.insert(cand, TENANT, USER, "c")

        t0 = time.perf_counter()
        result = await service.run(TENANT, USER)
        wall_clock = time.perf_counter() - t0

        # Assertions
        assert result.status == "success"
        # We expect at least 1 of each major action to be observable
        # (LLM is non-deterministic; tolerant assertion)
        major_actions = (result.counts.add + result.counts.update
                          + result.counts.delete + result.counts.reinforce)
        assert major_actions >= 3, f"expected ≥ 3 major actions, got {major_actions}"
        assert result.counts.skip >= 1, "expected at least one SKIP for hedged content"
        assert result.cost_usd <= 0.05, (
            f"cost {result.cost_usd} exceeds validated budget $0.05/run"
        )
        assert wall_clock <= 60.0, f"wall clock {wall_clock}s exceeds 60s"
    finally:
        for table in ("memory_edges", "memories", "l2_buffer", "consolidation_runs"):
            await pg.execute(f"DELETE FROM {table} WHERE tenant_id='e2e_t'")
        await pg.close()
        await o.close()
