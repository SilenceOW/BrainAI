"""Smoke test для всех 6 memory sub-types — write + recall через services.

Проверяет что каждый из 6 типов:
1. Insert через LayerRouter → правильный физический слой (L3/L4/L5/L6)
2. Recall возвращает его при targeted query
3. БД хранит его в memories table

Запуск: cd code && uv run python scripts/sim_memory_types_smoke.py
Стоимость: ~$0.001 (только embeddings + 1 rerank)
"""

import asyncio
import os
from datetime import datetime
from uuid import uuid4

from dotenv import load_dotenv

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import Memory, MemoryType, RetrieveRequest
from brainai_core.layers.l2_short_term import L2ShortTermBuffer
from brainai_core.layers.l3_episodic import L3EpisodicStore
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore
from brainai_core.layers.l6_prospective import L6ProspectiveStore
from brainai_core.services.layer_router import LayerRouter
from brainai_core.services.rerank import DeepSeekReranker
from brainai_core.services.retriever import RetrieverService

load_dotenv()

TENANT = "memtypes_smoke"
USER = "smoke_user"

CASES = [
    (MemoryType.EPISODIC,    "L3",
     "Прошёл собеседование в Я.Алгоритм 12 марта 2026"),
    (MemoryType.SEMANTIC,    "L4",
     "Работает CTO в стартапе Алес"),
    (MemoryType.PROCEDURAL,  "L5",
     "При дебаге Postgres первым делом смотрит pg_stat_activity"),
    (MemoryType.STRATEGY,    "L5",
     "Предпочитает Python для ML и TypeScript для фронта"),
    (MemoryType.GUARDRAIL,   "L5",
     "Никогда не пушит в main без тестов"),
    (MemoryType.PROSPECTIVE, "L6",
     "Хочет открыть собственный edtech-стартап в 2027"),
]


async def main() -> int:
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    o = OpenRouterAdapter(api_key=os.environ["OPENROUTER_API_KEY"])

    l2 = L2ShortTermBuffer(pg, o)
    l3 = L3EpisodicStore(pg)
    l4 = L4SemanticStore(pg, o)
    l5 = L5SkillsStore(pg)
    l6 = L6ProspectiveStore(pg)
    layer_router = LayerRouter(l3=l3, l4=l4, l5=l5, l6=l6)
    reranker = DeepSeekReranker(o)
    retriever = RetrieverService(l2, l3, l4, l5, l6, reranker, o, pg)

    failures = 0
    try:
        for table in ("memory_edges", "memories", "l2_buffer",
                      "consolidation_runs"):
            await pg.execute(f"DELETE FROM {table} WHERE tenant_id=$1", TENANT)

        print("# Memory Types — Smoke Test\n")
        print(f"**Tenant:** {TENANT} | **User:** {USER}\n")

        # ── 1. INSERT через LayerRouter ──────────────────────────────
        print("## 1. INSERT через LayerRouter\n")
        for mt, layer_label, content in CASES:
            emb = await o.embed(content)
            mem = Memory(
                id=uuid4(), tenant_id=TENANT, user_id=USER,
                memory_type=mt, content=content, embedding=emb,
                confidence=0.9, significance=0.7, source="direct",
                created_at=datetime.utcnow(), valid_at=datetime.utcnow(),
                invalid_at=None, expired_at=None, updated_at=datetime.utcnow(),
                canonical_entity=None, entity_variants=[], metadata={},
                last_referenced=None, reference_count=0, is_active=True,
                source_l2_ids=[],
            )
            store = layer_router.route(mt)
            try:
                await store.insert(mem)
                print(f"  OK   [{mt.value:11s}] -> {layer_label} "
                      f"({type(store).__name__})")
            except Exception as e:
                print(f"  FAIL [{mt.value}] insert error: {e}")
                failures += 1

        # ── 2. RECALL filtered by memory_type ────────────────────────
        print("\n## 2. RECALL filter по каждому типу\n")
        for mt, layer_label, content in CASES:
            try:
                res = await retriever.retrieve(RetrieveRequest(
                    tenant_id=TENANT, user_id=USER, query=content, k=3,
                    memory_types=[mt],
                ))
                hits = res.memories
                same_type = [m for m in hits if m.memory_type == mt]
                if same_type:
                    print(f"  OK   [{mt.value:11s}] {len(hits)} hits, "
                          f"top conf={same_type[0].confidence:.2f}")
                else:
                    print(f"  FAIL [{mt.value}] 0 hits matching filter")
                    failures += 1
            except Exception as e:
                print(f"  FAIL [{mt.value}] recall error: {e}")
                failures += 1

        # ── 3. DB layout ─────────────────────────────────────────────
        print("\n## 3. DB layout — что в memories table\n")
        rows = await pg.fetch(
            "SELECT memory_type, COUNT(*) AS c FROM memories "
            "WHERE tenant_id=$1 GROUP BY memory_type ORDER BY memory_type",
            TENANT,
        )
        seen = {r["memory_type"]: r["c"] for r in rows}
        for mt, layer_label, _ in CASES:
            n = seen.get(mt.value, 0)
            ok = "OK  " if n == 1 else "FAIL"
            print(f"  {ok} {mt.value:11s} {layer_label:3s} -> {n} row(s)")
            if n != 1:
                failures += 1

        # ── 4. Recall без фильтра — все 6 типов в одном ответе ───────
        print("\n## 4. Recall без фильтра (k=10) — все типы в pool'е\n")
        res = await retriever.retrieve(RetrieveRequest(
            tenant_id=TENANT, user_id=USER,
            query="расскажи всё что знаешь обо мне", k=10,
        ))
        types_seen = sorted({m.memory_type.value for m in res.memories})
        all_types = sorted(mt.value for mt, _, _ in CASES)
        for t in all_types:
            ok = "OK  " if t in types_seen else "FAIL"
            print(f"  {ok} {t}")
            if t not in types_seen:
                failures += 1

        # ── summary ───────────────────────────────────────────────────
        print("\n---\n")
        if failures == 0:
            print("**RESULT: все 6 sub-types работают** "
                  "(insert + filter recall + DB persistence + retrieval pool)")
        else:
            print(f"**RESULT: {failures} проблем(ы)** — см. FAIL метки выше")

        return 0 if failures == 0 else 1
    finally:
        for table in ("memory_edges", "memories", "l2_buffer",
                      "consolidation_runs"):
            await pg.execute(f"DELETE FROM {table} WHERE tenant_id=$1", TENANT)
        await pg.close()
        await o.close()


if __name__ == "__main__":
    import sys
    sys.exit(asyncio.run(main()))
