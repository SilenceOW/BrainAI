"""Business simulation: EdTech AI tutor pilot (use case #1 from vision).

Симулирует жизнь студента 11 класса Ивана, который готовится к ЕГЭ
по матану с AI-репетитором. 3 урока за 12 виртуальных дней.

Что демонстрирует:
- Phase 2.5 (bulk import): онбординговый профиль студента (preloaded knowledge)
- Phase 2 (chat ingest): экстракция фактов из диалогов через L2 buffer
- Phase 3 (consolidation): автопромоция L2 → L3-L6 long-term memory
- Phase 2 (recall): AI вспоминает прогресс на третьем уроке без подсказки

Запуск:
    cd code && uv run python scripts/sim_edtech_pilot.py

Стоимость: ~$0.20-0.30 (real OpenRouter calls — extractor + classifier + recall).
Длительность: ~60-90 секунд.

Output: markdown-стилизованный отчёт с цитатами из памяти на каждом этапе.
"""

# ── DEV-ONLY GATE ──────────────────────────────────────────────────────────────
# WARNING: This script calls ExtractorService / ConsolidatorService / RetrieverService
# directly, bypassing the REST API. This violates the production contract — see
# docs/superpowers/specs/2026-05-16-brainai-v04-architecture-overhaul.md §13 and
# the user's feedback_business_tests_api_only.md memory.
#
# For valid pilot runs, use scripts/sim_edtech_pilot_e2e.py instead.
#
# This file is retained for fast iteration on extractor internals during development.
# DO NOT use for benchmarks, demo, or correctness claims.

import sys
import warnings

warnings.warn(
    "sim_edtech_pilot.py bypasses REST — use sim_edtech_pilot_e2e.py for real runs",
    DeprecationWarning,
    stacklevel=2,
)

if "--dev-only" not in sys.argv:
    print(
        "ERROR: pass --dev-only flag to acknowledge this is not a production path",
        file=sys.stderr,
    )
    sys.exit(2)
# ── END DEV-ONLY GATE ──────────────────────────────────────────────────────────

import asyncio
import os
from datetime import datetime, timedelta
from uuid import uuid4

from dotenv import load_dotenv

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import (
    ChatTurn, L2Candidate, Memory, MemoryType, Message, RetrieveRequest,
)
from brainai_core.layers.l2_short_term import L2ShortTermBuffer
from brainai_core.layers.l3_episodic import L3EpisodicStore
from brainai_core.layers.l4_semantic import L4SemanticStore
from brainai_core.layers.l5_skills import L5SkillsStore
from brainai_core.layers.l6_prospective import L6ProspectiveStore
from brainai_core.services.consolidation.classifier import ActionClassifier
from brainai_core.services.consolidation.clustering import ClusteringService
from brainai_core.services.consolidation.dispatcher import ActionDispatcher
from brainai_core.services.consolidation.entity import EntityNormalizer
from brainai_core.services.consolidation.negation_regex import NegationCascadeRouter
from brainai_core.services.consolidation.skill_miner import SkillMiner
from brainai_core.services.consolidation.skip_rule import ExpandedSkipRule
from brainai_core.services.consolidation.skip_verify import SkipVerifyGate
from brainai_core.services.consolidator import ConsolidatorService
from brainai_core.services.extractor import ExtractorService
from brainai_core.services.layer_router import LayerRouter
from brainai_core.services.rerank import DeepSeekReranker
from brainai_core.services.retriever import RetrieverService

load_dotenv()

TENANT = "edtech_pilot"
USER = "ivan_petrov"


def hr(title: str = "") -> None:
    """Markdown-style horizontal rule with optional title."""
    if title:
        print(f"\n## {title}\n")
    else:
        print("\n---\n")


def step(label: str) -> None:
    print(f"\n### {label}\n")


async def main() -> None:
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    o = OpenRouterAdapter(api_key=os.environ["OPENROUTER_API_KEY"])

    # Build full stack
    l2 = L2ShortTermBuffer(pg, o)
    l3 = L3EpisodicStore(pg)
    l4 = L4SemanticStore(pg, o)
    l5 = L5SkillsStore(pg)
    l6 = L6ProspectiveStore(pg)
    norm = EntityNormalizer(o)
    layer_router = LayerRouter(l3=l3, l4=l4, l5=l5, l6=l6)

    extractor = ExtractorService(o, l2, l4)

    classifier = ActionClassifier(
        openrouter=o,
        skip_rule=ExpandedSkipRule(),
        skip_verify=SkipVerifyGate(o),
        negation_router=NegationCascadeRouter(),
    )
    consolidator = ConsolidatorService(
        l2=l2,
        clusterer=ClusteringService(),
        classifier=classifier,
        dispatcher=ActionDispatcher(layer_router, pg, o, norm),
        skill_miner=SkillMiner(l3, l4, l5, o),
        db=pg, embedder=o,
    )

    reranker = DeepSeekReranker(o)
    retriever = RetrieverService(l2, l3, l4, l5, l6, reranker, o, pg)

    try:
        # ── CLEAN ──────────────────────────────────────────────────────
        for table in ("memory_edges", "memories", "l2_buffer", "consolidation_runs"):
            await pg.execute(f"DELETE FROM {table} WHERE tenant_id=$1", TENANT)

        print("# BrainAI EdTech Pilot Simulation")
        print()
        print("**Use case:** AI-репетитор по матану (vision use case #1)")
        print(f"**Студент:** Иван Петров, 11 класс — готовится к ЕГЭ профильному")
        print(f"**Цель:** МФТИ ФИВТ")
        print(f"**Симулируем:** 3 урока за 12 виртуальных дней")

        # ── PHASE 2.5: BULK IMPORT (онбординг) ─────────────────────────
        hr("День 0 — Онбординг (Phase 2.5 bulk-import)")
        print("Студент проходит регистрацию, заполняет анкету. EdTech клиент")
        print("вызывает `POST /v1/memories` (bulk import) чтобы заранее загрузить")
        print("профиль в долговременную память — без необходимости проходить через")
        print("чат и consolidation.")
        print()

        onboarding_facts = [
            ("11 класс, физмат лицей, школа №2007", MemoryType.SEMANTIC,
             "school", "lyceum_2007"),
            ("Готовится к ЕГЭ по математике, профильный уровень",
             MemoryType.SEMANTIC, "exam_prep", "ege_math_profile"),
            ("Цель: поступить в МФТИ на ФИВТ в 2026 году",
             MemoryType.PROSPECTIVE, "goal", "mfti_fivt"),
            ("Любит видеоигры (Minecraft, шахматы) — использовать аналогии",
             MemoryType.PROCEDURAL, "teaching_hint", "gamification"),
        ]

        for content, mtype, fact_type, client_id in onboarding_facts:
            embedding = await o.embed(content)
            mem = Memory(
                id=uuid4(), tenant_id=TENANT, user_id=USER,
                memory_type=mtype, content=content, embedding=embedding,
                confidence=0.95, significance=0.85, source="direct",
                created_at=datetime.utcnow(), valid_at=datetime.utcnow(),
                invalid_at=None, expired_at=None, updated_at=datetime.utcnow(),
                canonical_entity=None, entity_variants=[],
                metadata={"fact_type": fact_type, "source": "onboarding_form"},
                last_referenced=None, reference_count=0, is_active=True,
                source_l2_ids=[],
            )
            store = layer_router.route(mtype)
            await store.insert(mem, client_id=f"onboarding:{client_id}")
            print(f"- Загружено в **{mtype.value.upper()}**: «{content}»")

        # Verify bulk import
        rows = await pg.fetch(
            "SELECT memory_type, content FROM memories "
            "WHERE tenant_id=$1 AND user_id=$2 ORDER BY memory_type",
            TENANT, USER,
        )
        print(f"\n→ В долговременной памяти: **{len(rows)} фактов** (4 разных типов).")

        # ── УРОК 1: ПРОИЗВОДНЫЕ ────────────────────────────────────────
        hr("День 1 — Урок 1: Введение в производные (Phase 2 chat ingest)")
        print("Иван заходит впервые. Без памяти AI бы спросил «здравствуйте,")
        print("давайте начнём». С памятью — сразу контекст: ЕГЭ, профиль, ФИВТ.")
        print()

        lesson1_dialogue = [
            ("Привет, я Иван, давай начнём заниматься производными",
             "Привет, Иван. Готовимся к ЕГЭ профильному, цель ФИВТ — "
             "производные на ЕГЭ дают почти каждый год. Начнём с определения."),
            ("Эта формула f'(x) = lim (f(x+h)-f(x))/h меня пугает, "
             "не понимаю как такое вообще считать",
             "Это нормально, многие 11-классники тут спотыкаются. Давай так: "
             "представь Minecraft — производная это скорость, с которой меняется "
             "координата. Я объясню через примеры."),
            ("Хорошо, попробую. Я плохо понимаю предел отношения, "
             "лучше когда есть конкретные числа",
             "Понял твой стиль. Беру конкретный пример: f(x)=x^2, считаем f'(2). "
             "Подставляем 2+h, разворачиваем, упрощаем."),
            ("Ага, вот так понятнее. Решил 5 примеров — все правильно. "
             "Завтра попробую задачи из ФИПИ",
             "Отлично. Сохраняю прогресс: производная как предел освоена через "
             "численные примеры. Завтра ФИПИ, потом — таблица производных."),
        ]

        recent_msgs: list[Message] = []
        for i, (user_msg, ai_msg) in enumerate(lesson1_dialogue, 1):
            print(f"**Сообщение {i}:**")
            print(f"- Иван: «{user_msg}»")
            print(f"- AI: «{ai_msg}»")
            print()

            turn = ChatTurn(
                user_id=USER, chat_id="lesson_1",
                user_message=user_msg, assistant_response=ai_msg,
                recent_messages=recent_msgs.copy(),
                references_date=datetime.utcnow() - timedelta(days=11),
            )
            ids = await extractor.extract(turn, TENANT)
            print(f"  → Extractor выделил **{len(ids)} кандидата(ов)** в L2.\n")

            recent_msgs.append(Message(role="user", content=user_msg))
            recent_msgs.append(Message(role="assistant", content=ai_msg))

        row = await pg.fetchrow(
            "SELECT COUNT(*) AS c FROM l2_buffer WHERE tenant_id=$1 AND user_id=$2 "
            "AND status='pending'", TENANT, USER,
        )
        l2_count = row["c"] if row else 0
        print(f"→ В **L2 buffer** (короткая память): **{l2_count} pending кандидатов** "
              "после урока 1.")

        # Show what's in L2
        l2_rows = await pg.fetch(
            "SELECT candidate_type, content, current_confidence FROM l2_buffer "
            "WHERE tenant_id=$1 AND user_id=$2 ORDER BY created_at",
            TENANT, USER,
        )
        print("\n**Что попало в L2:**")
        for r in l2_rows:
            print(f"- [{r['candidate_type']}] (conf {r['current_confidence']:.2f}) "
                  f"{r['content']}")

        # ── DAY 2 ATTEMPT — БЕЗ CONSOLIDATION ──────────────────────────
        hr("День 2 — Иван возвращается. Память L2, но recall ИХ ПОКА не видит")
        print("**Архитектурное решение Phase 3 (см. vision):** L2 не входит")
        print("в retrieval pool до Phase 4. Без consolidation новые факты")
        print("не попадают в ответы AI. Это by-design — L2 содержит сырьё с")
        print("противоречиями и дублями, лить в recall нельзя.")
        print()

        before = await retriever.retrieve(RetrieveRequest(
            tenant_id=TENANT, user_id=USER,
            query="что Иван уже изучил по производным?",
            k=5,
        ))
        print(f"**Recall ДО consolidation** ({len(before.memories)} результата):")
        for m in before.memories[:5]:
            print(f"- [{m.memory_type.value}] «{m.content}»")
        print()
        print("→ Видны только онбординг-факты. Прогресс урока 1 не доступен.")

        # ── PHASE 3 MAGIC ──────────────────────────────────────────────
        hr("Триггер консолидации (Phase 3 — 4-stage classifier)")
        print("Phase 3 запускается через 3 пути: threshold (≥50 pending),")
        print("nightly cron (≥10 pending), или manual. У нас manual.")
        print()
        print("ConsolidatorService:")
        print("1. Кластеризация L2 (cosine ≥ 0.85)")
        print("2. Для каждого кластера: ExpandedSkipRule → SkipVerifyGate (Haiku)")
        print("   → NegationCascadeRouter → 4-action LLM (Haiku/Sonnet)")
        print("3. Dispatcher: REINFORCE/ADD/UPDATE/RETRACT в L3-L6")
        print()

        result = await consolidator.run(TENANT, USER)
        print(f"**Run id:** `{result.run_id}`")
        print(f"**Status:** `{result.status}`  | **Items classified:** {result.items_classified}")
        print(f"**Cost:** `${result.cost_usd:.4f}` | **Duration:** "
              f"`{(result.ended_at - result.started_at).total_seconds():.2f}s`")
        print()
        print(f"**Действия:**")
        print(f"- ADD:       {result.counts.add}")
        print(f"- UPDATE:    {result.counts.update}")
        print(f"- REINFORCE: {result.counts.reinforce}")
        print(f"- DELETE:    {result.counts.delete}  (RETRACT мapped)")
        print(f"- SKIP:      {result.counts.skip}")
        print(f"- failed:    {result.counts.failed}")
        print(f"- skills_proposed (SkillMiner): {result.skills_proposed}")

        new_mem_rows = await pg.fetch(
            "SELECT memory_type, content FROM memories "
            "WHERE tenant_id=$1 AND user_id=$2 AND source='inferred' "
            "ORDER BY created_at",
            TENANT, USER,
        )
        if new_mem_rows:
            print("\n**Что Phase 3 добавил в долговременную память (source='inferred'):**")
            for r in new_mem_rows:
                print(f"- [{r['memory_type']}] «{r['content']}»")
        else:
            print("\n→ Phase 3 не добавил новых long-term memories — "
                  "видимо, всё попало в SKIP (короткие сообщения / hedged).")

        # ── УРОК 2: AI ВСПОМИНАЕТ ───────────────────────────────────────
        hr("День 12 — Урок 2: AI начинает с контекста (Phase 2 recall)")
        print("Иван возвращается через 11 дней. Open chat, без preamble.")
        print("AI запрашивает recall — что мы знаем про этого студента?")
        print()

        recall_queries = [
            "Иван хочет повторить производные — что он уже учил и где буксовал?",
            "Какие у Ивана цели и стиль обучения?",
            "Какие конкретно темы Иван прошёл успешно?",
        ]

        for q in recall_queries:
            step(f"Recall query: «{q}»")
            res = await retriever.retrieve(RetrieveRequest(
                tenant_id=TENANT, user_id=USER, query=q, k=5,
            ))
            print(f"({len(res.memories)} hits, "
                  f"${res.cost_usd:.4f}, {res.latency_ms:.0f}ms)")
            for m in res.memories[:5]:
                print(f"- [{m.memory_type.value}] «{m.content}» "
                      f"(conf {m.confidence:.2f}, "
                      f"{'inferred' if m.source == 'inferred' else 'direct'})")

        # ── BUSINESS METRICS ────────────────────────────────────────────
        hr("Pilot economics — что это значит для биллинга")

        # Total memories after pilot
        async def _count(q: str) -> int:
            r = await pg.fetchrow(q, TENANT, USER)
            return r["c"] if r else 0

        total_memories = await _count(
            "SELECT COUNT(*) AS c FROM memories WHERE tenant_id=$1 AND user_id=$2 "
            "AND is_active"
        )
        consolidated = await _count(
            "SELECT COUNT(*) AS c FROM l2_buffer WHERE tenant_id=$1 AND user_id=$2 "
            "AND status='consolidated'"
        )
        discarded = await _count(
            "SELECT COUNT(*) AS c FROM l2_buffer WHERE tenant_id=$1 AND user_id=$2 "
            "AND status='discarded'"
        )

        print(f"- **Долговременных фактов о студенте:** {total_memories}")
        print(f"- **L2 кандидатов consolidated → L3-L6:** {consolidated}")
        print(f"- **L2 кандидатов discarded (SKIP):** {discarded}")
        print(f"- **Cost одного consolidation run:** ${result.cost_usd:.4f}")
        print()
        print("**Pricing implication (по vision metrics):**")
        print(f"- Студент учится ~50 уроков/мес → ~5-10 consolidation runs/mes")
        print(f"- Cost памяти на студента/мес: ~${result.cost_usd * 8:.2f}")
        print(f"- Target из vision: ≤ $0.50/мес — **{'within' if result.cost_usd * 8 <= 0.50 else 'OVER'} budget**")

    finally:
        # Cleanup is OPTIONAL — comment out if you want to inspect via psql
        for table in ("memory_edges", "memories", "l2_buffer", "consolidation_runs"):
            await pg.execute(f"DELETE FROM {table} WHERE tenant_id=$1", TENANT)
        await pg.close()
        await o.close()

        hr()
        print("**Pilot simulation complete.** Cleanup done.")
        print("Чтобы инспектировать данные после прогона, закомментируй блок")
        print("`finally` cleanup в скрипте.")


if __name__ == "__main__":
    asyncio.run(main())
