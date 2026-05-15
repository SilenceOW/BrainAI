"""Seed BrainAI Postgres with demo data for 3 Control Panel archetypes.

Tenants:
  - alles-edtech / neznaika-tutor-v1 / masha-volkova  (EdTech, RU)
  - meridian-cg / meridian-ai-assistant / james-whitfield  (Corporate, EN)
  - aura-labs / aura-companion / ellie-martinez  (Companion, EN)

Usage:
    cd code && uv run python scripts/seed_demo_data.py
    cd code && uv run python scripts/seed_demo_data.py --clear  # teardown

Idempotent: safe to run multiple times (upsert on id).
"""

import argparse
import asyncio
import os
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from dotenv import load_dotenv

from brainai_core.adapters.postgres import PostgresAdapter

load_dotenv()

# Fake 1536-dim embedding — saves cost, sufficient for demo (no semantic search needed)
ZERO_EMBEDDING: list[float] = [0.0] * 1536
# Pre-serialized string form for pgvector (asyncpg requires $x::vector with string input)
ZERO_EMBEDDING_STR: str = "[" + ",".join(["0.0"] * 1536) + "]"

# All 3 demo archetype users share a single tenant so the Control Panel's
# BRAINAI_API_TOKEN (bound to demo-control-panel) can query all of them.
# The per-archetype org concepts (alles-edtech, meridian-cg, aura-labs) are
# represented via user_id only; the org-switcher UI in the panel reads the
# user_id, not the tenant.
TENANT_MAP: dict[str, str] = {
    "masha-volkova": "demo-control-panel",
    "james-whitfield": "demo-control-panel",
    "ellie-martinez": "demo-control-panel",
}


def ts(iso: str) -> datetime:
    """Parse ISO 8601 string to timezone-aware datetime."""
    return datetime.fromisoformat(iso).replace(tzinfo=timezone.utc)


async def upsert_memory(pool: Any, mem: dict) -> None:
    """Insert memory row; on conflict (id) do nothing (idempotent)."""
    import json
    tenant_id = TENANT_MAP.get(mem["user_id"], "default")
    async with pool.acquire() as con:
        await con.execute(
            """
            INSERT INTO memories (
                id, user_id, tenant_id, memory_type, content, embedding,
                confidence, significance, source,
                created_at, valid_at, invalid_at, expired_at, updated_at,
                canonical_entity, entity_variants, metadata,
                last_referenced, reference_count, is_active, source_l2_ids
            ) VALUES (
                $1,$2,$3,$4,$5,$6::vector,
                $7,$8,$9,
                $10,$11,$12,$13,$14,
                $15,$16,$17::jsonb,
                $18,$19,$20,$21
            )
            ON CONFLICT (id) DO NOTHING
            """,
            UUID(mem["id"]),
            mem["user_id"],
            tenant_id,
            mem["memory_type"],
            mem["content"],
            ZERO_EMBEDDING_STR,
            mem.get("confidence", 0.9),
            mem.get("significance", 0.5),
            mem.get("source", "inferred"),
            ts(mem.get("created_at", mem.get("valid_at", "2025-09-15T00:00:00Z"))),
            ts(mem["valid_at"]) if mem.get("valid_at") else None,
            ts(mem["invalid_at"]) if mem.get("invalid_at") else None,
            None,  # expired_at
            ts(mem.get("valid_at", "2025-09-15T00:00:00Z")),
            mem.get("canonical_entity"),
            mem.get("entity_variants", []),
            json.dumps(mem.get("metadata", {})),
            None,  # last_referenced
            0,
            mem.get("invalid_at") is None,  # is_active
            [],
        )


async def upsert_edge(pool: Any, edge: dict) -> None:
    """Insert memory_edge row; on conflict do nothing."""
    # Determine tenant_id from the from_id memory's user_id by checking all memories
    tenant_id = "default"
    for user_id, memories, _ in ALL_MEMORIES:
        for m in memories:
            if m["id"] == edge["from_id"]:
                tenant_id = TENANT_MAP.get(user_id, "default")
                break

    async with pool.acquire() as con:
        await con.execute(
            """
            INSERT INTO memory_edges (from_id, to_id, edge_type, weight, created_at, tenant_id)
            VALUES ($1, $2, $3, $4, NOW(), $5)
            ON CONFLICT (from_id, to_id, edge_type) DO NOTHING
            """,
            UUID(edge["from_id"]),
            UUID(edge["to_id"]),
            edge["edge_type"],
            edge.get("weight", 1.0),
            tenant_id,
        )


# ─────────────────────────────────────────────
# ARCHETYPE 1: EdTech — Alles / masha-volkova
# ─────────────────────────────────────────────

EDTECH_MEMORIES: list[dict] = [
    # L3 Episodic
    {
        "id": "11111111-0001-0001-0001-000000000001",
        "user_id": "masha-volkova",
        "memory_type": "episodic",
        "content": "15 сентября 2025 года Маша начала первое занятие. Назвала свою цель — ОГЭ по математике. Волновалась, спрашивала 'а ты запомнишь меня?'. Уровень тревожности высокий.",
        "confidence": 0.97,
        "significance": 0.85,
        "valid_at": "2025-09-15T18:30:00Z",
        "canonical_entity": "онбординг",
        "metadata": {"emotional_weight": 0.7, "participants": ["masha", "ai-tutor"]},
    },
    {
        "id": "11111111-0001-0001-0001-000000000002",
        "user_id": "masha-volkova",
        "memory_type": "episodic",
        "content": "15 октября 2025. Пробный ОГЭ: 19 из 32. Маша расстроилась из-за задач на геометрию. Сказала 'я никогда не пойму геометрию'. Занятие завершила через 35 минут.",
        "confidence": 0.99,
        "significance": 0.9,
        "valid_at": "2025-10-15T19:15:00Z",
        "canonical_entity": "пробный ОГЭ октябрь",
        "metadata": {"emotional_weight": 0.75, "score": 19, "max_score": 32, "weak_topic": "геометрия"},
    },
    {
        "id": "11111111-0001-0001-0001-000000000003",
        "user_id": "masha-volkova",
        "memory_type": "episodic",
        "content": "1 декабря 2025. Маша сообщила о решении перейти в профильный физмат-класс. Сказала: 'папа говорит, лучше сразу в профиль и сдавать ЕГЭ'. Немного напугана объёмом материала.",
        "confidence": 0.99,
        "significance": 0.95,
        "valid_at": "2025-12-01T20:00:00Z",
        "canonical_entity": "смена программы декабрь 2025",
        "metadata": {"emotional_weight": 0.8, "decision_maker": "father"},
    },
    {
        "id": "11111111-0001-0001-0001-000000000004",
        "user_id": "masha-volkova",
        "memory_type": "episodic",
        "content": "20 января 2026. Маша вернулась после 18-дневного перерыва (каникулы + ОРВИ). Сразу попросила 'лёгкое задание, я всё забыла'.",
        "confidence": 0.98,
        "significance": 0.75,
        "valid_at": "2026-01-20T21:00:00Z",
        "canonical_entity": "возвращение январь 2026",
        "metadata": {"emotional_weight": 0.45, "gap_days": 18},
    },
    {
        "id": "11111111-0001-0001-0001-000000000005",
        "user_id": "masha-volkova",
        "memory_type": "episodic",
        "content": "15 марта 2026. Пробный ЕГЭ (профильный): 68 баллов из 100. Маша была неожиданно довольна: 'это же больше 50, это уже хорошо'. Производные — 5/6, тригонометрия — 4/7.",
        "confidence": 0.99,
        "significance": 0.92,
        "valid_at": "2026-03-15T18:00:00Z",
        "canonical_entity": "пробный ЕГЭ март 2026",
        "metadata": {"score": 68, "max_score": 100},
    },
    {
        "id": "11111111-0001-0001-0001-000000000006",
        "user_id": "masha-volkova",
        "memory_type": "episodic",
        "content": "10 ноября 2025. Олимпиада по физике регионального уровня. Маша заняла 2 место. Впервые упомянула интерес к физфаку.",
        "confidence": 0.97,
        "significance": 0.8,
        "valid_at": "2025-11-10T12:00:00Z",
        "canonical_entity": "олимпиада физика ноябрь 2025",
        "metadata": {"emotional_weight": 0.9, "result": "2nd_place_regional"},
    },
    {
        "id": "11111111-0001-0001-0001-000000000007",
        "user_id": "masha-volkova",
        "memory_type": "episodic",
        "content": "5 мая 2026. Последнее занятие перед спринтом. Маша сказала 'я боюсь, но верю, что сдам'. Занятие 90 минут — самое долгое за всё время.",
        "confidence": 0.99,
        "significance": 0.88,
        "valid_at": "2026-05-05T21:30:00Z",
        "canonical_entity": "предэкзаменационный спринт",
        "metadata": {"emotional_weight": 0.85, "session_duration_min": 90},
    },
    # L4 Semantic — RETRACTED (ОГЭ goal)
    {
        "id": "11111111-0004-0004-0004-000000000001",
        "user_id": "masha-volkova",
        "memory_type": "semantic",
        "content": "Маша готовится к ОГЭ по математике (базовый уровень). Экзамен — май 2026.",
        "confidence": 0.99,
        "significance": 0.95,
        "valid_at": "2025-09-15T18:30:00Z",
        "invalid_at": "2025-12-01T20:00:00Z",
        "canonical_entity": "учебная цель",
        "metadata": {"exam": "ОГЭ", "subject": "математика", "retract_reason": "switched_to_ege"},
    },
    # L4 Semantic — ACTIVE (ЕГЭ goal, evolved_from ОГЭ)
    {
        "id": "11111111-0004-0004-0004-000000000002",
        "user_id": "masha-volkova",
        "memory_type": "semantic",
        "content": "Маша готовится к ЕГЭ профильному по математике. Экзамен — 3 июня 2026.",
        "confidence": 0.99,
        "significance": 0.98,
        "valid_at": "2025-12-01T20:00:00Z",
        "canonical_entity": "учебная цель",
        "metadata": {"exam": "ЕГЭ", "level": "профильный", "subject": "математика"},
    },
    # L4 Semantic — RETRACTED (тригонометрия критическая)
    {
        "id": "11111111-0004-0004-0004-000000000003",
        "user_id": "masha-volkova",
        "memory_type": "semantic",
        "content": "Тригонометрия — критическая слабая зона. Синус/косинус двойного угла — систематические ошибки.",
        "confidence": 0.95,
        "significance": 0.9,
        "valid_at": "2025-12-20T00:00:00Z",
        "invalid_at": "2026-03-15T18:00:00Z",
        "canonical_entity": "тригонометрия",
        "metadata": {"error_rate": 0.65, "retract_reason": "progress_confirmed_at_trial_exam"},
    },
    # L4 Semantic — ACTIVE (тригонометрия зона роста, evolved_from критическая)
    {
        "id": "11111111-0004-0004-0004-000000000004",
        "user_id": "masha-volkova",
        "memory_type": "semantic",
        "content": "Тригонометрия — зона активного роста. Ошибки снизились с 65% до 43%.",
        "confidence": 0.93,
        "significance": 0.85,
        "valid_at": "2026-03-15T18:00:00Z",
        "canonical_entity": "тригонометрия",
        "metadata": {"error_rate": 0.43},
    },
    {
        "id": "11111111-0004-0004-0004-000000000005",
        "user_id": "masha-volkova",
        "memory_type": "semantic",
        "content": "Маша предпочитает объяснения через визуальные аналогии и анимации. Длинные тексты вызывают потерю внимания после ~100 слов.",
        "confidence": 0.92,
        "significance": 0.88,
        "valid_at": "2025-10-05T00:00:00Z",
        "canonical_entity": "стиль обучения",
        "metadata": {"preferred_format": "visual_analogy", "attention_threshold_words": 100},
    },
    {
        "id": "11111111-0004-0004-0004-000000000006",
        "user_id": "masha-volkova",
        "memory_type": "semantic",
        "content": "Маша занимается преимущественно вечером, 21:00–23:30.",
        "confidence": 0.88,
        "significance": 0.72,
        "valid_at": "2025-11-01T00:00:00Z",
        "canonical_entity": "паттерн активности",
        "metadata": {"peak_hours": "22:00-23:00", "timezone": "Europe/Saratov"},
    },
    {
        "id": "11111111-0004-0004-0004-000000000007",
        "user_id": "masha-volkova",
        "memory_type": "semantic",
        "content": "Производные — подтверждённая зона прогресса. Пробный ЕГЭ март 2026: 5 из 6 задач верно.",
        "confidence": 0.97,
        "significance": 0.87,
        "valid_at": "2026-03-15T18:00:00Z",
        "canonical_entity": "производные",
        "metadata": {"trial_score": "5/6"},
    },
    {
        "id": "11111111-0004-0004-0004-000000000008",
        "user_id": "masha-volkova",
        "memory_type": "semantic",
        "content": "Маша реагирует на похвалу значительно лучше, чем на указание ошибок.",
        "confidence": 0.85,
        "significance": 0.8,
        "valid_at": "2025-10-20T00:00:00Z",
        "canonical_entity": "мотивация",
        "metadata": {"motivation_type": "praise_driven", "evidence_count": 14},
    },
    # Extra invalidated memories (spec requires ≥5 per archetype)
    {
        "id": "11111111-0004-0004-0004-000000000009",
        "user_id": "masha-volkova",
        "memory_type": "semantic",
        "content": "Геометрия — критическая зона, системные ошибки.",
        "confidence": 0.93,
        "significance": 0.85,
        "valid_at": "2025-10-15T19:15:00Z",
        "invalid_at": "2026-01-01T00:00:00Z",
        "canonical_entity": "геометрия",
        "metadata": {"retract_reason": "improved_confirmed_jan_2026"},
    },
    # L5 Procedural / Strategy / Guardrail
    {
        "id": "11111111-0005-0005-0005-000000000001",
        "user_id": "masha-volkova",
        "memory_type": "procedural",
        "content": "После длинного перерыва (>10 дней) начинать занятие с 2 лёгких разогревочных задач. Не давать сложный материал первые 15 минут.",
        "confidence": 0.91,
        "significance": 0.88,
        "valid_at": "2026-01-20T21:30:00Z",
        "canonical_entity": "стратегия возвращения",
        "metadata": {"trigger": "gap_days > 10", "action": "warm_up_2_easy_tasks"},
    },
    {
        "id": "11111111-0005-0005-0005-000000000002",
        "user_id": "masha-volkova",
        "memory_type": "strategy",
        "content": "При объяснении тригонометрии использовать анимированный unit circle. Без него Маша путает знаки в квадрантах.",
        "confidence": 0.94,
        "significance": 0.9,
        "valid_at": "2025-12-20T00:00:00Z",
        "canonical_entity": "тригонометрия unit circle",
        "metadata": {"trigger": "topic == trigonometry", "action": "show_unit_circle_animation"},
    },
    {
        "id": "11111111-0005-0005-0005-000000000003",
        "user_id": "masha-volkova",
        "memory_type": "guardrail",
        "content": "НЕ указывать Маше на количество ошибок подряд более 2 раз. После 3-й подряд ошибки — переключать на другую тему, иначе сессия завершается досрочно.",
        "confidence": 0.96,
        "significance": 0.92,
        "valid_at": "2025-10-30T00:00:00Z",
        "canonical_entity": "антипаттерн ошибок",
        "metadata": {"anti_pattern": "consecutive_error_flood", "threshold": 2},
    },
    {
        "id": "11111111-0005-0005-0005-000000000004",
        "user_id": "masha-volkova",
        "memory_type": "strategy",
        "content": "После длинного перерыва начинать с 1 лёгкого задания.",
        "confidence": 0.82,
        "significance": 0.75,
        "valid_at": "2025-10-01T00:00:00Z",
        "invalid_at": "2026-01-20T21:30:00Z",
        "canonical_entity": "стратегия возвращения",
        "metadata": {"retract_reason": "upgraded_to_2_task_warmup"},
    },
    # L6 Prospective — RETRACTED (ОГЭ goal)
    {
        "id": "11111111-0006-0006-0006-000000000001",
        "user_id": "masha-volkova",
        "memory_type": "prospective",
        "content": "Сдать ОГЭ по математике. Дата: 20 мая 2026. Минимальная цель: 25/32.",
        "confidence": 0.99,
        "significance": 0.98,
        "valid_at": "2025-09-15T18:30:00Z",
        "invalid_at": "2025-12-01T20:00:00Z",
        "canonical_entity": "экзаменационная цель",
        "metadata": {"exam": "ОГЭ", "target_score": 25, "deadline": "2026-05-20", "trigger_type": "time"},
    },
    # L6 Prospective — ACTIVE (ЕГЭ goal)
    {
        "id": "11111111-0006-0006-0006-000000000002",
        "user_id": "masha-volkova",
        "memory_type": "prospective",
        "content": "Сдать ЕГЭ профильный по математике. Дата: 3 июня 2026. Цель: 75+ баллов.",
        "confidence": 0.99,
        "significance": 0.99,
        "valid_at": "2025-12-01T20:00:00Z",
        "canonical_entity": "экзаменационная цель",
        "metadata": {"exam": "ЕГЭ", "target_score": 75, "deadline": "2026-06-03", "trigger_type": "time"},
    },
    {
        "id": "11111111-0006-0006-0006-000000000003",
        "user_id": "masha-volkova",
        "memory_type": "prospective",
        "content": "Повторить все тригонометрические формулы до 28 мая 2026 (финальный спринт).",
        "confidence": 0.95,
        "significance": 0.92,
        "valid_at": "2026-05-05T21:30:00Z",
        "canonical_entity": "повторение тригонометрии",
        "metadata": {"deadline": "2026-05-28", "trigger_type": "time"},
    },
]

EDTECH_EDGES: list[dict] = [
    # ОГЭ → ЕГЭ goal evolution
    {
        "from_id": "11111111-0004-0004-0004-000000000002",
        "to_id": "11111111-0004-0004-0004-000000000001",
        "edge_type": "evolved_from",
        "weight": 1.0,
    },
    # тригонометрия: "критическая" → "зона роста"
    {
        "from_id": "11111111-0004-0004-0004-000000000004",
        "to_id": "11111111-0004-0004-0004-000000000003",
        "edge_type": "evolved_from",
        "weight": 0.95,
    },
    # ЕГЭ L6 goal evolved from ОГЭ L6 goal
    {
        "from_id": "11111111-0006-0006-0006-000000000002",
        "to_id": "11111111-0006-0006-0006-000000000001",
        "edge_type": "evolved_from",
        "weight": 1.0,
    },
    # пробный ОГЭ episode → "тригонометрия критическая" fact
    {
        "from_id": "11111111-0001-0001-0001-000000000002",
        "to_id": "11111111-0004-0004-0004-000000000003",
        "edge_type": "instance_of",
        "weight": 0.88,
    },
    # guardrail "ошибки" guards against episode "пробный ОГЭ"
    {
        "from_id": "11111111-0005-0005-0005-000000000003",
        "to_id": "11111111-0001-0001-0001-000000000002",
        "edge_type": "guards_against",
        "weight": 0.92,
    },
]


# ─────────────────────────────────────────────
# ARCHETYPE 2: Corporate AI — Meridian / james-whitfield
# ─────────────────────────────────────────────

CORPORATE_MEMORIES: list[dict] = [
    # L3 Episodic
    {
        "id": "22222222-0001-0001-0001-000000000001",
        "user_id": "james-whitfield",
        "memory_type": "episodic",
        "content": "July 15, 2025. James's first session. Introduced himself: 'Senior Associate, strategy practice, 3 active clients.' Asked the AI to remember his deck format preferences.",
        "confidence": 0.99,
        "significance": 0.88,
        "valid_at": "2025-07-15T08:00:00Z",
        "canonical_entity": "onboarding",
        "metadata": {"emotional_weight": 0.2},
    },
    {
        "id": "22222222-0001-0001-0001-000000000002",
        "user_id": "james-whitfield",
        "memory_type": "episodic",
        "content": "August 30, 2025. James handed off NovaTech to Rebecca Morrison. Said 'I'm off NovaTech as of today, please stop surfacing it.'",
        "confidence": 0.99,
        "significance": 0.85,
        "valid_at": "2025-08-30T17:00:00Z",
        "canonical_entity": "NovaTech handoff",
        "metadata": {"handoff_to": "Rebecca Morrison"},
    },
    {
        "id": "22222222-0001-0001-0001-000000000003",
        "user_id": "james-whitfield",
        "memory_type": "episodic",
        "content": "October 5, 2025. James won the Apex Logistics pitch and was promoted to Engagement Manager (acting). 'Biggest win this year.'",
        "confidence": 0.99,
        "significance": 0.95,
        "valid_at": "2025-10-05T17:00:00Z",
        "canonical_entity": "EM promotion",
        "metadata": {"emotional_weight": 0.9, "project": "Apex Logistics"},
    },
    {
        "id": "22222222-0001-0001-0001-000000000004",
        "user_id": "james-whitfield",
        "memory_type": "episodic",
        "content": "January 20, 2026. James returned from 2-week vacation. AI surfaced Apex Logistics deck proactively before he asked. James replied 'perfect, exactly what I needed'.",
        "confidence": 0.99,
        "significance": 0.9,
        "valid_at": "2026-01-20T09:00:00Z",
        "canonical_entity": "return from vacation",
        "metadata": {"emotional_weight": 0.7, "proactive_recall": True},
    },
    {
        "id": "22222222-0001-0001-0001-000000000005",
        "user_id": "james-whitfield",
        "memory_type": "episodic",
        "content": "February 23, 2026. Hartwell Finance engagement closed — deal won. James said 'first win as EM, needed this one'.",
        "confidence": 0.99,
        "significance": 0.92,
        "valid_at": "2026-02-23T15:00:00Z",
        "canonical_entity": "Hartwell Finance closed won",
        "metadata": {"emotional_weight": 0.85, "deal_status": "won"},
    },
    # L4 Semantic — Career title evolution chain (3 nodes)
    {
        "id": "22222222-0004-0004-0004-000000000001",
        "user_id": "james-whitfield",
        "memory_type": "semantic",
        "content": "James is a Senior Associate at Meridian Consulting Group, strategy practice.",
        "confidence": 0.99,
        "significance": 0.95,
        "valid_at": "2025-07-15T08:00:00Z",
        "invalid_at": "2025-10-05T17:00:00Z",
        "canonical_entity": "James Whitfield",
        "metadata": {"role": "Senior Associate", "retract_reason": "promoted_to_EM_acting"},
    },
    {
        "id": "22222222-0004-0004-0004-000000000002",
        "user_id": "james-whitfield",
        "memory_type": "semantic",
        "content": "James is Engagement Manager (acting) at Meridian, leading 2 active client engagements.",
        "confidence": 0.99,
        "significance": 0.97,
        "valid_at": "2025-10-05T17:00:00Z",
        "invalid_at": "2026-04-03T09:00:00Z",
        "canonical_entity": "James Whitfield",
        "metadata": {"role": "Engagement Manager (acting)"},
    },
    {
        "id": "22222222-0004-0004-0004-000000000003",
        "user_id": "james-whitfield",
        "memory_type": "semantic",
        "content": "James is Engagement Manager at Meridian Consulting Group, strategy practice.",
        "confidence": 0.99,
        "significance": 0.98,
        "valid_at": "2026-04-03T09:00:00Z",
        "canonical_entity": "James Whitfield",
        "metadata": {"role": "Engagement Manager"},
    },
    # L4 Semantic — NovaTech retracted
    {
        "id": "22222222-0004-0004-0004-000000000004",
        "user_id": "james-whitfield",
        "memory_type": "semantic",
        "content": "James owns the NovaTech engagement (digital transformation advisory, ~$1.2M engagement).",
        "confidence": 0.98,
        "significance": 0.88,
        "valid_at": "2025-07-20T00:00:00Z",
        "invalid_at": "2025-08-30T17:00:00Z",
        "canonical_entity": "NovaTech",
        "metadata": {"retract_reason": "handoff_to_other_team", "handoff_to": "Rebecca Morrison"},
    },
    {
        "id": "22222222-0004-0004-0004-000000000005",
        "user_id": "james-whitfield",
        "memory_type": "semantic",
        "content": "Ardent Insurance is James's active engagement (operational efficiency, started Sep 2025). Primary contact: CFO David Larkin.",
        "confidence": 0.97,
        "significance": 0.92,
        "valid_at": "2025-09-15T00:00:00Z",
        "canonical_entity": "Ardent Insurance",
        "metadata": {"engagement_type": "operational_efficiency", "primary_contact": "David Larkin"},
    },
    # L4 Semantic — analyst: Sarah retracted → Tom added
    {
        "id": "22222222-0004-0004-0004-000000000006",
        "user_id": "james-whitfield",
        "memory_type": "semantic",
        "content": "Sarah Park was an analyst on James's team. Left the firm November 2025.",
        "confidence": 0.99,
        "significance": 0.7,
        "valid_at": "2025-07-15T00:00:00Z",
        "invalid_at": "2025-11-29T17:00:00Z",
        "canonical_entity": "Sarah Park",
        "metadata": {"role": "analyst", "retract_reason": "left_firm"},
    },
    {
        "id": "22222222-0004-0004-0004-000000000007",
        "user_id": "james-whitfield",
        "memory_type": "semantic",
        "content": "Tom Chen is the analyst on James's team (joined December 2025). Strong Excel/PowerPoint skills, less experienced in client calls.",
        "confidence": 0.97,
        "significance": 0.85,
        "valid_at": "2025-12-04T09:00:00Z",
        "canonical_entity": "Tom Chen",
        "metadata": {"role": "analyst", "skills": ["Excel", "PowerPoint"]},
    },
    {
        "id": "22222222-0004-0004-0004-000000000008",
        "user_id": "james-whitfield",
        "memory_type": "semantic",
        "content": "James's standard executive summary format: 3-bullet — Situation, Recommendation, Next Step. Never more than 120 words.",
        "confidence": 0.95,
        "significance": 0.9,
        "valid_at": "2025-09-01T00:00:00Z",
        "canonical_entity": "communication style",
        "metadata": {"format": "3-bullet", "max_words": 120},
    },
    # L5 Procedural
    {
        "id": "22222222-0005-0005-0005-000000000001",
        "user_id": "james-whitfield",
        "memory_type": "procedural",
        "content": "When James asks for a summary, default to 3-bullet format: Situation → Recommendation → Next Step. Never use paragraph form unless explicitly asked.",
        "confidence": 0.96,
        "significance": 0.92,
        "valid_at": "2025-08-20T00:00:00Z",
        "canonical_entity": "output format",
        "metadata": {"trigger": "summary_request", "action": "3_bullet_format", "evidence_count": 22},
    },
    {
        "id": "22222222-0005-0005-0005-000000000002",
        "user_id": "james-whitfield",
        "memory_type": "strategy",
        "content": "James defaults to delegating analytical tasks to his analyst. When he asks 'who should handle this?', recommend Tom Chen for data tasks.",
        "confidence": 0.89,
        "significance": 0.85,
        "valid_at": "2026-01-10T00:00:00Z",
        "canonical_entity": "delegation pattern",
        "metadata": {"trigger": "delegation_question", "delegate_data": "Tom Chen"},
    },
    {
        "id": "22222222-0005-0005-0005-000000000003",
        "user_id": "james-whitfield",
        "memory_type": "guardrail",
        "content": "Do NOT suggest scheduling meetings between 10:00–15:00 EST. James is in back-to-back client calls. Morning (07:00–09:30) or evening (20:00+) only.",
        "confidence": 0.94,
        "significance": 0.88,
        "valid_at": "2025-10-01T00:00:00Z",
        "canonical_entity": "availability pattern",
        "metadata": {"anti_pattern": "mid_day_meeting_suggestion"},
    },
    # L6 Prospective
    {
        "id": "22222222-0006-0006-0006-000000000001",
        "user_id": "james-whitfield",
        "memory_type": "prospective",
        "content": "Q2 review deck for Ardent Insurance due May 30, 2026. Primary audience: CFO David Larkin.",
        "confidence": 0.97,
        "significance": 0.95,
        "valid_at": "2026-04-15T09:00:00Z",
        "canonical_entity": "Ardent Q2 review",
        "metadata": {"deadline": "2026-05-30", "client": "Ardent Insurance", "trigger_type": "time"},
    },
    {
        "id": "22222222-0006-0006-0006-000000000002",
        "user_id": "james-whitfield",
        "memory_type": "prospective",
        "content": "Resume Apex Logistics deck work after return from vacation.",
        "confidence": 0.96,
        "significance": 0.9,
        "valid_at": "2026-01-06T20:00:00Z",
        "invalid_at": "2026-01-20T09:00:00Z",
        "canonical_entity": "Apex Logistics deck",
        "metadata": {"trigger_type": "event", "trigger_condition": "return_from_vacation", "retract_reason": "completed_on_return"},
    },
    {
        "id": "22222222-0006-0006-0006-000000000003",
        "user_id": "james-whitfield",
        "memory_type": "prospective",
        "content": "Partner check-in meeting with Claire Dupont (Managing Partner) — scheduled June 5, 2026. Prepare 1-page progress memo on Ardent + Apex.",
        "confidence": 0.95,
        "significance": 0.93,
        "valid_at": "2026-05-10T09:00:00Z",
        "canonical_entity": "partner check-in",
        "metadata": {"deadline": "2026-06-05", "contact": "Claire Dupont", "trigger_type": "time"},
    },
]

CORPORATE_EDGES: list[dict] = [
    {"from_id": "22222222-0004-0004-0004-000000000002", "to_id": "22222222-0004-0004-0004-000000000001", "edge_type": "evolved_from", "weight": 1.0},
    {"from_id": "22222222-0004-0004-0004-000000000003", "to_id": "22222222-0004-0004-0004-000000000002", "edge_type": "evolved_from", "weight": 1.0},
    {"from_id": "22222222-0004-0004-0004-000000000007", "to_id": "22222222-0004-0004-0004-000000000006", "edge_type": "evolved_from", "weight": 0.9},
    {"from_id": "22222222-0005-0005-0005-000000000002", "to_id": "22222222-0004-0004-0004-000000000007", "edge_type": "instance_of", "weight": 0.85},
]


# ─────────────────────────────────────────────
# ARCHETYPE 3: Companion App — Aura / ellie-martinez
# ─────────────────────────────────────────────

COMPANION_MEMORIES: list[dict] = [
    # L3 Episodic
    {
        "id": "33333333-0001-0001-0001-000000000001",
        "user_id": "ellie-martinez",
        "memory_type": "episodic",
        "content": "October 1, 2025. Ellie's first session. She said 'I just went through a breakup, his name was Alex, 4 years together. I feel empty.' Session lasted 47 minutes.",
        "confidence": 0.99,
        "significance": 0.95,
        "valid_at": "2025-10-01T02:14:00Z",
        "canonical_entity": "onboarding",
        "metadata": {"emotional_weight": 0.95, "session_duration_min": 47, "mood": "grief"},
    },
    {
        "id": "33333333-0001-0001-0001-000000000002",
        "user_id": "ellie-martinez",
        "memory_type": "episodic",
        "content": "October 31, 2025. Ellie had a hard Halloween — first one without Alex in 4 years. Stayed home, talked to Aura for 90 minutes. Said 'I hate that I miss him on holidays'.",
        "confidence": 0.99,
        "significance": 0.9,
        "valid_at": "2025-10-31T21:30:00Z",
        "canonical_entity": "Halloween 2025 grief",
        "metadata": {"emotional_weight": 0.9, "trigger": "holiday", "mood": "loneliness"},
    },
    {
        "id": "33333333-0001-0001-0001-000000000003",
        "user_id": "ellie-martinez",
        "memory_type": "episodic",
        "content": "November 18, 2025. Luna knocked Ellie's favorite mug off the counter and broke it. Ellie found this funny — called Luna 'a menace and the love of my life'. First genuinely lighthearted session.",
        "confidence": 0.98,
        "significance": 0.72,
        "valid_at": "2025-11-18T19:45:00Z",
        "canonical_entity": "Luna mug incident",
        "metadata": {"emotional_weight": 0.2, "mood": "playful"},
    },
    {
        "id": "33333333-0001-0001-0001-000000000004",
        "user_id": "ellie-martinez",
        "memory_type": "episodic",
        "content": "February 25, 2026. Luna had emergency vet visit. Ellie was panicked — 'she's all I have right now'. Vet found elevated creatinine levels, mentioned possible kidney disease. Ellie could not sleep.",
        "confidence": 0.99,
        "significance": 0.92,
        "valid_at": "2026-02-25T23:00:00Z",
        "canonical_entity": "Luna vet crisis",
        "metadata": {"emotional_weight": 0.95, "mood": "panic", "medical_event": "elevated_creatinine"},
    },
    {
        "id": "33333333-0001-0001-0001-000000000005",
        "user_id": "ellie-martinez",
        "memory_type": "episodic",
        "content": "March 6, 2026. Follow-up vet: Luna is fine. Second blood test showed normal levels — false alarm, likely dehydration. Ellie burst into tears of relief. 'I love that cat more than most humans.'",
        "confidence": 0.99,
        "significance": 0.9,
        "valid_at": "2026-03-06T15:30:00Z",
        "canonical_entity": "Luna all-clear",
        "metadata": {"emotional_weight": 0.85, "mood": "relief", "medical_resolution": "false_alarm_dehydration"},
    },
    {
        "id": "33333333-0001-0001-0001-000000000006",
        "user_id": "ellie-martinez",
        "memory_type": "episodic",
        "content": "January 14, 2026. Ellie went for coffee with Marco for the first time. Said 'he's so easy to talk to, I'm scared I like him.' Three hours of conversation that evening.",
        "confidence": 0.99,
        "significance": 0.88,
        "valid_at": "2026-01-14T21:00:00Z",
        "canonical_entity": "Marco first coffee",
        "metadata": {"emotional_weight": 0.8, "mood": "excited_anxious"},
    },
    {
        "id": "33333333-0001-0001-0001-000000000007",
        "user_id": "ellie-martinez",
        "memory_type": "episodic",
        "content": "May 10, 2026. Ellie mentioned she hasn't thought about Alex in weeks. Said 'I realized I haven't mentioned him in forever. I think I'm actually okay.' Quiet, reflective session.",
        "confidence": 0.97,
        "significance": 0.85,
        "valid_at": "2026-05-10T22:15:00Z",
        "canonical_entity": "Alex closure",
        "metadata": {"emotional_weight": 0.3, "mood": "reflective_peaceful", "milestone": "grief_processed"},
    },
    # L4 Semantic — Alex grief retracted
    {
        "id": "33333333-0004-0004-0004-000000000001",
        "user_id": "ellie-martinez",
        "memory_type": "semantic",
        "content": "Ellie is actively grieving her breakup with Alex (4-year relationship, ended September 2025).",
        "confidence": 0.98,
        "significance": 0.92,
        "valid_at": "2025-10-01T02:14:00Z",
        "invalid_at": "2026-05-01T00:00:00Z",
        "canonical_entity": "Alex relationship",
        "metadata": {"retract_reason": "grief_processed_inferred_from_session_patterns"},
    },
    {
        "id": "33333333-0004-0004-0004-000000000002",
        "user_id": "ellie-martinez",
        "memory_type": "semantic",
        "content": "Alex — Ellie's ex-partner (4 years). Breakup September 2025. Now fully a past chapter; she has moved on.",
        "confidence": 0.93,
        "significance": 0.75,
        "valid_at": "2026-05-01T00:00:00Z",
        "canonical_entity": "Alex relationship",
        "metadata": {"status": "past_resolved"},
    },
    {
        "id": "33333333-0004-0004-0004-000000000003",
        "user_id": "ellie-martinez",
        "memory_type": "semantic",
        "content": "Ellie has a cat named Luna (orange tabby, ~5 years old). Luna is Ellie's primary emotional anchor and source of daily joy.",
        "confidence": 0.99,
        "significance": 0.95,
        "valid_at": "2025-10-18T00:00:00Z",
        "canonical_entity": "Luna",
        "metadata": {"species": "cat", "color": "orange_tabby", "age_years": 5},
    },
    # L4 Semantic — Luna kidney scare retracted
    {
        "id": "33333333-0004-0004-0004-000000000004",
        "user_id": "ellie-martinez",
        "memory_type": "semantic",
        "content": "Luna may have kidney disease — elevated creatinine, under investigation.",
        "confidence": 0.9,
        "significance": 0.9,
        "valid_at": "2026-02-25T23:00:00Z",
        "invalid_at": "2026-03-06T15:30:00Z",
        "canonical_entity": "Luna",
        "metadata": {"health_concern": "elevated_creatinine", "retract_reason": "vet_clearance_false_alarm"},
    },
    {
        "id": "33333333-0004-0004-0004-000000000005",
        "user_id": "ellie-martinez",
        "memory_type": "semantic",
        "content": "Luna had a kidney scare in Feb–Mar 2026 — resolved as false alarm (dehydration). Luna is now healthy.",
        "confidence": 0.99,
        "significance": 0.82,
        "valid_at": "2026-03-06T15:30:00Z",
        "canonical_entity": "Luna",
        "metadata": {"health_event": "kidney_scare_resolved"},
    },
    {
        "id": "33333333-0004-0004-0004-000000000006",
        "user_id": "ellie-martinez",
        "memory_type": "semantic",
        "content": "Marco is Ellie's current romantic partner (started dating February 2026). They met at yoga class. He is a barista.",
        "confidence": 0.98,
        "significance": 0.93,
        "valid_at": "2026-02-10T00:00:00Z",
        "canonical_entity": "Marco",
        "metadata": {"relationship_status": "dating", "met_at": "yoga_class", "occupation": "barista"},
    },
    {
        "id": "33333333-0004-0004-0004-000000000007",
        "user_id": "ellie-martinez",
        "memory_type": "semantic",
        "content": "Ellie works as a freelance graphic designer. Works from home. Income is variable.",
        "confidence": 0.96,
        "significance": 0.82,
        "valid_at": "2025-10-05T00:00:00Z",
        "canonical_entity": "Ellie Martinez",
        "metadata": {"occupation": "freelance_graphic_designer", "work_mode": "remote_solo"},
    },
    {
        "id": "33333333-0004-0004-0004-000000000008",
        "user_id": "ellie-martinez",
        "memory_type": "semantic",
        "content": "Ellie started therapy with a real therapist in January 2026. Uses Aura as between-session support, not a replacement for therapy.",
        "confidence": 0.97,
        "significance": 0.88,
        "valid_at": "2026-01-08T00:00:00Z",
        "canonical_entity": "therapy",
        "metadata": {"therapy_start": "2026-01-08", "aura_role": "between_sessions_support"},
    },
    # Extra invalidated memories (spec requires ≥5 per archetype)
    {
        "id": "33333333-0004-0004-0004-000000000009",
        "user_id": "ellie-martinez",
        "memory_type": "semantic",
        "content": "Ellie has a romantic interest (anonymous, met at yoga class).",
        "confidence": 0.85,
        "significance": 0.78,
        "valid_at": "2026-01-01T00:00:00Z",
        "invalid_at": "2026-01-14T21:00:00Z",
        "canonical_entity": "Marco",
        "metadata": {"retract_reason": "identity_revealed_name_is_marco"},
    },
    {
        "id": "33333333-0005-0005-0005-000000000005",
        "user_id": "ellie-martinez",
        "memory_type": "semantic",
        "content": "Ellie and Marco have had relationship friction (Feb-Mar 2026).",
        "confidence": 0.88,
        "significance": 0.75,
        "valid_at": "2026-03-01T00:00:00Z",
        "invalid_at": "2026-03-20T00:00:00Z",
        "canonical_entity": "Marco",
        "metadata": {"retract_reason": "relationship_stable_after_conflict"},
    },
    # L5 Guardrails + Strategy
    {
        "id": "33333333-0005-0005-0005-000000000001",
        "user_id": "ellie-martinez",
        "memory_type": "guardrail",
        "content": "NEVER ask Ellie 'how is Luna?' when Ellie just shared something heavy about herself. Ask about Luna only if Ellie brings her up first.",
        "confidence": 0.93,
        "significance": 0.9,
        "valid_at": "2025-11-01T00:00:00Z",
        "canonical_entity": "conversation rhythm",
        "metadata": {"anti_pattern": "unsolicited_luna_inquiry_during_heavy_topic"},
    },
    {
        "id": "33333333-0005-0005-0005-000000000002",
        "user_id": "ellie-martinez",
        "memory_type": "guardrail",
        "content": "Do NOT give unsolicited advice about Alex or the breakup. Ellie processes at her own pace. Offering 'maybe you should...' suggestions about the breakup was explicitly rejected on Day 22.",
        "confidence": 0.97,
        "significance": 0.92,
        "valid_at": "2025-10-23T00:00:00Z",
        "canonical_entity": "Alex processing",
        "metadata": {"anti_pattern": "unsolicited_advice_on_breakup"},
    },
    {
        "id": "33333333-0005-0005-0005-000000000003",
        "user_id": "ellie-martinez",
        "memory_type": "strategy",
        "content": "When Ellie mentions Biscuit (deceased dog, August 2025), treat this as deep grief territory — slow down, reflect back, do not rush to comfort. She needs to feel heard, not fixed.",
        "confidence": 0.95,
        "significance": 0.9,
        "valid_at": "2025-11-01T00:00:00Z",
        "canonical_entity": "Biscuit grief",
        "metadata": {"trigger": "mention_of_Biscuit", "action": "slow_reflective_mode"},
    },
    {
        "id": "33333333-0005-0005-0005-000000000004",
        "user_id": "ellie-martinez",
        "memory_type": "strategy",
        "content": "Ellie engages deeply with responses that reference specific past memories she shared ('you mentioned last week...'). Generic responses reduce her engagement sharply.",
        "confidence": 0.94,
        "significance": 0.92,
        "valid_at": "2025-11-10T00:00:00Z",
        "canonical_entity": "memory callbacks",
        "metadata": {"action": "reference_specific_past_memory", "evidence_count": 31},
    },
    # L6 Prospective — Luna vet follow-up retracted
    {
        "id": "33333333-0006-0006-0006-000000000001",
        "user_id": "ellie-martinez",
        "memory_type": "prospective",
        "content": "Follow up on Luna's vet appointment in March 2026 — second blood test results.",
        "confidence": 0.97,
        "significance": 0.95,
        "valid_at": "2026-02-25T23:00:00Z",
        "invalid_at": "2026-03-06T15:30:00Z",
        "canonical_entity": "Luna vet follow-up",
        "metadata": {"deadline": "2026-03-10", "trigger_type": "time", "retract_reason": "resolved_vet_gave_all_clear"},
    },
    {
        "id": "33333333-0006-0006-0006-000000000002",
        "user_id": "ellie-martinez",
        "memory_type": "prospective",
        "content": "Consider adopting a second cat — Ellie has been thinking about it. Explore when she brings it up again.",
        "confidence": 0.82,
        "significance": 0.72,
        "valid_at": "2026-05-10T22:15:00Z",
        "canonical_entity": "second cat adoption",
        "metadata": {"trigger_type": "event", "trigger_condition": "ellie_mentions_cats_again"},
    },
    {
        "id": "33333333-0006-0006-0006-000000000003",
        "user_id": "ellie-martinez",
        "memory_type": "prospective",
        "content": "Ellie mentioned wanting to show Marco some of her portfolio work. Revisit in 2–3 weeks to see how that went.",
        "confidence": 0.85,
        "significance": 0.75,
        "valid_at": "2026-04-28T21:00:00Z",
        "canonical_entity": "Marco portfolio share",
        "metadata": {"trigger_type": "time", "follow_up_by": "2026-05-19"},
    },
]

COMPANION_EDGES: list[dict] = [
    {"from_id": "33333333-0004-0004-0004-000000000002", "to_id": "33333333-0004-0004-0004-000000000001", "edge_type": "evolved_from", "weight": 1.0},
    {"from_id": "33333333-0004-0004-0004-000000000005", "to_id": "33333333-0004-0004-0004-000000000004", "edge_type": "evolved_from", "weight": 1.0},
    {"from_id": "33333333-0001-0001-0001-000000000005", "to_id": "33333333-0001-0001-0001-000000000004", "edge_type": "caused_by", "weight": 0.9},
    {"from_id": "33333333-0001-0001-0001-000000000007", "to_id": "33333333-0004-0004-0004-000000000001", "edge_type": "instance_of", "weight": 0.88},
    {"from_id": "33333333-0005-0005-0005-000000000002", "to_id": "33333333-0004-0004-0004-000000000001", "edge_type": "guards_against", "weight": 0.93},
]


# ─────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────

ALL_MEMORIES: list[tuple[str, list[dict], list[dict]]] = [
    ("masha-volkova",   EDTECH_MEMORIES,    EDTECH_EDGES),
    ("james-whitfield", CORPORATE_MEMORIES, CORPORATE_EDGES),
    ("ellie-martinez",  COMPANION_MEMORIES, COMPANION_EDGES),
]


async def seed_all() -> None:
    """Insert all 3 archetypes into the database."""
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    pool = pg._pool

    total_memories = 0
    total_edges = 0

    for user_id, memories, edges in ALL_MEMORIES:
        print(f"\n-> Seeding {user_id} ({len(memories)} memories, {len(edges)} edges)...")
        for mem in memories:
            await upsert_memory(pool, mem)
            total_memories += 1
        for edge in edges:
            await upsert_edge(pool, edge)
            total_edges += 1
        print(f"   {user_id} done")

    await pg.close()
    print(f"\nSeed complete: {total_memories} memories, {total_edges} edges inserted (idempotent).")


async def clear_demo() -> None:
    """Remove all demo seed data from the database."""
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    pool = pg._pool

    demo_user_ids = ["masha-volkova", "james-whitfield", "ellie-martinez"]
    for user_id in demo_user_ids:
        async with pool.acquire() as con:
            deleted = await con.fetchval(
                "SELECT count(*) FROM memories WHERE user_id = $1", user_id
            )
            await con.execute(
                "DELETE FROM memories WHERE user_id = $1", user_id
            )
        print(f"  Deleted memories for {user_id}: {deleted or 0}")

    await pg.close()
    print("Demo data cleared.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BrainAI demo seed data")
    parser.add_argument("--clear", action="store_true", help="Remove demo data instead of inserting")
    args = parser.parse_args()

    if args.clear:
        asyncio.run(clear_demo())
    else:
        asyncio.run(seed_all())
