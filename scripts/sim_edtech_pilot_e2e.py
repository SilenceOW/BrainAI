"""End-to-end business simulation: EdTech AI tutor через REST API.

В отличие от sim_edtech_pilot.py (который вызывает services напрямую),
этот скрипт поднимает РЕАЛЬНЫЙ стек:

    [Симулятор студента]                       (user messages)
            ↓
    [AI-tutor приложение]                      (вызывает recall, генерирует
            │                                  ответ через Haiku, делает ingest)
            ↓ HTTP
    [BrainAI REST API на :8080]                ← uvicorn в subprocess
            ↓
    [Postgres + Redis на 5433/6380]            ← docker compose
            │
       [Worker на subprocess]                  ← обрабатывает async jobs
                                                 (ingest_message, consolidate_user)

Запуск:
    cd code && uv run python scripts/sim_edtech_pilot_e2e.py

Стоимость: ~$0.05-0.10 (real LLM calls — extractor + classifier + tutor + recall).
Длительность: ~120-180 секунд.

Что демонстрирует:
- AI-tutor приложение, ходящее в BrainAI по HTTP — та же интеграция, что и
  у будущего пилотного клиента (Алес).
- Async ingest через /v1/messages → polling /v1/jobs/{id}.
- Async consolidate через /v1/consolidate → polling до done.
- Между сессиями AI реально вспоминает контекст: на втором уроке у него
  в prompt'е будет teaching hint "плохо понимает абстрактные пределы,
  предпочитает числовые примеры" — извлечённый системой автоматически.
"""

import asyncio
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import httpx
from dotenv import load_dotenv

from brainai_api.auth import hash_api_key
from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = REPO_ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

API_HOST = "127.0.0.1"
API_PORT = 8080
API_URL = f"http://{API_HOST}:{API_PORT}"

TENANT = "edtech_e2e"
USER = "ivan_petrov"
API_KEY = "brainai_edtech_e2e_pilot_key_xyz"

TUTOR_MODEL = "anthropic/claude-haiku-4.5"


def hr(title: str = "") -> None:
    if title:
        print(f"\n## {title}\n", flush=True)
    else:
        print("\n---\n", flush=True)


def step(label: str) -> None:
    print(f"\n### {label}\n", flush=True)


def auth_headers() -> dict:
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }


# ── infrastructure: subprocess management ─────────────────────────────


async def wait_for_health(timeout_s: int = 30) -> None:
    """Polls /v1/health until 200."""
    deadline = time.time() + timeout_s
    async with httpx.AsyncClient() as ac:
        while time.time() < deadline:
            try:
                r = await ac.get(f"{API_URL}/v1/health", timeout=2.0)
                if r.status_code == 200:
                    body = r.json()
                    print(f"  → API up. Components: {body['components']}",
                          flush=True)
                    return
            except (httpx.ConnectError, httpx.ReadTimeout):
                pass
            await asyncio.sleep(0.5)
    raise TimeoutError(
        f"API did not become healthy in {timeout_s}s — see logs/sim_api.log"
    )


def start_api(api_log: Path) -> subprocess.Popen:
    """Start uvicorn in subprocess. Returns the process handle."""
    api_log.unlink(missing_ok=True)
    f = open(api_log, "w")
    proc = subprocess.Popen(
        [
            "uv", "run", "uvicorn",
            "brainai_api.app:app",
            "--host", API_HOST,
            "--port", str(API_PORT),
            "--no-access-log",
        ],
        cwd=str(REPO_ROOT),
        stdout=f, stderr=f,
        env={**os.environ},
    )
    return proc


def start_worker(worker_log: Path) -> subprocess.Popen:
    """Start worker in subprocess. Returns the process handle."""
    worker_log.unlink(missing_ok=True)
    f = open(worker_log, "w")
    proc = subprocess.Popen(
        ["uv", "run", "python", "-m", "brainai_api.worker"],
        cwd=str(REPO_ROOT),
        stdout=f, stderr=f,
        env={**os.environ},
    )
    return proc


def stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
    except Exception:
        pass


# ── tenant + cleanup ──────────────────────────────────────────────────


async def register_tenant() -> None:
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    try:
        await pg.execute(
            "INSERT INTO tenants (id, name, api_key_hash) VALUES ($1, $1, $2) "
            "ON CONFLICT (id) DO UPDATE SET api_key_hash=EXCLUDED.api_key_hash",
            TENANT, hash_api_key(API_KEY),
        )
    finally:
        await pg.close()


async def cleanup_db() -> None:
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    try:
        for table in ("memory_edges", "memories", "l2_buffer",
                      "consolidation_runs"):
            await pg.execute(f"DELETE FROM {table} WHERE tenant_id=$1", TENANT)
        await pg.execute("DELETE FROM tenants WHERE id=$1", TENANT)
    finally:
        await pg.close()


# ── async job polling ─────────────────────────────────────────────────


async def wait_for_job(client: httpx.AsyncClient, job_id: str,
                        timeout_s: int = 90) -> dict:
    """Poll /v1/jobs/{id} until status in (done, failed)."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = await client.get(f"{API_URL}/v1/jobs/{job_id}",
                              headers=auth_headers())
        if r.status_code == 200:
            body = r.json()
            if body["status"] in ("done", "failed"):
                return body
        await asyncio.sleep(0.5)
    raise TimeoutError(f"Job {job_id} did not finish in {timeout_s}s")


# ── the AI-tutor "application" — it's just a function ─────────────────


class AITutor:
    """Симуляция backend'а EdTech-приложения. Оборачивает BrainAI API
    в conversational interface: recall → prompt → LLM → ingest."""

    SYSTEM_PROMPT_TEMPLATE = (
        "Ты — AI-репетитор по математике, готовишь к ЕГЭ. "
        "Контекст о студенте из памяти системы:\n"
        "{context}\n\n"
        "Твоя задача: учитывая прошлые уроки и стиль обучения студента, "
        "помоги с вопросом. Отвечай на русском, кратко (2-3 предложения)."
    )

    def __init__(self, http_client: httpx.AsyncClient,
                 openrouter: OpenRouterAdapter, chat_id: str):
        self.http = http_client
        self.o = openrouter
        self.chat_id = chat_id
        self.history: list[dict] = []
        self.spent_usd = 0.0

    async def respond(self, user_message: str) -> tuple[str, str, list[dict]]:
        """Один turn: recall → prompt → LLM → ingest.
        Returns (assistant_response, ingest_job_id, recall_facts)."""

        # 1. Recall — что AI знает про этого студента?
        recall_payload = {"user_id": USER, "query": user_message, "k": 5}
        rr = await self.http.post(f"{API_URL}/v1/recall",
                                   headers=auth_headers(),
                                   json=recall_payload, timeout=60.0)
        rr.raise_for_status()
        recall_body = rr.json()
        facts = recall_body["memories"]
        self.spent_usd += recall_body["cost_usd"]

        # 2. Build prompt with memory context
        if facts:
            ctx = "\n".join(f"- ({m['memory_type']}) {m['content']}"
                             for m in facts)
        else:
            ctx = "(память пуста — первая встреча)"

        messages: list[dict] = [
            {"role": "system",
             "content": self.SYSTEM_PROMPT_TEMPLATE.format(context=ctx)},
        ]
        messages.extend(self.history)
        messages.append({"role": "user", "content": user_message})

        # 3. Tutor LLM generates response
        tutor_text, tutor_usage = await self.o.chat_completion(
            model=TUTOR_MODEL, messages=messages,
            max_tokens=300, temperature=0.7,
        )
        # rough cost: Haiku $0.80/M in, $4/M out
        self.spent_usd += (tutor_usage.get("prompt_tokens", 0) * 0.80
                            + tutor_usage.get("completion_tokens", 0) * 4.0
                            ) / 1_000_000

        # 4. Ingest via BrainAI (async — returns job_id, real ingest in worker)
        ingest_payload = {
            "user_id": USER,
            "chat_id": self.chat_id,
            "user_message": user_message,
            "assistant_response": tutor_text,
            "recent_messages": self.history[-6:],  # last 3 turns
        }
        ir = await self.http.post(f"{API_URL}/v1/messages",
                                   headers=auth_headers(),
                                   json=ingest_payload, timeout=30.0)
        ir.raise_for_status()
        ingest_body = ir.json()

        # update local conversation history
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": tutor_text})

        return tutor_text, ingest_body["job_id"], facts


# ── helpers for printing ───────────────────────────────────────────────


def _is_inferred(m: dict) -> bool:
    """Phase 3-добавленные факты помечены через metadata.reasoning
    (см. ActionDispatcher._add). Phase 2.5 bulk-import факты не имеют этого
    ключа. API schema не отдаёт source поле — это прокси."""
    return bool((m.get("metadata") or {}).get("reasoning"))


def print_recall_facts(facts: list[dict], indent: str = "  ") -> None:
    if not facts:
        print(f"{indent}(нет фактов в памяти)")
        return
    for m in facts:
        marker = "Phase-3-inferred" if _is_inferred(m) else "onboarding"
        print(f"{indent}- [{m['memory_type']}] «{m['content']}» "
              f"(conf {m['confidence']:.2f}, {marker})")


# ── the main simulation script ────────────────────────────────────────


async def main() -> int:
    print("# BrainAI EdTech Pilot — End-to-End Simulation\n")
    print(f"**API URL:** {API_URL}")
    print(f"**Tenant:** {TENANT}")
    print(f"**Студент:** Иван Петров, готовится к ЕГЭ профильному, цель МФТИ ФИВТ")

    api_proc: subprocess.Popen | None = None
    worker_proc: subprocess.Popen | None = None
    api_log = LOG_DIR / "sim_api.log"
    worker_log = LOG_DIR / "sim_worker.log"

    try:
        # ── boot infrastructure ────────────────────────────────────────
        hr("Стартуем инфраструктуру")

        await cleanup_db()  # сбросить остатки от предыдущих прогонов
        await register_tenant()
        print(f"  → tenant '{TENANT}' зарегистрирован, api_key_hash сохранён")

        print(f"  → стартую uvicorn… (логи: logs/sim_api.log)", flush=True)
        api_proc = start_api(api_log)
        await wait_for_health(timeout_s=20)

        print(f"  → стартую worker… (логи: logs/sim_worker.log)", flush=True)
        worker_proc = start_worker(worker_log)
        await asyncio.sleep(2)
        # worker startup check: process still running
        if worker_proc.poll() is not None:
            raise RuntimeError(
                f"worker exited with code {worker_proc.returncode} — "
                "see logs/sim_worker.log"
            )
        print("  → worker процесс активен")

        async with httpx.AsyncClient() as http:
            openrouter = OpenRouterAdapter(api_key=os.environ["OPENROUTER_API_KEY"])
            try:
                # ── Phase 2.5: bulk import (онбординг через REST) ─────
                hr("День 0 — Онбординг (POST /v1/memories)")
                print("EdTech приложение шлёт профиль студента сразу после "
                      "регистрации, чтобы AI с первого сообщения знал контекст.")
                onboarding = {
                    "items": [
                        {
                            "user_id": USER, "memory_type": "semantic",
                            "content": "Учится в 11 классе физмат лицея",
                            "client_id": "onb:school",
                        },
                        {
                            "user_id": USER, "memory_type": "semantic",
                            "content": "Готовится к ЕГЭ профильному "
                                        "по математике",
                            "client_id": "onb:exam",
                        },
                        {
                            "user_id": USER, "memory_type": "prospective",
                            "content": "Хочет поступить в МФТИ на ФИВТ",
                            "client_id": "onb:goal",
                        },
                        {
                            "user_id": USER, "memory_type": "procedural",
                            "content": "Любит видеоигры (Minecraft, шахматы) "
                                        "— использовать аналогии",
                            "client_id": "onb:teaching",
                        },
                    ]
                }
                r = await http.post(f"{API_URL}/v1/memories",
                                     headers=auth_headers(),
                                     json=onboarding, timeout=30.0)
                r.raise_for_status()
                bulk = r.json()
                print(f"  → created={bulk['created_count']}, "
                      f"duplicate={bulk['duplicate_count']}, "
                      f"rejected={bulk['rejected_count']}")

                # ── Урок 1 ─────────────────────────────────────────────
                hr("День 1 — Урок 1: AI-tutor ведёт диалог через REST")

                tutor = AITutor(http, openrouter, chat_id="lesson_1")
                lesson1 = [
                    "Привет, я Иван. Помоги мне разобраться с производными.",
                    "Эта формула f'(x) = lim (f(x+h)-f(x))/h меня пугает, "
                    "не понимаю как такое вообще считать.",
                    "Хорошо. Я лучше понимаю когда есть конкретные числа, "
                    "а не абстрактные пределы.",
                    "Ага, вот так понятнее. Решил 5 примеров — все правильно. "
                    "Завтра попробую задачи из ФИПИ.",
                ]
                ingest_jobs: list[str] = []
                for i, user_msg in enumerate(lesson1, 1):
                    step(f"Сообщение {i}/{len(lesson1)}")
                    print(f"**Иван:** «{user_msg}»\n")
                    response, job_id, facts = await tutor.respond(user_msg)
                    print(f"**Recall дал AI-tutor'у {len(facts)} фактов:**")
                    print_recall_facts(facts)
                    print(f"\n**AI-tutor:** «{response}»")
                    print(f"\n  → ingest enqueued: job_id={job_id[:8]}…")
                    ingest_jobs.append(job_id)

                # ── ждём пока worker обработает все ingest jobs ────────
                hr("Ждём worker — он экстрагирует факты из L2")
                for jid in ingest_jobs:
                    body = await wait_for_job(http, jid, timeout_s=60)
                    candidates = body.get("result", {}).get(
                        "candidates_inserted", "?"
                    )
                    status = body["status"]
                    print(f"  → job {jid[:8]}…  {status}, candidates={candidates}")

                # сколько фактов в L2 после урока 1
                pg = PostgresAdapter(os.environ["DATABASE_URL"])
                await pg.connect()
                try:
                    rows = await pg.fetch(
                        "SELECT candidate_type, content, current_confidence "
                        "FROM l2_buffer "
                        "WHERE tenant_id=$1 AND user_id=$2 AND status='pending' "
                        "ORDER BY created_at",
                        TENANT, USER,
                    )
                finally:
                    await pg.close()
                print(f"\n**L2 buffer после урока 1: {len(rows)} pending кандидатов**")
                for r in rows[:8]:
                    print(f"- [{r['candidate_type']}] (conf "
                          f"{r['current_confidence']:.2f}) {r['content']}")
                if len(rows) > 8:
                    print(f"… и ещё {len(rows) - 8}")

                # ── Phase 3: trigger consolidation ─────────────────────
                hr("Триггер consolidation (POST /v1/consolidate)")
                cr = await http.post(f"{API_URL}/v1/consolidate",
                                      headers=auth_headers(),
                                      json={"user_id": USER}, timeout=10.0)
                cr.raise_for_status()
                cjob = cr.json()
                print(f"  → consolidation job: {cjob['job_id'][:8]}…")
                cresult = await wait_for_job(http, cjob["job_id"], timeout_s=120)
                print(f"  → status={cresult['status']}")
                if cresult["status"] == "done":
                    res = cresult["result"]
                    print(f"  → items_classified={res['items_classified']}, "
                          f"cost=${res['cost_usd']:.4f}")
                    print(f"  → counts: {res['counts']}")
                    if res.get('skills_proposed'):
                        print(f"  → skills_proposed: {res['skills_proposed']}")

                # ── Урок 2: AI должен помнить ──────────────────────────
                hr("День 12 — Урок 2: AI вспоминает контекст без подсказки")
                print("Иван возвращается через 11 дней. AI-tutor делает recall "
                      "и видит teaching hint из урока 1 — должен учесть стиль "
                      "обучения студента.\n")

                tutor2 = AITutor(http, openrouter, chat_id="lesson_2")
                lesson2 = [
                    "Хочу повторить производные. Напомни как мы прошлый раз начинали?",
                    "А что я там забыл по теории? Где у меня были сложности?",
                ]
                second_session_facts: list[list[dict]] = []
                for i, user_msg in enumerate(lesson2, 1):
                    step(f"Урок 2, сообщение {i}/{len(lesson2)}")
                    print(f"**Иван:** «{user_msg}»\n")
                    response, _, facts = await tutor2.respond(user_msg)
                    second_session_facts.append(facts)
                    print(f"**Recall дал AI-tutor'у {len(facts)} фактов:**")
                    print_recall_facts(facts)
                    print(f"\n**AI-tutor:** «{response}»")

                # ── итоговая аналитика ─────────────────────────────────
                hr("Итоги симуляции")

                # were inferred memories actually surfaced in lesson 2?
                inferred_seen = sum(
                    1 for batch in second_session_facts
                    for m in batch if _is_inferred(m)
                )
                onboarding_seen = sum(
                    1 for batch in second_session_facts
                    for m in batch if not _is_inferred(m)
                )
                print(f"**На уроке 2 AI получил из памяти:**")
                print(f"- {inferred_seen} вызовов inferred-фактов "
                      "(консолидированных из урока 1)")
                print(f"- {onboarding_seen} вызовов direct-фактов "
                      "(онбординг)")

                pg = PostgresAdapter(os.environ["DATABASE_URL"])
                await pg.connect()
                try:
                    new_rows = await pg.fetch(
                        "SELECT memory_type, content FROM memories "
                        "WHERE tenant_id=$1 AND user_id=$2 "
                        "AND source='inferred' "
                        "ORDER BY created_at",
                        TENANT, USER,
                    )
                finally:
                    await pg.close()

                if new_rows:
                    print(f"\n**Что Phase 3 добавил в долговременную память "
                          f"(из урока 1):**")
                    for r in new_rows:
                        print(f"- [{r['memory_type']}] «{r['content']}»")

                total_spent = (tutor.spent_usd + tutor2.spent_usd
                                + cresult["result"]["cost_usd"]
                                if cresult["status"] == "done" else 0.0)
                print(f"\n**Затрачено OpenRouter за симуляцию:** "
                      f"~${total_spent:.4f}")
            finally:
                await openrouter.close()

        return 0
    finally:
        # ── teardown infrastructure ─────────────────────────────────────
        print("\n---\n")
        print("**Teardown:** останавливаю API + worker, чищу БД")
        stop_proc(api_proc)
        stop_proc(worker_proc)
        await cleanup_db()
        print("Done.")


if __name__ == "__main__":
    rc = asyncio.run(main())
    sys.exit(rc)
