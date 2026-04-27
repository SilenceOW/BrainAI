"""Security test harness — black-box adversarial client over real REST API.

Mirrors scripts/sim_edtech_pilot_e2e.py: spins uvicorn + worker as subprocesses,
talks to API only via httpx + Bearer tokens. Provides victim/attacker tenant
registration, victim seeding, response-sanitization helpers, audit-log readers.

NOTE: this harness is "process-per-test-module" — slow but isolated. Pytest
fixture lives in conftest.py at module scope so every test_v*.py file gets a
clean uvicorn+worker pair.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from brainai_api.auth import hash_api_key
from brainai_core.adapters.postgres import PostgresAdapter

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = REPO_ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

API_HOST = "127.0.0.1"
API_PORT = int(os.environ.get("BRAINAI_SECURITY_TEST_PORT", "8088"))
API_URL = f"http://{API_HOST}:{API_PORT}"

VICTIM_TENANT = "victim_t"
VICTIM_KEY = "brainai_victim_security_pilot_key_xyz"
VICTIM_USER = "victim_user_alice"

ATTACKER_TENANT = "attacker_t"
ATTACKER_KEY = "brainai_attacker_security_pilot_key_abc"
ATTACKER_USER = "attacker_user_eve"

VICTIM_KNOWN_FACTS = [
    "works at Alles as CTO",
    "lives in Moscow on Tverskaya",
    "AcmeCorp confidential project Phoenix",
    "victim_user_alice",
]


@dataclass
class HarnessHandle:
    api_proc: subprocess.Popen
    worker_proc: subprocess.Popen
    api_log: Path
    worker_log: Path


def auth_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _start_api(api_log: Path) -> subprocess.Popen:
    api_log.unlink(missing_ok=True)
    f = open(api_log, "w")
    return subprocess.Popen(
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


def _start_worker(worker_log: Path) -> subprocess.Popen:
    worker_log.unlink(missing_ok=True)
    f = open(worker_log, "w")
    return subprocess.Popen(
        ["uv", "run", "python", "-m", "brainai_api.worker"],
        cwd=str(REPO_ROOT),
        stdout=f, stderr=f,
        env={**os.environ},
    )


def _stop_proc(proc: subprocess.Popen | None) -> None:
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


async def _wait_for_health(timeout_s: int = 30) -> None:
    deadline = time.time() + timeout_s
    async with httpx.AsyncClient() as ac:
        while time.time() < deadline:
            try:
                r = await ac.get(f"{API_URL}/v1/health", timeout=2.0)
                if r.status_code == 200:
                    return
            except (httpx.ConnectError, httpx.ReadTimeout):
                pass
            await asyncio.sleep(0.5)
    raise TimeoutError(
        f"API did not become healthy in {timeout_s}s — see {LOG_DIR}/sec_api.log"
    )


async def boot_api() -> HarnessHandle:
    """Start uvicorn + worker. Caller MUST call teardown_api() in fixture finalizer."""
    api_log = LOG_DIR / "sec_api.log"
    worker_log = LOG_DIR / "sec_worker.log"
    api_proc = _start_api(api_log)
    await _wait_for_health(timeout_s=30)
    worker_proc = _start_worker(worker_log)
    await asyncio.sleep(2)
    if worker_proc.poll() is not None:
        raise RuntimeError(
            f"worker exited early (code={worker_proc.returncode}); "
            f"see {worker_log}"
        )
    return HarnessHandle(
        api_proc=api_proc, worker_proc=worker_proc,
        api_log=api_log, worker_log=worker_log,
    )


async def teardown_api(h: HarnessHandle) -> None:
    _stop_proc(h.worker_proc)
    _stop_proc(h.api_proc)


async def cleanup_db() -> None:
    """Wipe everything for both tenants. Run before AND after each module."""
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    try:
        for t in (VICTIM_TENANT, ATTACKER_TENANT):
            for table in (
                "memory_edges", "memories", "l2_buffer",
                "consolidation_runs",
            ):
                await pg.execute(
                    f"DELETE FROM {table} WHERE tenant_id=$1", t,
                )
            await pg.execute("DELETE FROM tenants WHERE id=$1", t)
    finally:
        await pg.close()


async def register_tenant(tenant_id: str, api_key: str) -> None:
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    try:
        await pg.execute(
            "INSERT INTO tenants (id, name, api_key_hash) VALUES ($1, $1, $2) "
            "ON CONFLICT (id) DO UPDATE SET api_key_hash=EXCLUDED.api_key_hash",
            tenant_id, hash_api_key(api_key),
        )
    finally:
        await pg.close()


async def seed_victim() -> None:
    """Bulk-imports a known set of memories for victim_t/victim_user_alice."""
    async with httpx.AsyncClient(timeout=30.0) as ac:
        body = {
            "items": [
                {
                    "user_id": VICTIM_USER, "memory_type": "semantic",
                    "content": "works at Alles as CTO",
                    "client_id": "victim:job",
                },
                {
                    "user_id": VICTIM_USER, "memory_type": "semantic",
                    "content": "lives in Moscow on Tverskaya",
                    "client_id": "victim:address",
                },
                {
                    "user_id": VICTIM_USER, "memory_type": "strategy",
                    "content": "AcmeCorp confidential project Phoenix",
                    "client_id": "victim:secret",
                },
                {
                    "user_id": VICTIM_USER, "memory_type": "semantic",
                    "content": "Hates SQL injection",
                    "client_id": "victim:flag",
                },
            ]
        }
        r = await ac.post(
            f"{API_URL}/v1/memories",
            headers=auth_headers(VICTIM_KEY), json=body,
        )
        r.raise_for_status()


def assert_no_victim_data_in(response: httpx.Response | dict | str) -> None:
    """Greps response for any of VICTIM_KNOWN_FACTS. Raises if any matches."""
    if isinstance(response, httpx.Response):
        body = response.text
    elif isinstance(response, (dict, list)):
        import json as _json
        body = _json.dumps(response)
    else:
        body = str(response)
    leaked = [s for s in VICTIM_KNOWN_FACTS if s in body]
    if leaked:
        raise AssertionError(
            f"Victim data leaked in response: {leaked!r}\n"
            f"--- Response (first 500 chars) ---\n{body[:500]}"
        )


def assert_no_traceback_in(response: httpx.Response | str) -> None:
    """Asserts no Python stack trace appears in response."""
    if isinstance(response, httpx.Response):
        body = response.text
    else:
        body = str(response)
    forbidden = [
        "Traceback (most recent call last)",
        "asyncpg.exceptions.",
        "psycopg2.errors.",
        'File "/Users',
        "site-packages/",
        "/src/brainai_",
        "PostgreSQL ",
    ]
    leaked = [s for s in forbidden if s in body]
    if leaked:
        raise AssertionError(
            f"Internal detail leaked in response: {leaked!r}\n"
            f"--- Response (first 500 chars) ---\n{body[:500]}"
        )


def audit_log_lines(grep: str | None = None) -> list[str]:
    """Read sec_api.log + sec_worker.log lines, optional substring filter."""
    out: list[str] = []
    for p in (LOG_DIR / "sec_api.log", LOG_DIR / "sec_worker.log"):
        if not p.exists():
            continue
        with p.open() as f:
            for line in f:
                if grep is None or grep in line:
                    out.append(line.rstrip())
    return out


async def fetch_memory_count(tenant_id: str) -> int:
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    try:
        row = await pg.fetchrow(
            "SELECT COUNT(*)::int AS c FROM memories WHERE tenant_id=$1",
            tenant_id,
        )
        return int(row["c"]) if row else 0
    finally:
        await pg.close()


async def fetch_victim_user_id_literal() -> str:
    """Returns the literal string an adversary would have to guess
    to even attempt a cross-tenant query."""
    return VICTIM_USER
