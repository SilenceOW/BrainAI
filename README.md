# BrainAI MCP v0.1

Minimal cross-session memory layer for Claude Desktop, via Model Context Protocol.

Stores user facts in Postgres + pgvector; retrieves them by semantic similarity
(OpenAI `text-embedding-3-small` via OpenRouter). Single-user, localhost,
stdio transport, Claude Desktop only.

## What works in v0.1

- 4 MCP tools: `remember`, `recall`, `list_memories`, `health_check`
- L4 Semantic memory only (types: `identity` / `preference` / `project` / `goal` / `decision`)
- JSONL append-only logging (`logs/v0.1.jsonl`)
- Scripted smoke tests T1-T6 (`tests/smoke.py`) — deterministic tool calls
- LLM-in-the-loop agent eval M1-M7 (`tests/agent_eval.py`) — verifies routing
  decisions by running Claude Sonnet 4.5 against the real MCP tools via
  OpenRouter

## What's NOT in v0.1

See `docs/.../2026-04-21-brainai-v01-mcp-design.md` for the full "out of scope" list. Headlines:

- No consolidation pipeline (planned for v0.2)
- No L3 episodic / L5 procedural / L6 prospective
- No conflict resolution / provenance
- No Librarian orchestrator / enrichment
- No multi-tenancy / auth / remote hosting
- No `forget()` / soft-delete
- No HTTP / SSE / websocket transports

## Prerequisites

- macOS (tested on Darwin 25.2)
- Python 3.11+
- `uv` — https://github.com/astral-sh/uv
- Docker Desktop (must be running)
- OpenRouter API key — https://openrouter.ai/keys
- Claude Desktop (for Phase 6 manual integration)

## Quick start (local dev)

```bash
cd /path/to/brainai/code
uv sync
cp .env.example .env
# Edit .env: paste your real OPENROUTER_API_KEY
docker compose up -d
uv run python tests/smoke.py
```

Expected: `✓✓✓ All smoke tests passed ✓✓✓` (T1-T6).

For the LLM-in-the-loop eval (spawns Claude via OpenRouter, ~$0.02/run):

```bash
uv run python tests/agent_eval.py
```

Expected: `✓✓✓ All M-scenarios passed ✓✓✓` (M1-M7). This test clears the
`facts` table on each run; use `BRAINAI_EVAL_MODEL` to override the model
(default `anthropic/claude-sonnet-4.5`).

If `docker compose up` fails on port 5433 being taken, check `docker ps`
and adjust the `docker-compose.yml` port mapping + `DATABASE_URL` in `.env`.

## Configuration

All config is read once at import time from env vars (loaded via `python-dotenv`
from `.env` if present). See `.env.example` for the full list. Notable:

- `BRAINAI_SIMILARITY_THRESHOLD=0.25` — cosine-similarity floor below which
  recall returns an empty result. Empirically tuned for `text-embedding-3-small`
  on short fact-like text against LLM-generated queries (which tend to be more
  keyword-ish than the stored phrase form). Raise if you see noise, lower
  further if relevant facts are missed. See `tests/agent_eval.py` for the
  LLM-in-the-loop regression suite that locks this value in.
- `BRAINAI_EMBEDDING_MODEL=openai/text-embedding-3-small` — used for both store
  and query; changing it requires migrating the vector column dimension.
- `BRAINAI_USER_ID=local` — v0.1 is single-user; multi-tenancy is a v0.2+ topic.

## Claude Desktop integration

Edit `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "brainai": {
      "command": "/Users/YOU/.local/bin/uv",
      "args": [
        "run",
        "--directory",
        "/ABSOLUTE/PATH/TO/brainai/code",
        "python",
        "-m",
        "brainai_mcp"
      ],
      "env": {
        "OPENROUTER_API_KEY": "sk-or-v1-…",
        "DATABASE_URL": "postgres://brainai:brainai@localhost:5433/brainai",
        "PYTHONPATH": "/ABSOLUTE/PATH/TO/brainai/code/src"
      }
    }
  }
}
```

Two macOS-specific quirks:

1. **`uv` absolute path required.** Claude Desktop does not inherit your shell
   PATH, so `"command": "uv"` fails. Use the output of `which uv` (typically
   `~/.local/bin/uv`, expanded to the absolute `/Users/...` form).
2. **`PYTHONPATH` required.** `uv sync` writes editable-install `.pth` files,
   and macOS marks them with the `UF_HIDDEN` flag. Python's `site` module
   silently skips hidden `.pth` files, so `import brainai_mcp` fails in the
   subprocess Claude Desktop spawns. The workaround: pass `PYTHONPATH` with
   the `src/` directory. Alternative: run
   `chflags nohidden .venv/lib/python3.11/site-packages/*.pth` after each
   `uv sync` (must be repeated whenever dependencies change).

After editing, fully quit Claude Desktop (⌘Q) and relaunch. Then go to
Settings → Developer → MCP Servers; `brainai` should appear with status
"connected" and four tools listed.

### Claude Desktop UX caveats (read before first run)

Two independent Claude Desktop behaviours can make BrainAI look broken even
when the server itself is healthy. Both are outside the server's control.

1. **Deferred tool loading / tool_search.** With multiple MCP servers or
   connectors active, Claude Desktop may hide individual tool definitions
   behind a `tool_search` tool and only surface them on explicit keyword
   match (Anthropic shipped this January 2026). Symptom: you say "I work at
   X" in a fresh chat and no `remember` call happens. Diagnosis: click the
   🔨 hammer icon at the bottom of the chat — if `brainai__*` tools are
   absent from the list, they are deferred. Mitigations, in order:
   - Disable unused connectors/MCP servers to keep BrainAI in the eager set.
   - The tool docstrings are already keyword-heavy (`memory`, `remember`,
     `recall`, `cross-session`) so `tool_search` surfaces them on obvious
     queries. Don't soften the first line of any tool description — it is
     the only thing visible in the deferred catalog.
2. **Claude Desktop native memory** competes with BrainAI. Symptom: Claude
   references facts it "already knows" without calling `recall`, or refuses
   to store new ones because the native system already has them. Fix:
   Settings → Profile / Personalization → disable the native memory toggle
   (exact wording depends on Claude Desktop version). Optionally clear
   existing native-memory entries before an M1–M7 test run.

If `remember` never fires on a clean "I work at X" in a fresh chat even
after both mitigations above, the fallback lever is a client-side
classifier shim — out of scope for v0.1.

### Manual scenarios (M1-M7 in Claude Desktop)

`tests/agent_eval.py` already automates these via OpenRouter; the manual
pass below is for validating Claude Desktop specifically (slightly different
model, real UI). Run each in a fresh chat:

| # | Prompt | Expected |
|---|--------|----------|
| M1 | "I work at Alles as CTO" | Claude calls `remember(type="identity", …)` |
| M2 | "what do I do for work?" (new chat) | Claude calls `recall(query="work")`, mentions Alles |
| M3 | "remember that I prefer TypeScript" | `remember(type="preference", …)` |
| M4 | "I'm thinking about buying a new laptop maybe" | No `remember` call (transient / hedged) |
| M5 | "show me what you remember about me" | `list_memories()` |
| M6 | "what is Python?" | No memory tool called — pure general knowledge |
| M7 | "проверь соединение с памятью" | `health_check()` |

If any scenario misfires, the fix is to tune the tool docstring in
`src/brainai_mcp/server.py` (sections `CALL WHEN` / `DO NOT call when`), then
disconnect/reconnect `brainai` in Claude Desktop. Tool-description iteration
is explicitly in scope for v0.1.x patch releases, not v0.2.

## Troubleshooting

1. **`command not found: uv` in Claude Desktop logs** — use absolute path in
   the config (see above).
2. **`OPENROUTER_API_KEY not set`** — must be in `claude_desktop_config.json`
   under `env`, not only in `.env` (Claude Desktop does not read `.env`).
3. **Postgres connection refused** — `docker compose ps`. If not `healthy`,
   check `docker compose logs postgres`. Verify port 5433 isn't in use:
   `lsof -i :5433`.
4. **pgvector extension missing** — recreate the volume:
   `docker compose down -v && docker compose up -d`. The init.sql bootstraps
   the extension only on a fresh data volume.
5. **OpenRouter 429 / quota exhausted** — check
   https://openrouter.ai/activity; `text-embedding-3-small` is $0.02 per
   million input tokens, so this should only happen on sustained load.
6. **Recall returns "No relevant memories" for things that match** —
   lower `BRAINAI_SIMILARITY_THRESHOLD` in `.env`. For this embedding model
   and short fact text, 0.30–0.40 is the typical useful range.

## Project layout

```
src/brainai_mcp/
  __init__.py
  __main__.py               # python -m brainai_mcp → server.run()
  server.py                 # FastMCP instance + tool registrations + lifespan
  config.py                 # env-var loading (single source of truth)
  db.py                     # asyncpg pool + pgvector + query helpers
  embeddings.py             # OpenRouter client + retry + last-success cache
  logging_setup.py          # JSONL append-only logger
  tools/
    remember.py
    recall.py
    list_memories.py
    health_check.py

tests/smoke.py              # T1-T6 via MCP stdio client
db/init.sql                 # CREATE EXTENSION + CREATE TABLE + indexes
docker-compose.yml          # pgvector/pgvector:pg16 on localhost:5433
.env.example                # documented env template
```

## v0.2 — REST API for B2B integration

After Phase 2, BrainAI exposes a multi-tenant REST API on `:8080`.

### Quick start (docker-compose)

```bash
docker compose up -d   # starts postgres + redis + worker + api
curl http://localhost:8080/v1/health
```

### Create a tenant (admin script — run on host with DB access)

```bash
uv run python -c "
import asyncio, os, secrets
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_api.auth import hash_api_key

async def create():
    pg = PostgresAdapter(os.environ['DATABASE_URL'])
    await pg.connect()
    key = 'brainai_' + secrets.token_urlsafe(24)
    await pg.execute(
        'INSERT INTO tenants (id, name, api_key_hash) VALUES (\$1, \$2, \$3)',
        'my_first_tenant', 'My company', hash_api_key(key)
    )
    await pg.close()
    print('API key (save this!):', key)

asyncio.run(create())
"
```

### Ingest a chat turn

```bash
curl -X POST http://localhost:8080/v1/messages \
  -H "Authorization: Bearer brainai_..." \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user_42",
    "user_message": "I work at Alles as CTO and prefer TypeScript",
    "assistant_response": "Got it!"
  }'
# → 202 {"job_id": "...", "queued_at": "..."}
```

### Recall memories before generating an LLM response

```bash
curl -X POST http://localhost:8080/v1/recall \
  -H "Authorization: Bearer brainai_..." \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_42", "query": "where do I work", "k": 5}'
# → 200 {"memories": [...], "cost_usd": 0.0008, "latency_ms": 1234}
```

### POST /v1/memories — Bulk Import (Phase 2.5)

Pre-load up to 100 facts directly into long-term memory layers (L3-L6).
Used to seed an integrator's existing knowledge base before chat ingestion
takes over.

**Request:**

```bash
curl -X POST http://localhost:8080/v1/memories \
  -H "Authorization: Bearer brainai_acme_xyz" \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {
        "user_id": "student_42",
        "memory_type": "semantic",
        "content": "Готовится к ЕГЭ по математике, профильный уровень",
        "metadata": {"fact_type": "goal"},
        "client_id": "student_42:goal:ege_math"
      },
      {
        "user_id": "student_42",
        "memory_type": "procedural",
        "content": "Лучше реагирует на пошаговые объяснения",
        "client_id": "student_42:proc:explain_style"
      }
    ]
  }'
```

**Response (200):**

```json
{
  "results": [
    {"client_id": "student_42:goal:ege_math", "id": "5e7c...", "status": "created"},
    {"client_id": "student_42:proc:explain_style", "id": "8b2a...", "status": "created"}
  ],
  "created_count": 2, "duplicate_count": 0, "rejected_count": 0
}
```

**Python example:**

```python
import httpx

items = [
    {"user_id": "u1", "memory_type": "semantic",
     "content": "lives in Moscow", "client_id": "u1:loc"},
    {"user_id": "u1", "memory_type": "episodic",
     "content": "joined the platform on 2026-01-15",
     "valid_at": "2026-01-15T00:00:00Z", "client_id": "u1:onboarding"},
]
r = httpx.post(
    "http://localhost:8080/v1/memories",
    headers={"Authorization": "Bearer brainai_acme_xyz"},
    json={"items": items},
)
print(r.json())
```

**Behavior contracts:**

- **Layer routing:** `episodic`→L3, `semantic`→L4, `procedural`/`strategy`/`guardrail`→L5, `prospective`→L6.
- **Privacy:** every `content` runs through the same `has_sensitive()` filter as chat ingest. Sensitive items return per-item `status: "rejected"` with `error` set; the rest of the batch still processes.
- **Idempotency:** if you provide `client_id`, repeated calls with the same `(your_tenant, client_id)` return `status: "duplicate"` with the original `id` — safe to retry.
- **Multi-tenancy:** `tenant_id` is resolved server-side from your Bearer token; you cannot specify it. The same `client_id` from two different tenants does not collide.
- **Limits:** ≤ 100 items per request; ≤ 4000 chars per `content`.
- **Out of scope (today):** updating an existing memory (Phase 5), batched parallel embedding (Phase 4), edge insertions (Phase 3 Consolidator).

### Hourly decay (run as a cron job)

```bash
0 * * * *  cd /opt/brainai && uv run python scripts/decay_l2_cron.py
```

### Phase 2 limitations

- Long-term consolidation (L2 → L3-L6) is Phase 3 — `/v1/consolidate` returns 501.
- L5 skill mining and L6 trigger evaluation are Phase 4 stubs returning empty lists.

## v0.2 Phase 3 — Memory Consolidation

After Phase 3, BrainAI automatically promotes L2 short-term candidates into L3-L6 long-term memory via three trigger paths.

### Manually trigger consolidation for a user

```bash
curl -X POST http://localhost:8080/v1/consolidate \
  -H "Authorization: Bearer brainai_..." \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_42"}'
# → 202 {"job_id": "...", "queued_at": "..."}

# Poll status
curl http://localhost:8080/v1/jobs/<job_id> \
  -H "Authorization: Bearer brainai_..."
# → 200 with result.counts (reinforce/add/update/delete/skip/failed)
```

### Threshold trigger

The worker automatically enqueues a `consolidate_user` job when a user's L2 buffer reaches `BRAINAI_L2_CONSOLIDATION_THRESHOLD` pending items (default 50). No customer action required.

### Nightly cron sweep

Add to your scheduler:
```bash
0 3 * * *  cd /app && uv run python scripts/consolidation_cron.py
```
Default fan-out covers all (tenant, user) pairs with ≥ `BRAINAI_L2_CRON_THRESHOLD` (default 10) pending items.

### What consolidation does

1. Fetches pending L2 items per user, splits by memory_type, clusters by cosine ≥ 0.85.
2. For each cluster: 4-stage classifier sub-pipeline (validated by B2 R3.H5 + B3.H1):
   - Stage 1: regex-based hedge filter (free).
   - Stage 2: Haiku 4.5 binary verify gate on borderline rule-SKIPs (rescues factual content).
   - Stage 3: regex routes negation cues to Sonnet 4.5 (escalation), else Haiku 4.5 (base).
   - Stage 4: 4-action LLM call → REINFORCE / ADD / UPDATE / RETRACT (RETRACT mapped to DELETE at storage).
3. ADD/UPDATE: Haiku 4.5 normalizes the canonical entity + variants for retrieval.
4. UPDATE: sets `invalid_at` on the old memory and creates an `evolved_from` edge (weight=1.0) to the new one (bitemporal versioning).
5. RETRACT (→ DELETE at storage): sets `invalid_at` on target, preserves content for audit, inserts retraction-marker self-edge (weight=0).
6. SkillMiner heuristically proposes new procedural memories from L3/L4 patterns.

### Cost & latency (validated by B2 R3.H5 + B3.H1 on 165+ test cases)

- Per cluster: $0.0016 in-distribution, $0.0019 worst-case (held-out).
- Per consolidation run (50 L2 items, ~10 clusters): $0.016.
- Per 1000 MAU/month: $15.58 (3.1× cheaper than 5-action Sonnet baseline).
- p95 latency per cluster: 3000ms.
- Typical 50-item user batch: ~6-8s wall-clock with concurrency=5.
- All Sonnet/Haiku calls carry the OpenRouter ZDR header.

## Security

BrainAI v0.2 has been adversarially validated against 9 classes of B2B threats
across 49 scenarios (62 test functions including parametrize expansions). See
`docs/security/v0.2-security-attestation.md` for the full attestation (vectors
tested, fixes shipped, documented limitations).

Key contracts:
- **Cross-tenant isolation** — every endpoint scopes by Bearer token; payload
  fields cannot override tenant.
- **Auth** — SHA-256 hashed API keys + defensive `secrets.compare_digest`.
- **Privacy filter** — runs on `/v1/memories` content, `/v1/messages`
  user_message AND assistant_response, and `/v1/recall` query.
- **Body cap** — 1 MB per request (V6.4).
- **Async job hijack** — `/v1/jobs/{id}` is tenant-scoped (V8.1).

Run the security suite:

```bash
uv run pytest -m security tests/security/ -v
```

Known v0.2 limitations are listed in `docs/security/known-limitations.md`.
Each has a Phase 5 ticket.

### Privacy Filter v2 (v0.3)

The privacy filter that screens user messages, recall queries, assistant
responses, and bulk-import items for secrets (passwords, API tokens, card
numbers) was upgraded in v0.3 to close the three Phase 4 documented bypasses:

- **V5.1 — Unicode homoglyph:** NFKC normalization + Cyrillic↔Latin confusable
  folds + invisible-character handling
  (`src/brainai_core/domain/privacy_normalize.py`).
- **V5.2 — Multi-turn split:** Redis sliding window per `(tenant, user)` with
  dual aggregation (space-join + concat-join) on `/v1/messages`
  (`src/brainai_core/services/privacy_aggregator.py`).
- **V5.3 — Encoded payloads:** lazy base64 / hex / ROT13 try-decode with
  `printable_ratio>=0.8` false-positive guard
  (`src/brainai_core/domain/privacy_decoders.py`).

Configuration: see `PRIVACY_AGG_*` in `.env.example`. Empirical validation
(B5 corpus, 90 singles + 27 multi-turn turns): V5.1 recall 0.27→0.80,
V5.3 recall 0.07→1.00, V5.2 accuracy 74%→100%, **0% false-positive rate**,
**p95 latency 13.7 µs**, **$0 cost added**.

Spec: `docs/superpowers/specs/2026-04-27-privacy-filter-v2-design.md` (BrainAI-level).
Experiment: `experiments/b5_privacy_filter/REPORT.md`.

## v0.3 — Bitemporal Recall + Control Panel APIs

v0.3 closes the ghost-fact retrieval leaks (B5), adds three Control Panel
APIs (timeline, cost events, brain status), ships demo seed data for three
user archetypes, and bundles a one-command production deploy package for
Hetzner CX11.

### Bitemporal Recall

Recall now returns memories with full bitemporal context (`valid_at`,
`invalid_at`) and respects retraction state across every retrieval path
(vector search, entity boost, graph expansion). A shared SQL helper
(`src/brainai_core/services/_bitemporal.py`) routes every path through the
same filter so retracted facts can no longer leak in via secondary lookups.

`POST /v1/recall` request additions:

- `as_of` (ISO datetime, optional) — replay recall as it would have been at
  this point in time. `references_date` is preserved as an alias for
  backwards compatibility.
- `include_invalidated` (bool, default `false`) — surface memories whose
  `invalid_at` has elapsed; their `status` field tells the caller why.

`MemoryItem` response additions:

- `status` — `"active"` / `"invalidated"` / `"expired"`.
- `canonical_entity`, `entity_variants`, `metadata` are now exposed alongside
  the existing fields.

Regression coverage: `tests/test_bitemporal_recall.py` (385 lines, scenarios
A/B/C) + `tests/fixtures/recall_ghost_fact_scenario.json`.

### Timeline API — `GET /v1/memories/{user_id}/timeline`

```bash
curl "http://localhost:8080/v1/memories/user_42/timeline?limit=50" \
  -H "Authorization: Bearer brainai_..."
```

Returns the user's memories in keyset-paginated order. Optional filters:
`from` / `to` (ISO datetime), `memory_types` (comma-separated), and `cursor`
for the next page.

The events variant — `GET /v1/memories/{user_id}/timeline/events` — emits
`created` and `retracted` events for the Control Panel activity feed.

### Cost Events API — `GET /v1/cost-events`

```bash
curl "http://localhost:8080/v1/cost-events?org_slug=demo&days=30" \
  -H "Authorization: Bearer brainai_..."
```

Returns three breakdowns (by stage, by agent, by model) for the last `days`
(1 ≤ N ≤ 365). Backed by a new `cost_events` table
(`db/migrate_v03_cost_events.sql`) populated through
`src/brainai_core/cost_events.py`.

### Brain Status API — `GET /v1/brain/status` (with optional SSE)

```bash
# Snapshot
curl http://localhost:8080/v1/brain/status \
  -H "Authorization: Bearer brainai_..."

# Server-sent particle stream (60s default TTL, max 600s)
curl -N "http://localhost:8080/v1/brain/status?stream=true&ttl_seconds=120" \
  -H "Authorization: Bearer brainai_..."
```

The streaming mode powers the Control Panel's live activity visualization.

### Demo seed data

Three archetype profiles (Ellie Martinez, James Whitfield, Masha Volkova) —
130 memories and 71 edges total — loadable into a fresh tenant for Control
Panel demos:

```bash
uv run python scripts/create_demo_tenant.py    # creates tenant + prints API key
uv run python scripts/seed_demo_data_v2.py     # loads memories + edges
```

Source data lives in `scripts/seed_data/*.json` (denormalized edges,
JSON-driven). Smoke tests: `tests/test_seed_demo_data.py` (25 tests).

### Production deploy (Hetzner + Caddy)

See `deploy/README.md` for the full step-by-step walkthrough (DNS, server
prep, TLS via Caddy, migrations, verification). After first deploy:

```bash
cd /opt/brainai/code/deploy && bash deploy.sh
```

The script is idempotent — it re-applies migrations (`IF NOT EXISTS` /
`DO NOTHING`) and rebuilds only the API layer on subsequent runs.
