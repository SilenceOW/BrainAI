# BrainAI — Production Deploy on Hetzner CX11

Target: `https://api.brain-ai.space` → `185.185.142.8`  
Stack: FastAPI + PostgreSQL (pgvector) + Redis + Caddy (TLS auto)

---

## Prerequisites

- Hetzner CX11 running Ubuntu 22.04 (or 24.04)
- Domain `api.brain-ai.space` with DNS A record pointing to `185.185.142.8` (must be done **before** step 5 so Caddy can get the Let's Encrypt cert)

---

## Step 1 — DNS setup

At your DNS provider, create:

| Type | Name               | Value            | TTL  |
|------|--------------------|------------------|------|
| A    | api.brain-ai.space | 185.185.142.8    | 300  |

Wait for propagation (~1–5 min for TTL 300). You can verify:

```bash
dig +short api.brain-ai.space
# should print: 185.185.142.8
```

---

## Step 2 — Server prep

SSH into the server:

```bash
ssh root@185.185.142.8
```

Install Docker (includes the Compose plugin):

```bash
curl -fsSL https://get.docker.com | sh
# Verify
docker --version
docker compose version
```

---

## Step 3 — Get the code onto the server

### Option A: Git clone (preferred — if code is pushed to GitHub)

```bash
mkdir -p /opt/brainai
cd /opt/brainai
git clone --branch feat/v03-bitemporal-recall https://github.com/YOUR_ORG/brainai.git code
```

Replace `YOUR_ORG/brainai` with the actual GitHub repo. If the repo is private, either use a deploy key or HTTPS with a personal access token:

```bash
git clone --branch feat/v03-bitemporal-recall \
  https://<TOKEN>@github.com/YOUR_ORG/brainai.git code
```

### Option B: rsync from local (if code hasn't been pushed to GitHub yet)

On **your local Mac**, from the root of the project:

```bash
bash code/deploy/rsync-from-local.sh
```

This syncs `code/` to `/opt/brainai/code/` on the server, skipping `.git`, `.venv`, `logs/`, `experiments/`, and local `.env` files.

---

## Step 4 — Configure environment

```bash
cd /opt/brainai/code/deploy
cp .env.prod.example .env.prod
nano .env.prod   # or vim, your preference
```

Mandatory values to change:

| Variable            | Action                                                      |
|---------------------|-------------------------------------------------------------|
| `POSTGRES_PASSWORD` | Generate: `openssl rand -base64 32`                        |
| `DATABASE_URL`      | Replace `CHANGE_ME_strong_random_password` with same value |
| `OPENROUTER_API_KEY`| Paste your key from openrouter.ai                          |

Everything else can stay at the example defaults for a first deploy.

---

## Step 5 — First deploy

```bash
cd /opt/brainai/code/deploy
bash deploy.sh
```

What this does:
1. Pulls latest code (via `git pull --rebase`)
2. Builds the API Docker image
3. Starts all 4 containers: `postgres`, `redis`, `api`, `caddy`
4. Waits for postgres healthcheck to pass
5. Applies all 7 DB migration SQL files in order
6. Polls `http://localhost:8080/v1/health` until the API is up
7. Prints next steps

Caddy will issue a Let's Encrypt TLS certificate automatically on first request to port 80. This takes 10–30 seconds. **DNS must be propagated before this happens.**

---

## Step 6 — Seed data (first deploy only)

After deploy.sh finishes, run:

```bash
cd /opt/brainai/code/deploy

# Create a demo tenant + get an API key
docker compose --env-file .env.prod -f docker-compose.prod.yml exec api \
  uv run python scripts/create_demo_tenant.py

# Optional: load demo memories
docker compose --env-file .env.prod -f docker-compose.prod.yml exec api \
  uv run python scripts/seed_demo_data.py
```

**Important:** `create_demo_tenant.py` prints an API key. Copy it — you will not see it again.

---

## Step 7 — Verify

```bash
# HTTP health (should redirect to HTTPS or return 200)
curl http://api.brain-ai.space/v1/health

# HTTPS health (after Caddy gets the cert)
curl https://api.brain-ai.space/v1/health
# Expected: {"status":"ok"} or similar
```

---

## Step 8 — Vercel environment variables

In the Vercel dashboard for the BrainAI web project, add:

| Variable                  | Value                              |
|---------------------------|------------------------------------|
| `NEXT_PUBLIC_API_BASE_URL`| `https://api.brain-ai.space`       |
| `BRAINAI_API_TOKEN`       | `<API key from create_demo_tenant.py>` |

Trigger a redeploy (or push a commit). The Next.js proxy at `/api/proxy/v1/*` will now route to the Hetzner server.

---

## Step 9 — Re-deploys

For all future deploys (after pushing new commits to the branch):

```bash
cd /opt/brainai/code/deploy
bash deploy.sh
```

The script is idempotent — it re-applies migrations (which use `IF NOT EXISTS` / `DO NOTHING`) and rebuilds only the API layer.

---

## Troubleshooting

### DNS not propagated → Caddy ACME challenge fails

Symptom: `docker compose logs caddy` shows `no such host` or `SERVFAIL`.

Fix:
```bash
dig +short api.brain-ai.space   # must show 185.185.142.8
# If not, wait and retry. TTL 300 = up to 5 min.
```

### Port 80 or 443 already in use

```bash
ss -tlnp | grep -E ':80|:443'
# Kill whatever is holding the port, then:
docker compose --env-file .env.prod -f docker-compose.prod.yml restart caddy
```

### pgvector extension missing / migrations fail

Symptom: `could not open extension control file` or `function vector_in not found`.

Fix: make sure the image is `pgvector/pgvector:pg16` (not plain `postgres:16`). The dev compose file already uses this image, as does the prod compose.

```bash
docker compose --env-file .env.prod -f docker-compose.prod.yml images postgres
# Should show: pgvector/pgvector:pg16 (or pg16-*-bookworm)
```

### API container exits immediately

```bash
docker compose --env-file .env.prod -f docker-compose.prod.yml logs api
```

Common causes:
- `DATABASE_URL` has wrong password or hostname — make sure `.env.prod` has `@postgres:5432` (Docker network hostname), not `localhost`.
- `OPENROUTER_API_KEY` is missing or blank.
- Python import error — rebuild: `docker compose --env-file .env.prod -f docker-compose.prod.yml build --no-cache api`

### Redis OOM

The compose file sets `maxmemory 256mb` with `allkeys-lru` eviction. On CX11 (2 GB RAM) this is safe. Bump if you upgrade the instance.

### Check which migrations were applied

```bash
docker compose --env-file .env.prod -f docker-compose.prod.yml exec postgres \
  psql -U brainai -d brainai -c "\dt"
```

The 7 migration files create/modify these tables (in order):
1. `init.sql` — core schema (memories, entities, embeddings)
2. `init_v02.sql` — L2 buffer, consolidation queue
3. `migrate_v01_to_v02.sql` — data model upgrade
4. `migrate_v02_add_tenancy.sql` — tenants table, foreign keys
5. `migrate_v02_phase25_client_id.sql` — client_id column on memories
6. `migrate_v02_phase3_consolidator.sql` — consolidation log/state tables
7. `migrate_v03_cost_events.sql` — cost tracking table

### View live logs

```bash
# All services
docker compose --env-file .env.prod -f docker-compose.prod.yml logs -f

# API only
docker compose --env-file .env.prod -f docker-compose.prod.yml logs -f api

# Caddy (TLS cert status)
docker compose --env-file .env.prod -f docker-compose.prod.yml logs -f caddy
```

### Restart a single service

```bash
docker compose --env-file .env.prod -f docker-compose.prod.yml restart api
```

### Full teardown (destroys data — destructive!)

```bash
docker compose --env-file .env.prod -f docker-compose.prod.yml down -v
# -v removes named volumes (postgres_data etc.) — all data will be gone
```

---

## File map

```
code/deploy/
├── docker-compose.prod.yml   # 4-service production compose
├── Dockerfile.api            # Multi-stage Python 3.12 + uv build
├── Caddyfile                 # HTTPS reverse proxy config
├── .env.prod.example         # All env vars (copy → .env.prod)
├── deploy.sh                 # One-command deploy + migrate script
├── rsync-from-local.sh       # Sync code from Mac when no GitHub push
└── README.md                 # This file
```
