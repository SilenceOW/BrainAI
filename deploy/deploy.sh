#!/usr/bin/env bash
# deploy.sh — run from /opt/brainai/code/deploy on the Hetzner server.
# Usage: bash deploy.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
COMPOSE="docker compose --env-file ${SCRIPT_DIR}/.env.prod -f ${SCRIPT_DIR}/docker-compose.prod.yml"

# ── Sanity checks ─────────────────────────────────────────────────────────────
if [[ ! -f "${SCRIPT_DIR}/.env.prod" ]]; then
  echo "ERROR: ${SCRIPT_DIR}/.env.prod not found."
  echo "  cp ${SCRIPT_DIR}/.env.prod.example ${SCRIPT_DIR}/.env.prod"
  echo "  Then edit secrets (POSTGRES_PASSWORD, OPENROUTER_API_KEY)."
  exit 1
fi

# ── Pull latest code ──────────────────────────────────────────────────────────
echo "==> Pulling latest code..."
git -C "${CODE_DIR}" pull --rebase

# ── Build API image ───────────────────────────────────────────────────────────
echo "==> Building API image..."
${COMPOSE} build api

# ── Bring up all services ─────────────────────────────────────────────────────
echo "==> Starting services..."
${COMPOSE} up -d

# ── Wait for Postgres ─────────────────────────────────────────────────────────
echo "==> Waiting for postgres to be ready..."
until ${COMPOSE} exec -T postgres pg_isready -U brainai -d brainai > /dev/null 2>&1; do
  printf "."
  sleep 2
done
echo " ready."

# ── Apply migrations (idempotent — each file uses IF NOT EXISTS / DO NOTHING) ─
echo "==> Applying database migrations..."

# Ordered list matching docker-compose.yml entrypoint order
MIGRATION_FILES=(
  "${CODE_DIR}/db/init.sql"
  "${CODE_DIR}/db/init_v02.sql"
  "${CODE_DIR}/db/migrate_v01_to_v02.sql"
  "${CODE_DIR}/db/migrate_v02_add_tenancy.sql"
  "${CODE_DIR}/db/migrate_v02_phase25_client_id.sql"
  "${CODE_DIR}/db/migrate_v02_phase3_consolidator.sql"
  "${CODE_DIR}/db/migrate_v03_cost_events.sql"
  "${CODE_DIR}/db/migrate_v04_audit.sql"
  "${CODE_DIR}/db/migrate_v04_audit_fk_ondelete.sql"
)

for f in "${MIGRATION_FILES[@]}"; do
  if [[ -f "$f" ]]; then
    echo "  Applying: $(basename "$f")"
    ${COMPOSE} exec -T postgres psql -U brainai -d brainai \
      < "$f" 2>&1 | grep -v "^$" | grep -v "already exists" || true
  else
    echo "  WARNING: expected migration file not found: $f"
  fi
done

# Also pick up any future *.sql files in db/migrations/ if the directory exists
if [[ -d "${CODE_DIR}/db/migrations" ]]; then
  for f in $(ls -1v "${CODE_DIR}/db/migrations/"*.sql 2>/dev/null); do
    echo "  Applying: $(basename "$f")"
    ${COMPOSE} exec -T postgres psql -U brainai -d brainai \
      < "$f" 2>&1 | grep -v "^$" | grep -v "already exists" || true
  done
fi

# ── Wait for API ──────────────────────────────────────────────────────────────
echo "==> Waiting for API to be healthy..."
RETRIES=15
for i in $(seq 1 $RETRIES); do
  if curl -fsS http://localhost:8080/v1/health > /dev/null 2>&1; then
    echo "  API is up."
    break
  fi
  if [[ $i -eq $RETRIES ]]; then
    echo "ERROR: API did not come up after ${RETRIES} attempts."
    echo "--- API logs ---"
    ${COMPOSE} logs --tail=60 api
    exit 1
  fi
  printf "."
  sleep 3
done
echo ""

# ── Summary ───────────────────────────────────────────────────────────────────
echo "============================================================"
echo "  Deploy complete!"
echo "  Public endpoint: https://api.brain-ai.space/v1/health"
echo "============================================================"
echo ""
echo "Next steps:"
echo ""
echo "  1. Seed demo tenant (first deploy only):"
echo "     ${COMPOSE} exec api python scripts/create_demo_tenant.py"
echo "     >> Save the printed API key — it goes into Vercel as BRAINAI_API_TOKEN"
echo ""
echo "  2. Seed demo data (optional):"
echo "     ${COMPOSE} exec api python scripts/seed_demo_data.py"
echo ""
echo "  3. Verify SSL (may take 30–60 s for Caddy to issue cert):"
echo "     curl https://api.brain-ai.space/v1/health"
echo ""
echo "  4. Vercel env vars to set:"
echo "     NEXT_PUBLIC_API_BASE_URL=https://api.brain-ai.space"
echo "     BRAINAI_API_TOKEN=<key from step 1>"
