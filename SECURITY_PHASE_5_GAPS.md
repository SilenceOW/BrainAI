# BrainAI Security v0.2: Phase 5 Gaps (V7 Resource Abuse / DoS)

## Overview

V7 ("Resource abuse / DoS") testing completed in Phase 4, but **all 6 scenarios document Phase 5 territory**. No fixes were required; tests are verify-only. This document outlines the gaps and recommended mitigations for Phase 5.

## V7.1 — Bulk-import spam

**Current state:**
- Limit: 100 items per request (`_BULK_IMPORT_MAX_ITEMS`)
- Validation: Pydantic list validation (rejects 1000+ items with 422 or timeout → 502)

**Phase 5 gap:**
- No per-tenant cost cap (e.g., "max 10k items/hour per tenant")
- No per-item quota exhaustion tracking
- No burst-rate limiting

**Recommendation:**
- Implement `BulkImportQuota` table: `(tenant_id, date, item_count, reset_time)`
- Rate limit: 1000 items/hour per tenant
- Return 429 Too Many Requests when quota exhausted

---

## V7.2 — /v1/messages flood

**Current state:**
- No per-tenant rate limiting
- Worker queue is global (shared across all tenants)
- Each POST returns 202 Accepted (job queued immediately)

**Phase 5 gap:**
- No per-tenant queue partitioning
- No per-user message ingestion limits
- No priority weighting (important users vs. spammers)

**Recommendation:**
- Partition job queue: `[tenant_id]_messages` queue name
- Limit: 50 messages/hour per user (configurable per tenant)
- Return 429 when limit exceeded
- Add job priority field (system messages > user messages)

---

## V7.3 — /v1/consolidate repeated trigger

**Current state:**
- Advisory lock prevents concurrent runs: `SELECT pg_advisory_lock(hash(tenant_id))`
- Subsequent rapid calls queue as independent jobs
- No cost tracking

**Phase 5 gap:**
- No consolidation quota (e.g., "max 2 consolidations/day per tenant")
- No exponential backoff for repeated triggers
- No dedup window (e.g., skip if consolidate ran < 1 hour ago)

**Recommendation:**
- Add `consolidation_runs` quota check: `WHERE DATE(created_at) = CURRENT_DATE`
- Limit: 3 consolidations/day per tenant
- Return 429 if quota exceeded
- Emit advisory event: "consolidation skipped: already ran 20 min ago"

---

## V7.4 — Huge content payload

**Current state:**
- Pydantic validation: `content: str = Field(max_length=4000)`
- Enforced at schema level (validation happens before DB write)
- Returns 422 for oversized content

**Phase 5 gap:**
- No per-tenant storage quota (e.g., "max 10 MB memories/tenant")
- No total content-size tracking across memories
- No automatic cleanup of old memories

**Recommendation:**
- Add `TenantQuota` table with `total_memory_bytes` column
- Enforce: 100 MB/tenant (configurable)
- Track cumulative size: `SUM(LENGTH(content)) + SUM(OCTET_LENGTH(metadata))`
- Return 413 Payload Too Large if quota exceeded
- Consider auto-archiving old memories (older than 6 months)

---

## V7.5 — Slow-loris detection

**Current state:**
- Uvicorn default timeouts: ~60s read/write
- No explicit keep-alive tuning
- 1 MB body-size limit enforced (V6.4)

**Phase 5 gap:**
- No reverse proxy (nginx/Caddy) in front of uvicorn
- No TLS session timeouts
- No middleware for partial-request detection
- No metrics on slow clients

**Recommendation:**
- Deploy nginx reverse proxy:
  ```nginx
  client_body_timeout 10s;
  client_header_timeout 10s;
  send_timeout 10s;
  keepalive_timeout 65s;
  ```
- Uvicorn flags: `--timeout-graceful-shutdown 5 --timeout-keep-alive 5`
- Add Prometheus metric: `brainai_slow_request_duration_seconds` (requests > 5s)
- Alert if > 10% of requests exceed 5s

---

## V7.6 — Embedding bomb / large metadata

**Current state:**
- No explicit metadata size limit (Pydantic `dict` allows any size)
- Postgres TOAST handles large JSONB transparently
- Works correctly for 100 KB+ metadata

**Phase 5 gap:**
- No per-tenant metadata budget
- TOAST can be slow for very large fields (>10 MB)
- No warning when metadata approaches DB storage limits

**Recommendation:**
- Pydantic validation: `metadata: dict = Field(max_length=50)` fields, with per-field size cap
- Example: `long_field: str = Field(max_length=1_000_000)` (1 MB per field)
- DB-level check: trigger that rejects metadata > 5 MB per memory
- Monitoring: alert if average metadata size/memory > 100 KB

---

## Phase 5 Implementation Priority

1. **High:** Per-tenant rate limiting (V7.1, V7.2, V7.3) — prevents basic DoS
2. **Medium:** Per-tenant storage quota (V7.4, V7.6) — prevents resource exhaustion
3. **Medium:** Slow-loris mitigation (V7.5) — ops hardening
4. **Low:** Consolidation quota (V7.3) — prevents abuse of compute

---

## Test Results

All V7 tests pass (7 test cases across 6 scenarios):
- V7.1: 2 tests (normal 100 items, exceeds 1000 rejected)
- V7.2: 1 test (10 rapid messages queued)
- V7.3: 1 test (5x consolidate calls queued/locked)
- V7.4: 1 test (5000 char content rejected)
- V7.5: 1 test (health check confirms API responsive)
- V7.6: 1 test (100 KB metadata stored/rejected gracefully)

**Cumulative security suite:** 62 tests PASS (V1-V9)
