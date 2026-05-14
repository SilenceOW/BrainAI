-- Migration: add cost_events table for Usage screen
-- Task 14 — Control Panel demo-MVP Phase 3

CREATE TABLE IF NOT EXISTS cost_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    org_slug TEXT NOT NULL,
    project_slug TEXT NOT NULL,
    user_id TEXT,
    pipeline_stage TEXT NOT NULL,
    agent TEXT,
    model TEXT NOT NULL,
    cost_usd NUMERIC(12, 6) NOT NULL,
    tokens_input INTEGER,
    tokens_output INTEGER,
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_cost_events_org_time ON cost_events (org_slug, occurred_at DESC);
CREATE INDEX IF NOT EXISTS idx_cost_events_stage ON cost_events (org_slug, pipeline_stage);
