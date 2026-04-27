-- BrainAI v0.2 Phase 3: ConsolidatorService schema additions
--
-- Run AFTER all prior migrations. Pure additive — no data loss possible.

ALTER TABLE consolidation_runs
    ADD COLUMN IF NOT EXISTS reinforce_count INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS add_count       INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS update_count    INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS delete_count    INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS skip_count      INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS failed_count    INTEGER NOT NULL DEFAULT 0,
    -- Cascade-routing telemetry (B2 R3.H5 + B3.H1) for Phase 4 recalibration.
    -- JSONB so we can extend without ALTER TABLE.
    ADD COLUMN IF NOT EXISTS cascade_telemetry JSONB NOT NULL DEFAULT '{}'::jsonb;

CREATE INDEX IF NOT EXISTS idx_l2_pending_per_user
    ON l2_buffer(tenant_id, user_id) WHERE status = 'pending';

CREATE INDEX IF NOT EXISTS idx_consolidation_runs_inflight
    ON consolidation_runs(tenant_id, user_id, started_at DESC)
    WHERE status = 'running';

DO $$
BEGIN
    RAISE NOTICE 'Phase 3 consolidator migration applied';
END $$;
