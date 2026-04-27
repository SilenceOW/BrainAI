-- BrainAI v0.2 Phase 2.5: idempotency support for POST /v1/memories
--
-- Run AFTER init_v02.sql + migrate_v01_to_v02.sql + migrate_v02_add_tenancy.sql.
-- Existing rows get client_id = NULL (no idempotency for pre-Phase-2.5 data).

ALTER TABLE memories
    ADD COLUMN IF NOT EXISTS client_id TEXT;

-- Tenant-scoped uniqueness; only enforced when client_id is provided.
-- Two tenants may share the same client_id without collision.
CREATE UNIQUE INDEX IF NOT EXISTS uniq_memories_tenant_client
    ON memories(tenant_id, client_id)
    WHERE client_id IS NOT NULL;

DO $$
DECLARE
    col_count INTEGER;
BEGIN
    SELECT COUNT(*) INTO col_count
        FROM information_schema.columns
        WHERE table_name='memories' AND column_name='client_id';
    RAISE NOTICE 'phase 2.5 migration applied: memories.client_id column present (%).', col_count;
END $$;
