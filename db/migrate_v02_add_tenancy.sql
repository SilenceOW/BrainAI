-- BrainAI v0.2 Phase 2: add multi-tenancy

CREATE TABLE IF NOT EXISTS tenants (
    id             TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    api_key_hash   TEXT NOT NULL UNIQUE,
    plan           TEXT NOT NULL DEFAULT 'free',
    rate_limit_rpm INTEGER NOT NULL DEFAULT 60,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE memories
    ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default';
ALTER TABLE l2_buffer
    ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default';
ALTER TABLE memory_edges
    ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default';
ALTER TABLE sessions
    ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default';
ALTER TABLE consolidation_runs
    ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default';

DROP INDEX IF EXISTS idx_memories_user_type;
CREATE INDEX idx_memories_tenant_user_type
    ON memories(tenant_id, user_id, memory_type) WHERE is_active;
DROP INDEX IF EXISTS idx_memories_valid;
CREATE INDEX idx_memories_tenant_valid
    ON memories(tenant_id, user_id, valid_at, invalid_at)
    WHERE is_active AND expired_at IS NULL;
DROP INDEX IF EXISTS idx_memories_canonical_entity;
CREATE INDEX idx_memories_tenant_canonical_entity
    ON memories(tenant_id, user_id, canonical_entity)
    WHERE canonical_entity IS NOT NULL;

DROP INDEX IF EXISTS idx_l2_user_status;
CREATE INDEX idx_l2_tenant_user_status ON l2_buffer(tenant_id, user_id, status);

INSERT INTO tenants (id, name, api_key_hash)
VALUES ('default', 'default tenant',
        encode(digest('default-key-not-for-production', 'sha256'), 'hex'))
ON CONFLICT (id) DO NOTHING;
