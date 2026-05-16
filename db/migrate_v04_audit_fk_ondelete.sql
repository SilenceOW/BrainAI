-- migrate_v04_audit_fk_ondelete.sql
-- Adjust audit_log.tenant_id FK to ON DELETE SET NULL.
-- Preserves audit history after tenant deletion.
-- Safe to re-run: DROP CONSTRAINT IF EXISTS is idempotent.

BEGIN;

ALTER TABLE audit_log
    DROP CONSTRAINT IF EXISTS audit_log_tenant_id_fkey;

ALTER TABLE audit_log
    ADD CONSTRAINT audit_log_tenant_id_fkey
    FOREIGN KEY (tenant_id) REFERENCES tenants(id) ON DELETE SET NULL;

COMMIT;
