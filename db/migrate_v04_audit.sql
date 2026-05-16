-- v0.4 Phase A: audit_log table for per-request structured logging
CREATE TABLE IF NOT EXISTS audit_log (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    tenant_id TEXT REFERENCES tenants(id) ON DELETE SET NULL,
    user_id TEXT,
    method TEXT NOT NULL,
    path TEXT NOT NULL,
    status_code INT NOT NULL,
    latency_ms INT NOT NULL,
    request_id TEXT,
    client_ip TEXT,
    user_agent TEXT,
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_audit_log_tenant_time
    ON audit_log (tenant_id, occurred_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_log_path_time
    ON audit_log (path, occurred_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_log_status
    ON audit_log (status_code, occurred_at DESC)
    WHERE status_code >= 400;
