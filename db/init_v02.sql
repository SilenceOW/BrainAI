-- BrainAI v0.2 schema
-- Bitemporal + entity resolution + multi-layer memory + edges
-- Single Postgres + pgvector (no Neo4j until >1M nodes)

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ────────────────────────────────────────────────────────────────────
-- ENUM types
-- ────────────────────────────────────────────────────────────────────

DO $$ BEGIN
    CREATE TYPE memory_type AS ENUM (
        'episodic',     -- L3
        'semantic',     -- L4
        'procedural',   -- L5 format/workflow/communication
        'strategy',     -- L5 learned tactics for working with this user
        'guardrail',    -- L5 anti-patterns from corrections (ReasoningBank-inspired)
        'prospective'   -- L6 intentions / goals with triggers
    );
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE l2_status AS ENUM ('pending', 'consolidated', 'discarded', 'expired');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE edge_type AS ENUM (
        'evolved_from',     -- new fact → old fact (temporal versioning)
        'contradicts',      -- A contradicts B (not yet resolved)
        'caused_by',        -- episode → episode (event chain)
        'instance_of',      -- episode → semantic concept
        'reinforces',       -- repeated mention strengthens
        'related_to',       -- generic association
        'guards_against'    -- guardrail → episode that taught it
    );
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

-- ────────────────────────────────────────────────────────────────────
-- memories — long-term storage L3-L6 (one table, tagged by memory_type)
-- ────────────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS memories (
    id                  UUID         PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id             TEXT         NOT NULL,
    memory_type         memory_type  NOT NULL,

    content             TEXT         NOT NULL,
    embedding           VECTOR(1536) NOT NULL,

    -- Confidence & significance (locked in METRICS_AND_GOALS.md)
    confidence          REAL         NOT NULL DEFAULT 0.9
        CHECK (confidence >= 0 AND confidence <= 1),
    significance        REAL         NOT NULL DEFAULT 0.5
        CHECK (significance >= 0 AND significance <= 1),
    source              TEXT         NOT NULL DEFAULT 'inferred'
        CHECK (source IN ('direct', 'inferred', 'confirmed')),

    -- Bitemporal (B-graph V1) — 4 timestamps from Zep/Graphiti
    -- created_at: when system learned this fact
    -- valid_at:   when fact became true in the real world
    -- invalid_at: when fact ceased being true (NULL = currently valid)
    -- expired_at: when fact was logically deleted (system-time tombstone)
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    valid_at            TIMESTAMPTZ,
    invalid_at          TIMESTAMPTZ,
    expired_at          TIMESTAMPTZ,
    updated_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW(),

    -- Entity resolution (B-graph V3)
    canonical_entity    TEXT,
    entity_variants     TEXT[]       NOT NULL DEFAULT ARRAY[]::TEXT[],

    -- Type-specific fields stored here to avoid type-per-table:
    --   episodic:    {date, location, participants[], emotional_weight}
    --   semantic:    {entity, fact_type, relations[]}
    --   procedural:  {trigger, action, evidence_count}
    --   strategy:    {when_apply, rationale, evidence}
    --   guardrail:   {anti_pattern, reason, source_failure_id}
    --   prospective: {trigger_type: 'time'|'event', trigger_condition, deadline}
    metadata            JSONB        NOT NULL DEFAULT '{}'::jsonb,

    -- Lifecycle
    last_referenced     TIMESTAMPTZ,
    reference_count     INTEGER      NOT NULL DEFAULT 0,
    is_active           BOOLEAN      NOT NULL DEFAULT TRUE,

    -- Provenance (which L2 items were consolidated into this)
    source_l2_ids       UUID[]       NOT NULL DEFAULT ARRAY[]::UUID[]
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_memories_embedding
    ON memories USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_memories_user_type
    ON memories(user_id, memory_type) WHERE is_active;
CREATE INDEX IF NOT EXISTS idx_memories_valid
    ON memories(user_id, valid_at, invalid_at) WHERE is_active AND expired_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_memories_canonical_entity
    ON memories(user_id, canonical_entity) WHERE canonical_entity IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_memories_metadata
    ON memories USING gin (metadata);

-- ────────────────────────────────────────────────────────────────────
-- l2_buffer — 24h short-term accumulator (per-USER, cross-chat)
-- ────────────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS l2_buffer (
    id                    UUID         PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id               TEXT         NOT NULL,
    chat_id               TEXT         NOT NULL,
    source_message_id     UUID,

    candidate_type        memory_type  NOT NULL,
    content               TEXT         NOT NULL,
    embedding             VECTOR(1536),
    metadata              JSONB        NOT NULL DEFAULT '{}'::jsonb,

    -- Signals for consolidation
    emotional_weight      REAL         NOT NULL DEFAULT 0.0
        CHECK (emotional_weight >= 0 AND emotional_weight <= 1),
    initial_confidence    REAL         NOT NULL
        CHECK (initial_confidence >= 0 AND initial_confidence <= 1),
    current_confidence    REAL         NOT NULL,  -- decays
    reinforcement_count   INTEGER      NOT NULL DEFAULT 0,
    is_correction         BOOLEAN      NOT NULL DEFAULT FALSE,

    -- Lifecycle
    created_at            TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    last_reinforced_at    TIMESTAMPTZ,
    expires_at            TIMESTAMPTZ  NOT NULL,
    status                l2_status    NOT NULL DEFAULT 'pending'
);

CREATE INDEX IF NOT EXISTS idx_l2_user_status     ON l2_buffer(user_id, status);
CREATE INDEX IF NOT EXISTS idx_l2_expires         ON l2_buffer(expires_at) WHERE status = 'pending';
CREATE INDEX IF NOT EXISTS idx_l2_embedding       ON l2_buffer USING hnsw (embedding vector_cosine_ops);

-- ────────────────────────────────────────────────────────────────────
-- memory_edges — graph layer (in-Postgres, no separate Neo4j)
-- ────────────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS memory_edges (
    from_id    UUID        NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    to_id      UUID        NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    edge_type  edge_type   NOT NULL,
    weight     REAL        NOT NULL DEFAULT 1.0
        CHECK (weight >= 0 AND weight <= 1),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (from_id, to_id, edge_type)
);

CREATE INDEX IF NOT EXISTS idx_edges_from ON memory_edges(from_id);
CREATE INDEX IF NOT EXISTS idx_edges_to   ON memory_edges(to_id);

-- ────────────────────────────────────────────────────────────────────
-- sessions — chat sessions (1 user can have many)
-- ────────────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS sessions (
    id            UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id       TEXT        NOT NULL,
    chat_id       TEXT        NOT NULL,
    started_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ended_at      TIMESTAMPTZ,
    message_count INTEGER     NOT NULL DEFAULT 0,
    summary       TEXT
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_chat ON sessions(user_id, chat_id);

-- ────────────────────────────────────────────────────────────────────
-- consolidation_runs — observability
-- ────────────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS consolidation_runs (
    id                 UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id            TEXT        NOT NULL,
    started_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ended_at           TIMESTAMPTZ,
    l2_processed       INTEGER     NOT NULL DEFAULT 0,
    memories_created   INTEGER     NOT NULL DEFAULT 0,
    memories_updated   INTEGER     NOT NULL DEFAULT 0,
    conflicts_resolved INTEGER     NOT NULL DEFAULT 0,
    skills_created     INTEGER     NOT NULL DEFAULT 0,
    cost_usd           REAL        NOT NULL DEFAULT 0,
    status             TEXT        NOT NULL DEFAULT 'running',
    error_message      TEXT
);

CREATE INDEX IF NOT EXISTS idx_consolidation_user_started ON consolidation_runs(user_id, started_at DESC);

-- ────────────────────────────────────────────────────────────────────
-- updated_at trigger for memories
-- ────────────────────────────────────────────────────────────────────

CREATE OR REPLACE FUNCTION touch_updated_at() RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS memories_touch_updated ON memories;
CREATE TRIGGER memories_touch_updated
    BEFORE UPDATE ON memories
    FOR EACH ROW EXECUTE FUNCTION touch_updated_at();
