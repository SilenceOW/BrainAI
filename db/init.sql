CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS facts (
    fact_id          UUID         PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id          TEXT         NOT NULL,
    session_id       TEXT,
    content          TEXT         NOT NULL,
    type             TEXT         NOT NULL
        CHECK (type IN ('identity', 'preference', 'project', 'goal', 'decision')),
    confidence       REAL         NOT NULL DEFAULT 0.9
        CHECK (confidence >= 0 AND confidence <= 1),
    embedding        VECTOR(1536) NOT NULL,
    created_at       TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    last_referenced  TIMESTAMPTZ,
    is_active        BOOLEAN      NOT NULL DEFAULT TRUE
);

CREATE INDEX IF NOT EXISTS facts_embedding_idx
    ON facts USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS facts_user_active_idx
    ON facts (user_id, is_active);
CREATE INDEX IF NOT EXISTS facts_type_idx ON facts (type);
