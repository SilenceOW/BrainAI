-- Migration v0.1 → v0.2
-- Maps old `facts` table → new `memories` table with memory_type='semantic'.
-- Old enum values map cleanly to v0.2 metadata.fact_type for traceability.

-- Run AFTER init_v02.sql (memories must exist).

INSERT INTO memories (
    id,
    user_id,
    memory_type,
    content,
    embedding,
    confidence,
    significance,
    source,
    created_at,
    updated_at,
    last_referenced,
    is_active,
    metadata
)
SELECT
    fact_id              AS id,
    user_id              AS user_id,
    'semantic'::memory_type AS memory_type,
    content              AS content,
    embedding            AS embedding,
    confidence           AS confidence,
    -- v0.1 didn't track significance — default to 0.7 for migrated (manually-stored)
    0.7::REAL            AS significance,
    'direct'             AS source,  -- v0.1 facts are all from direct user statements
    created_at           AS created_at,
    NOW()                AS updated_at,
    last_referenced      AS last_referenced,
    is_active            AS is_active,
    jsonb_build_object('fact_type', type, 'migrated_from', 'v0.1.facts') AS metadata
FROM facts
ON CONFLICT (id) DO NOTHING;

-- Verify
DO $$
DECLARE
    src_count INT;
    dst_count INT;
BEGIN
    SELECT COUNT(*) INTO src_count FROM facts;
    SELECT COUNT(*) INTO dst_count FROM memories WHERE metadata->>'migrated_from' = 'v0.1.facts';
    RAISE NOTICE 'Migrated % of % v0.1 facts → memories (semantic)', dst_count, src_count;
END $$;
