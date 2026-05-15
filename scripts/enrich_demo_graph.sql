-- enrich_demo_graph.sql — one-shot: rich edges + metadata denormalization
-- Safe to re-run: ON CONFLICT DO NOTHING; metadata merge is idempotent for same input.
--
-- edge_type enum values available:
--   evolved_from | contradicts | caused_by | instance_of | reinforces | related_to | guards_against
--
-- Heuristic → enum mapping:
--   A (shares_entity)    → related_to   (weight 0.8)
--   B (temporal_cluster) → reinforces   (weight 0.4)
--   C (same_type_next)   → evolved_from (weight 0.3)
--   D (shares_variant)   → instance_of  (weight 0.6)
--
-- Run:  docker compose exec postgres psql -U brainai -d brainai < scripts/enrich_demo_graph.sql

BEGIN;

-- ─────────────────────────────────────────────────────────────────────────────
-- Phase 1: Inferred edges
-- ─────────────────────────────────────────────────────────────────────────────

-- Heuristic A — same canonical_entity within same user (strong entity clusters)
-- Maps to: related_to (weight 0.8)
INSERT INTO memory_edges (from_id, to_id, edge_type, weight, created_at, tenant_id)
SELECT
    m1.id,
    m2.id,
    'related_to'::edge_type,
    0.8,
    NOW(),
    m1.tenant_id
FROM memories m1
JOIN memories m2
    ON m1.user_id    = m2.user_id
    AND m1.tenant_id = m2.tenant_id
    AND m1.canonical_entity = m2.canonical_entity
    AND m1.canonical_entity IS NOT NULL
    AND m1.canonical_entity <> ''
    AND m1.id < m2.id           -- avoid duplicates (A→B but not B→A separately)
WHERE m1.tenant_id = 'demo-control-panel'
  AND m1.user_id IN ('masha-volkova', 'james-whitfield', 'ellie-martinez')
ON CONFLICT (from_id, to_id, edge_type) DO NOTHING;

-- Heuristic B — temporal proximity (same user, within 14 days, any types)
-- Maps to: reinforces (weight 0.4)
-- Uses ABS to compare valid_at distance; falls back to created_at when valid_at is NULL.
INSERT INTO memory_edges (from_id, to_id, edge_type, weight, created_at, tenant_id)
SELECT
    m1.id,
    m2.id,
    'reinforces'::edge_type,
    0.4,
    NOW(),
    m1.tenant_id
FROM memories m1
JOIN memories m2
    ON m1.user_id    = m2.user_id
    AND m1.tenant_id = m2.tenant_id
    AND m1.id < m2.id
    AND ABS(
            EXTRACT(EPOCH FROM (
                COALESCE(m1.valid_at, m1.created_at)
                - COALESCE(m2.valid_at, m2.created_at)
            ))
        ) <= 14 * 86400   -- 14 days in seconds
WHERE m1.tenant_id = 'demo-control-panel'
  AND m1.user_id IN ('masha-volkova', 'james-whitfield', 'ellie-martinez')
  -- Exclude pairs that are already linked by Heuristic A to avoid redundant weight
  AND NOT EXISTS (
      SELECT 1 FROM memory_edges ex
      WHERE ex.from_id  = m1.id
        AND ex.to_id    = m2.id
        AND ex.edge_type = 'related_to'
  )
ON CONFLICT (from_id, to_id, edge_type) DO NOTHING;

-- Heuristic C — type chain: each memory → next memory of same type (same user, ordered by valid_at)
-- Maps to: evolved_from (weight 0.3)
-- Uses LATERAL with ROW_NUMBER to find the immediate successor per memory.
INSERT INTO memory_edges (from_id, to_id, edge_type, weight, created_at, tenant_id)
SELECT
    base.id          AS from_id,
    nxt.id           AS to_id,
    'evolved_from'::edge_type,
    0.3,
    NOW(),
    base.tenant_id
FROM memories base
JOIN LATERAL (
    SELECT id
    FROM memories inner_m
    WHERE inner_m.user_id      = base.user_id
      AND inner_m.tenant_id    = base.tenant_id
      AND inner_m.memory_type  = base.memory_type
      AND COALESCE(inner_m.valid_at, inner_m.created_at)
          > COALESCE(base.valid_at, base.created_at)
    ORDER BY COALESCE(inner_m.valid_at, inner_m.created_at) ASC
    LIMIT 1
) nxt ON TRUE
WHERE base.tenant_id = 'demo-control-panel'
  AND base.user_id IN ('masha-volkova', 'james-whitfield', 'ellie-martinez')
ON CONFLICT (from_id, to_id, edge_type) DO NOTHING;

-- Heuristic D — entity_variants overlap (non-empty intersection between two memories)
-- Maps to: instance_of (weight 0.6)
-- Uses the && (array overlap) operator.
INSERT INTO memory_edges (from_id, to_id, edge_type, weight, created_at, tenant_id)
SELECT
    m1.id,
    m2.id,
    'instance_of'::edge_type,
    0.6,
    NOW(),
    m1.tenant_id
FROM memories m1
JOIN memories m2
    ON m1.user_id    = m2.user_id
    AND m1.tenant_id = m2.tenant_id
    AND m1.id < m2.id
    AND m1.entity_variants && m2.entity_variants   -- array overlap
    AND array_length(m1.entity_variants, 1) > 0
    AND array_length(m2.entity_variants, 1) > 0
WHERE m1.tenant_id = 'demo-control-panel'
  AND m1.user_id IN ('masha-volkova', 'james-whitfield', 'ellie-martinez')
ON CONFLICT (from_id, to_id, edge_type) DO NOTHING;

-- Quick sanity count inside transaction (appears in psql stdout)
SELECT
    'edges after Phase 1' AS phase,
    COUNT(*)              AS total_edges
FROM memory_edges
WHERE tenant_id = 'demo-control-panel';

-- ─────────────────────────────────────────────────────────────────────────────
-- Phase 2: Denormalize edges into memory.metadata.edges_to
-- Frontend MemoryGraph.tsx reads metadata->>'edges_to'
-- ─────────────────────────────────────────────────────────────────────────────

WITH edge_aggs AS (
    SELECT
        from_id,
        jsonb_agg(
            jsonb_build_object(
                'to',     to_id::text,
                'type',   edge_type::text,
                'weight', weight
            )
        ) AS edges
    FROM memory_edges
    WHERE tenant_id = 'demo-control-panel'
    GROUP BY from_id
)
UPDATE memories m
SET metadata = COALESCE(m.metadata, '{}'::jsonb)
               || jsonb_build_object('edges_to', e.edges)
FROM edge_aggs e
WHERE m.id        = e.from_id
  AND m.tenant_id = 'demo-control-panel';

COMMIT;

-- ─────────────────────────────────────────────────────────────────────────────
-- Phase 3: Verification queries (outside transaction — read-only, for stdout)
-- ─────────────────────────────────────────────────────────────────────────────

-- 3a. Edge count by user
SELECT
    m.user_id,
    COUNT(*)               AS edge_count,
    COUNT(DISTINCT from_id) AS nodes_with_outgoing
FROM memory_edges me
JOIN memories m ON m.id = me.from_id
WHERE me.tenant_id = 'demo-control-panel'
  AND m.user_id IN ('masha-volkova', 'james-whitfield', 'ellie-martinez')
GROUP BY m.user_id
ORDER BY m.user_id;

-- 3b. Edge type distribution
SELECT
    edge_type,
    COUNT(*) AS cnt
FROM memory_edges
WHERE tenant_id = 'demo-control-panel'
GROUP BY edge_type
ORDER BY cnt DESC;

-- 3c. Metadata population per user (key metric for MemoryGraph)
SELECT
    user_id,
    COUNT(*)                                              AS total_nodes,
    COUNT(*) FILTER (WHERE metadata ? 'edges_to')         AS with_edges,
    ROUND(
        AVG(
            CASE WHEN metadata ? 'edges_to'
                 THEN jsonb_array_length(metadata->'edges_to')
                 ELSE 0
            END
        )::numeric, 2
    )                                                     AS avg_edges_per_node
FROM memories
WHERE tenant_id = 'demo-control-panel'
  AND user_id IN ('masha-volkova', 'james-whitfield', 'ellie-martinez')
GROUP BY user_id
ORDER BY user_id;

-- 3d. Total edge count (the "is it >100?" check)
SELECT
    COUNT(*) AS total_edges_demo_tenant
FROM memory_edges
WHERE tenant_id = 'demo-control-panel';
