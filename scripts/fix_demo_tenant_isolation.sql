-- One-time fix: migrate seeded demo data under the demo-control-panel tenant
-- so the Control Panel's BRAINAI_API_TOKEN can see the data.
--
-- Root cause: seed_demo_data.py used per-archetype tenant IDs (alles-edtech,
-- meridian-cg, aura-labs) but the API key provisioned for the demo is bound
-- to the single demo-control-panel tenant created by create_demo_tenant.py.
--
-- Run this ONCE on production after deploy.
-- Verify afterwards with the SELECT at the bottom.

BEGIN;

-- memories table
UPDATE memories
   SET tenant_id = 'demo-control-panel'
 WHERE tenant_id IN ('alles-edtech', 'meridian-cg', 'aura-labs')
   AND user_id   IN ('masha-volkova', 'james-whitfield', 'ellie-martinez');

-- memory_edges table
UPDATE memory_edges
   SET tenant_id = 'demo-control-panel'
 WHERE tenant_id IN ('alles-edtech', 'meridian-cg', 'aura-labs');

-- l2_buffer (seeded indirectly if any consolidation was triggered)
UPDATE l2_buffer
   SET tenant_id = 'demo-control-panel'
 WHERE tenant_id IN ('alles-edtech', 'meridian-cg', 'aura-labs')
   AND user_id   IN ('masha-volkova', 'james-whitfield', 'ellie-martinez');

-- sessions (if any session rows were created under old tenants)
UPDATE sessions
   SET tenant_id = 'demo-control-panel'
 WHERE tenant_id IN ('alles-edtech', 'meridian-cg', 'aura-labs')
   AND user_id   IN ('masha-volkova', 'james-whitfield', 'ellie-martinez');

-- consolidation_runs (if any were triggered during seeding)
UPDATE consolidation_runs
   SET tenant_id = 'demo-control-panel'
 WHERE tenant_id IN ('alles-edtech', 'meridian-cg', 'aura-labs')
   AND user_id   IN ('masha-volkova', 'james-whitfield', 'ellie-martinez');

COMMIT;

-- Verify: should return 3 rows (one per archetype user) with non-zero counts
SELECT user_id, COUNT(*) AS memory_count
  FROM memories
 WHERE tenant_id = 'demo-control-panel'
 GROUP BY user_id
 ORDER BY user_id;
