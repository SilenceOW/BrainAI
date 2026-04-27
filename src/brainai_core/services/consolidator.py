"""ConsolidatorService — orchestrates L2 → long-term layer promotion.
Replaces the Phase 2 stub. Phase 3 implementation.

Per spec §4.9: long-term layers (L3-L6) are NOT injected directly. Layer
access is owned by ActionDispatcher (via Phase 2.5's LayerRouter) and by
SkillMiner separately. The orchestrator uses the shared `db` adapter for
existing-facts lookup against the unified `memories` table."""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime
from uuid import UUID, uuid4

from brainai_core.adapters.openrouter import OpenRouterAdapter
from brainai_core.adapters.postgres import PostgresAdapter
from brainai_core.domain.types import (
    ActionDecision, Cluster, ConsolidationAction, ConsolidationActionCounts,
    ConsolidationRunResult, L2Item, Memory, MemoryType,
)
from brainai_core.layers.l2_short_term import L2ShortTermBuffer
from brainai_core.layers.l3_episodic import _row_to_memory
from brainai_core.services.consolidation.classifier import ActionClassifier
from brainai_core.services.consolidation.clustering import ClusteringService
from brainai_core.services.consolidation.dispatcher import ActionDispatcher
from brainai_core.services.consolidation.skill_miner import SkillMiner

DEFAULT_MAX_L2_PER_RUN = 200
DEFAULT_MAX_CLUSTERS_PER_RUN = 60
DEFAULT_TOP_N_EXISTING = 15
STUCK_RUN_AGE_HOURS = 1


class ConsolidatorService:
    def __init__(self,
                 l2: L2ShortTermBuffer,
                 clusterer: ClusteringService,
                 classifier: ActionClassifier,
                 dispatcher: ActionDispatcher,
                 skill_miner: SkillMiner,
                 db: PostgresAdapter,
                 embedder: OpenRouterAdapter,
                 max_l2_per_run: int = DEFAULT_MAX_L2_PER_RUN,
                 max_clusters_per_run: int = DEFAULT_MAX_CLUSTERS_PER_RUN,
                 top_n_existing: int = DEFAULT_TOP_N_EXISTING):
        self.l2 = l2
        self.clusterer = clusterer
        self.classifier = classifier
        self.dispatcher = dispatcher
        self.skill_miner = skill_miner
        self.db = db
        self.embedder = embedder
        self.max_l2_per_run = max_l2_per_run
        self.max_clusters_per_run = max_clusters_per_run
        self.top_n_existing = top_n_existing

    async def run(self, tenant_id: str, user_id: str
                   ) -> ConsolidationRunResult:
        started_at = datetime.utcnow()
        run_id = uuid4()

        # ── advisory lock ──────────────────────────────────────────
        # We use a session-level advisory lock (NOT xact) so we can
        # release it explicitly at the end and use multiple transactions
        # inside the run.
        lock_key = f"{tenant_id}:{user_id}"
        async with self.db._pool.acquire() as con:  # type: ignore[union-attr]
            got = await con.fetchval(
                "SELECT pg_try_advisory_lock(hashtextextended($1, 0))", lock_key,
            )
            if not got:
                return ConsolidationRunResult(
                    run_id=run_id, tenant_id=tenant_id, user_id=user_id,
                    started_at=started_at, ended_at=datetime.utcnow(),
                    items_classified=0,
                    counts=ConsolidationActionCounts(),
                    skills_proposed=0, cost_usd=0.0,
                    status="skipped", error_message=None,
                )

            try:
                # Sweep stuck runs (older than 1h, status='running')
                await self._sweep_stuck_runs(tenant_id, user_id)

                # INSERT consolidation_runs
                await self.db.execute(
                    """
                    INSERT INTO consolidation_runs
                        (id, tenant_id, user_id, started_at, status)
                    VALUES ($1, $2, $3, $4, 'running')
                    """,
                    run_id, tenant_id, user_id, started_at,
                )

                items = await self.l2.get_pending(tenant_id, user_id,
                                                   limit=self.max_l2_per_run)
                if not items:
                    counts = ConsolidationActionCounts()
                    skills = await self._safe_skill_mine(tenant_id, user_id)
                    return await self._finalize(
                        run_id, tenant_id, user_id, started_at,
                        items_classified=0, counts=counts,
                        skills_proposed=len(skills), cost_usd=0.0,
                        status="success", error_message=None,
                    )

                clusters_by_type = self._split_and_cluster(items)
                all_clusters: list[Cluster] = []
                for tlist in clusters_by_type.values():
                    all_clusters.extend(tlist)
                all_clusters.sort(
                    key=lambda c: c.max_reinforcement, reverse=True,
                )
                all_clusters = all_clusters[: self.max_clusters_per_run]

                counts = ConsolidationActionCounts()
                cost_usd = 0.0
                items_classified = 0
                cascade_routes: dict[str, int] = {
                    "skip_rule": 0, "verify_gate": 0, "haiku": 0, "sonnet": 0,
                }

                for cluster in all_clusters:
                    items_classified += len(cluster.items)
                    try:
                        existing = await self._retrieve_existing(
                            cluster, tenant_id, user_id,
                        )
                        decision, classify_cost = await self.classifier.classify(
                            cluster, existing,
                        )
                        cost_usd += classify_cost
                        cascade_routes[decision.cascade_route] = (
                            cascade_routes.get(decision.cascade_route, 0) + 1
                        )

                        new_mem, action = await self.dispatcher.apply(
                            decision, cluster, tenant_id, user_id,
                        )
                        counts = self._increment(counts, action)

                        # Lifecycle: mark L2 items
                        l2_ids = [it.id for it in cluster.items]
                        if action == ConsolidationAction.SKIP:
                            await self.l2.mark_discarded(l2_ids)
                        else:
                            await self.l2.mark_consolidated(l2_ids)
                    except Exception as e:
                        counts = dataclasses.replace(counts, failed=counts.failed + 1)
                        await self._increment_l2_retries(cluster.items, str(e)[:200])

                # Skill mining (after all clusters)
                skills = await self._safe_skill_mine(tenant_id, user_id)

                # Determine final status
                status: str = "success"
                if counts.failed > 0 and (
                    counts.add + counts.update + counts.delete + counts.reinforce
                ) > 0:
                    status = "partial"
                elif counts.failed > 0 and counts.skip == 0 and (
                    counts.add + counts.update + counts.delete + counts.reinforce
                ) == 0:
                    status = "failed"

                # Capture cascade telemetry for Phase 4 recalibration.
                import os
                telemetry = {
                    **cascade_routes,
                    "prompt_version": os.environ.get(
                        "BRAINAI_SKIP_VERIFY_PROMPT_VERSION", "b3.h1",
                    ),
                }

                return await self._finalize(
                    run_id, tenant_id, user_id, started_at,
                    items_classified=items_classified, counts=counts,
                    skills_proposed=len(skills), cost_usd=cost_usd,
                    status=status, error_message=None,
                    cascade_telemetry=telemetry,
                )

            except Exception as e:
                await self._finalize(
                    run_id, tenant_id, user_id, started_at,
                    items_classified=0, counts=ConsolidationActionCounts(),
                    skills_proposed=0, cost_usd=0.0,
                    status="failed", error_message=str(e)[:500],
                )
                raise
            finally:
                await con.fetchval(
                    "SELECT pg_advisory_unlock(hashtextextended($1, 0))", lock_key,
                )

    # ── helpers ──────────────────────────────────────────────────────

    def _split_and_cluster(self, items: list[L2Item]
                             ) -> dict[MemoryType, list[Cluster]]:
        by_type: dict[MemoryType, list[L2Item]] = {}
        for it in items:
            by_type.setdefault(it.candidate_type, []).append(it)
        return {
            t: self.clusterer.cluster(its)
            for t, its in by_type.items()
        }

    async def _retrieve_existing(self, cluster: Cluster,
                                   tenant_id: str, user_id: str) -> list[Memory]:
        rep = cluster.representative_content
        # Token-based entity heuristic (Phase 2 L4 stub)
        words = [w for w in rep.split() if len(w) >= 3 and any(c.isalpha() for c in w)]
        candidates_pool: list[Memory] = []

        # Vector match
        emb_str = "[" + ",".join(str(x) for x in cluster.centroid) + "]"
        rows = await self.db.fetch(
            """
            SELECT * FROM memories
            WHERE tenant_id = $1 AND user_id = $2 AND is_active
              AND expired_at IS NULL
            ORDER BY embedding <=> $3::vector
            LIMIT 10
            """,
            tenant_id, user_id, emb_str,
        )
        candidates_pool.extend(_row_to_memory(r) for r in rows)

        # Entity match
        if words:
            rows = await self.db.fetch(
                """
                SELECT * FROM memories
                WHERE tenant_id = $1 AND user_id = $2 AND is_active
                  AND (canonical_entity = ANY($3) OR entity_variants && $3)
                LIMIT 10
                """,
                tenant_id, user_id, words,
            )
            candidates_pool.extend(_row_to_memory(r) for r in rows)

        seen: set[UUID] = set()
        unique: list[Memory] = []
        for m in candidates_pool:
            if m.id in seen:
                continue
            seen.add(m.id)
            unique.append(m)
            if len(unique) >= self.top_n_existing:
                break
        return unique

    @staticmethod
    def _increment(counts: ConsolidationActionCounts,
                   action: ConsolidationAction) -> ConsolidationActionCounts:
        if action == ConsolidationAction.REINFORCE:
            return dataclasses.replace(counts, reinforce=counts.reinforce + 1)
        if action == ConsolidationAction.ADD:
            return dataclasses.replace(counts, add=counts.add + 1)
        if action == ConsolidationAction.UPDATE:
            return dataclasses.replace(counts, update=counts.update + 1)
        if action == ConsolidationAction.DELETE:
            return dataclasses.replace(counts, delete=counts.delete + 1)
        if action == ConsolidationAction.SKIP:
            return dataclasses.replace(counts, skip=counts.skip + 1)
        return counts

    async def _increment_l2_retries(self, items: list[L2Item],
                                      error: str) -> None:
        for it in items:
            md = dict(it.metadata or {})
            retries = int(md.get("consolidation_retry_count", 0)) + 1
            md["consolidation_retry_count"] = retries
            md["consolidation_error"] = error
            if retries >= 3:
                await self.db.execute(
                    """
                    UPDATE l2_buffer
                    SET status = 'discarded', metadata = $2::jsonb
                    WHERE id = $1
                    """,
                    it.id, json.dumps(md),
                )
            else:
                await self.db.execute(
                    "UPDATE l2_buffer SET metadata = $2::jsonb WHERE id = $1",
                    it.id, json.dumps(md),
                )

    async def _safe_skill_mine(self, tenant_id: str, user_id: str
                                ) -> list[Memory]:
        try:
            return await self.skill_miner.run(tenant_id, user_id)
        except Exception:  # pragma: no cover
            return []

    async def _sweep_stuck_runs(self, tenant_id: str, user_id: str) -> None:
        await self.db.execute(
            """
            UPDATE consolidation_runs
            SET status = 'failed',
                error_message = COALESCE(error_message, 'worker_crash'),
                ended_at = NOW()
            WHERE tenant_id = $1 AND user_id = $2 AND status = 'running'
              AND started_at < NOW() - ($3 * INTERVAL '1 hour')
            """,
            tenant_id, user_id, STUCK_RUN_AGE_HOURS,
        )

    async def _finalize(self, run_id: UUID, tenant_id: str, user_id: str,
                          started_at: datetime,
                          items_classified: int,
                          counts: ConsolidationActionCounts,
                          skills_proposed: int, cost_usd: float,
                          status: str, error_message: str | None,
                          cascade_telemetry: dict | None = None,
                          ) -> ConsolidationRunResult:
        ended_at = datetime.utcnow()
        memories_created = counts.add + counts.update
        memories_updated = counts.reinforce + counts.delete
        await self.db.execute(
            """
            UPDATE consolidation_runs
            SET ended_at = $2, l2_processed = $3,
                memories_created = $4, memories_updated = $5,
                conflicts_resolved = $6,
                skills_created = $7, cost_usd = $8, status = $9,
                error_message = $10,
                reinforce_count = $11, add_count = $12, update_count = $13,
                delete_count = $14, skip_count = $15, failed_count = $16,
                cascade_telemetry = $17::jsonb
            WHERE id = $1
            """,
            run_id, ended_at, items_classified,
            memories_created, memories_updated,
            counts.update + counts.delete,
            skills_proposed, cost_usd, status, error_message,
            counts.reinforce, counts.add, counts.update,
            counts.delete, counts.skip, counts.failed,
            json.dumps(cascade_telemetry or {}),
        )
        return ConsolidationRunResult(
            run_id=run_id, tenant_id=tenant_id, user_id=user_id,
            started_at=started_at, ended_at=ended_at,
            items_classified=items_classified, counts=counts,
            skills_proposed=skills_proposed, cost_usd=cost_usd,
            status=status, error_message=error_message,  # type: ignore[arg-type]
        )
