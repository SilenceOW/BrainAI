"""Greedy single-pass cosine clustering for L2 candidates.
Caller MUST pre-split items by memory_type before calling cluster()."""

from __future__ import annotations

import math

from brainai_core.domain.types import Cluster, L2Item, MemoryType

DEFAULT_COSINE_THRESHOLD = 0.85


class ClusteringService:
    def __init__(self, cosine_threshold: float = DEFAULT_COSINE_THRESHOLD):
        self.threshold = cosine_threshold

    def cluster(self, items: list[L2Item]) -> list[Cluster]:
        """Group items into clusters via greedy single-pass cosine.
        Each item joins the first existing cluster whose centroid has
        cosine ≥ threshold; otherwise it starts a new cluster.
        Items processed in created_at DESC order so newer items seed centroids."""
        if not items:
            return []
        sorted_items = sorted(items, key=lambda i: i.created_at, reverse=True)

        # Mutable state during clustering
        cluster_items: list[list[L2Item]] = []
        cluster_centroids: list[list[float]] = []
        anchor_types: list[MemoryType] = []

        for item in sorted_items:
            placed = False
            for idx, c_emb in enumerate(cluster_centroids):
                if self.cosine(item.embedding, c_emb) >= self.threshold:
                    cluster_items[idx].append(item)
                    # recompute centroid for that cluster
                    cluster_centroids[idx] = self.centroid_raw(cluster_items[idx])
                    placed = True
                    break
            if not placed:
                cluster_items.append([item])
                cluster_centroids.append(list(item.embedding))
                anchor_types.append(item.candidate_type)

        return [
            Cluster(
                items=items_in_cluster,
                centroid=cluster_centroids[i],
                memory_type=anchor_types[i],
                max_reinforcement=max(it.reinforcement_count
                                       for it in items_in_cluster),
            )
            for i, items_in_cluster in enumerate(cluster_items)
        ]

    @staticmethod
    def cosine(a: list[float], b: list[float]) -> float:
        if len(a) != len(b):
            raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
        dot = 0.0
        na = 0.0
        nb = 0.0
        for x, y in zip(a, b):
            dot += x * y
            na += x * x
            nb += y * y
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (math.sqrt(na) * math.sqrt(nb))

    @staticmethod
    def centroid(items: list[L2Item]) -> list[float]:
        return ClusteringService.centroid_raw(items)

    @staticmethod
    def centroid_raw(items: list[L2Item]) -> list[float]:
        if not items:
            return []
        dim = len(items[0].embedding)
        acc = [0.0] * dim
        for it in items:
            for i, v in enumerate(it.embedding):
                acc[i] += v
        n = len(items)
        mean = [v / n for v in acc]
        norm = math.sqrt(sum(v * v for v in mean))
        if norm == 0.0:
            return mean
        return [v / norm for v in mean]
