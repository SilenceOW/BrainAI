from datetime import datetime
from uuid import uuid4

import pytest

from brainai_core.domain.types import L2Item, L2Status, MemoryType
from brainai_core.services.consolidation.clustering import ClusteringService


def _item(content: str, emb: list[float], reinforced: int = 0,
          mtype: MemoryType = MemoryType.SEMANTIC) -> L2Item:
    # Pad embedding to 1536 dims
    full = list(emb) + [0.0] * (1536 - len(emb))
    return L2Item(
        id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
        candidate_type=mtype, content=content,
        embedding=full, metadata={}, emotional_weight=0.0,
        initial_confidence=0.9, current_confidence=0.9,
        reinforcement_count=reinforced, is_correction=False,
        created_at=datetime.utcnow(), last_reinforced_at=None,
        expires_at=datetime.utcnow(), status=L2Status.PENDING,
    )


def test_cosine_identical():
    s = ClusteringService()
    assert s.cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert s.cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert s.cosine([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


def test_cosine_zero_vector_returns_zero():
    s = ClusteringService()
    assert s.cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_centroid_is_unit_normalized():
    s = ClusteringService()
    items = [_item("a", [1.0, 0.0]), _item("b", [0.0, 1.0])]
    c = s.centroid(items)
    norm = sum(x * x for x in c) ** 0.5
    assert norm == pytest.approx(1.0)


def test_cluster_empty_returns_empty():
    s = ClusteringService()
    assert s.cluster([]) == []


def test_cluster_single_item():
    s = ClusteringService()
    clusters = s.cluster([_item("a", [1.0, 0.0])])
    assert len(clusters) == 1
    assert len(clusters[0].items) == 1


def test_cluster_two_similar_merged():
    s = ClusteringService()
    items = [
        _item("works at Alles", [1.0, 0.0, 0.0]),
        _item("works at Alles as CTO", [0.999, 0.04, 0.0]),  # cos ≈ 0.999
    ]
    clusters = s.cluster(items)
    assert len(clusters) == 1
    assert len(clusters[0].items) == 2


def test_cluster_two_distinct_split():
    s = ClusteringService()
    items = [
        _item("works at Alles", [1.0, 0.0, 0.0]),
        _item("lives in Berlin", [0.0, 1.0, 0.0]),
    ]
    clusters = s.cluster(items)
    assert len(clusters) == 2


def test_cluster_borderline_below_threshold():
    s = ClusteringService(cosine_threshold=0.85)
    # Vectors with cos ≈ 0.6 — below 0.85
    items = [
        _item("a", [1.0, 0.0, 0.0]),
        _item("b", [0.6, 0.8, 0.0]),
    ]
    clusters = s.cluster(items)
    assert len(clusters) == 2


def test_cluster_max_reinforcement_picked():
    s = ClusteringService()
    items = [
        _item("a", [1.0, 0.0], reinforced=2),
        _item("b", [0.999, 0.04], reinforced=5),
        _item("c", [0.998, 0.05], reinforced=1),
    ]
    clusters = s.cluster(items)
    assert len(clusters) == 1
    assert clusters[0].max_reinforcement == 5


def test_cluster_memory_type_preserved():
    s = ClusteringService()
    items = [_item("a", [1.0, 0.0], mtype=MemoryType.EPISODIC)]
    clusters = s.cluster(items)
    assert clusters[0].memory_type == MemoryType.EPISODIC


def test_cluster_caller_must_pre_split_by_type():
    """ClusteringService anchors on the most-recent item (sorted created_at DESC);
    mixing types is a caller bug. Sanity check: when caller fails to pre-split,
    cluster.memory_type silently inherits the newer item's type — which is
    arbitrary from the caller's perspective. The contract is "caller MUST pre-split"."""
    from datetime import timedelta
    s = ClusteringService()
    older = _item("a", [1.0, 0.0], mtype=MemoryType.SEMANTIC)
    newer = _item("b", [0.99, 0.05], mtype=MemoryType.EPISODIC)
    # Force deterministic ordering: 'newer' has later created_at than 'older'.
    object.__setattr__(newer, "created_at", older.created_at + timedelta(seconds=1))
    clusters = s.cluster([older, newer])
    # 'newer' seeds the centroid because of created_at DESC sort, so its
    # candidate_type wins. This demonstrates why caller must pre-split.
    assert clusters[0].memory_type == MemoryType.EPISODIC
