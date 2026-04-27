import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pytest

from brainai_core.domain.types import Cluster, L2Item, L2Status, MemoryType
from brainai_core.services.consolidation.skip_rule import ExpandedSkipRule

FIXTURES = [
    json.loads(line)
    for line in (Path(__file__).parent / "fixtures" / "skip_rule_cases.json").read_text().splitlines()
    if line.strip()
]


def _cluster_from_fixture(case: dict) -> Cluster:
    cluster_data = case.get("cluster", {})
    items_data = cluster_data.get("items", [])
    items = []
    for it in items_data:
        items.append(L2Item(
            id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
            candidate_type=MemoryType.SEMANTIC, content=it.get("content", ""),
            embedding=[0.0] * 1536, metadata={},
            emotional_weight=float(it.get("emotional_weight", 0.0)),
            initial_confidence=float(it.get("confidence", 0.0)),
            current_confidence=float(it.get("confidence", 0.0)),
            reinforcement_count=int(it.get("reinforcement_count", 0)),
            is_correction=bool(it.get("is_correction", False)),
            created_at=datetime.utcnow(), last_reinforced_at=None,
            expires_at=datetime.utcnow(), status=L2Status.PENDING,
        ))
    return Cluster(
        items=items, centroid=[0.0] * 1536,
        memory_type=MemoryType.SEMANTIC,
        max_reinforcement=max((i.reinforcement_count for i in items), default=0),
    )


def test_strong_hedge_fires_regardless_of_confidence():
    rule = ExpandedSkipRule()
    item = L2Item(
        id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
        candidate_type=MemoryType.SEMANTIC,
        content="If I were a billionaire I would buy a yacht",
        embedding=[0.0] * 1536, metadata={},
        emotional_weight=0.0,
        initial_confidence=0.95, current_confidence=0.95,
        reinforcement_count=0, is_correction=False,
        created_at=datetime.utcnow(), last_reinforced_at=None,
        expires_at=datetime.utcnow(), status=L2Status.PENDING,
    )
    cluster = Cluster(items=[item], centroid=[0.0] * 1536,
                      memory_type=MemoryType.SEMANTIC, max_reinforcement=0)
    matched, reason = rule.matches(cluster)
    assert matched is True
    assert "strong_hedge" in reason


def test_low_avg_conf_fires():
    rule = ExpandedSkipRule()
    item = L2Item(
        id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
        candidate_type=MemoryType.SEMANTIC,
        content="some non-hedged text",
        embedding=[0.0] * 1536, metadata={},
        emotional_weight=0.0,
        initial_confidence=0.30, current_confidence=0.30,
        reinforcement_count=0, is_correction=False,
        created_at=datetime.utcnow(), last_reinforced_at=None,
        expires_at=datetime.utcnow(), status=L2Status.PENDING,
    )
    cluster = Cluster(items=[item], centroid=[0.0] * 1536,
                      memory_type=MemoryType.SEMANTIC, max_reinforcement=0)
    matched, _ = rule.matches(cluster)
    assert matched is True


def test_soft_hedge_with_low_conf_fires():
    rule = ExpandedSkipRule()
    item = L2Item(
        id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
        candidate_type=MemoryType.SEMANTIC,
        content="I think I might learn Spanish",
        embedding=[0.0] * 1536, metadata={},
        emotional_weight=0.0,
        initial_confidence=0.50, current_confidence=0.50,
        reinforcement_count=0, is_correction=False,
        created_at=datetime.utcnow(), last_reinforced_at=None,
        expires_at=datetime.utcnow(), status=L2Status.PENDING,
    )
    cluster = Cluster(items=[item], centroid=[0.0] * 1536,
                      memory_type=MemoryType.SEMANTIC, max_reinforcement=0)
    matched, reason = rule.matches(cluster)
    assert matched is True
    assert "soft_hedge" in reason


def test_factual_high_conf_does_not_fire():
    rule = ExpandedSkipRule()
    item = L2Item(
        id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
        candidate_type=MemoryType.SEMANTIC,
        content="works at Alles as CTO",
        embedding=[0.0] * 1536, metadata={},
        emotional_weight=0.0,
        initial_confidence=0.95, current_confidence=0.95,
        reinforcement_count=2, is_correction=False,
        created_at=datetime.utcnow(), last_reinforced_at=None,
        expires_at=datetime.utcnow(), status=L2Status.PENDING,
    )
    cluster = Cluster(items=[item], centroid=[0.0] * 1536,
                      memory_type=MemoryType.SEMANTIC, max_reinforcement=2)
    matched, _ = rule.matches(cluster)
    assert matched is False


def test_against_validated_adversarial_dataset_recall_1_0():
    """Replay all SKIP cases from adversarial dataset; assert rule fires
    on every gold-SKIP. (B2 R3.H2 validation: recall 1.0.)"""
    rule = ExpandedSkipRule()
    skip_cases = [c for c in FIXTURES if c.get("gold_action") == "SKIP"]
    assert len(skip_cases) > 0
    missed = []
    for case in skip_cases:
        cluster = _cluster_from_fixture(case)
        matched, _ = rule.matches(cluster)
        if not matched:
            missed.append(case.get("id"))
    assert missed == [], f"rule missed gold-SKIP cases: {missed}"
