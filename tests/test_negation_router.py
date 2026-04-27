from datetime import datetime
from uuid import uuid4

import pytest

from brainai_core.domain.types import Cluster, L2Item, L2Status, MemoryType
from brainai_core.services.consolidation.negation_regex import NegationCascadeRouter


def _cluster(text: str) -> Cluster:
    item = L2Item(
        id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
        candidate_type=MemoryType.SEMANTIC, content=text,
        embedding=[0.0] * 1536, metadata={},
        emotional_weight=0.0,
        initial_confidence=0.9, current_confidence=0.9,
        reinforcement_count=0, is_correction=False,
        created_at=datetime.utcnow(), last_reinforced_at=None,
        expires_at=datetime.utcnow(), status=L2Status.PENDING,
    )
    return Cluster(items=[item], centroid=[0.0] * 1536,
                   memory_type=MemoryType.SEMANTIC, max_reinforcement=0)


@pytest.mark.parametrize("text", [
    "больше не работает в Альфе",
    "перестал курить с понедельника",
    "stopped drinking coffee",
    "no longer at OldCorp",
    "broke up with Marc",
    "уволился из компании",
    "расстался с Дашей",
    "I quit smoking",
    "abandoned the project",
    "doesn't play tennis anymore",
])
def test_matches_negation_cues(text):
    router = NegationCascadeRouter()
    matched, _ = router.matches(_cluster(text))
    assert matched is True


@pytest.mark.parametrize("text", [
    "works at NewCo",
    "moved to Berlin",
    "started a new project",
    "стал капитаном команды",
    "теперь живёт в Москве",
])
def test_does_not_match_factual_or_update(text):
    router = NegationCascadeRouter()
    matched, _ = router.matches(_cluster(text))
    assert matched is False
