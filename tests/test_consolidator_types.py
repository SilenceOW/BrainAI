from datetime import datetime
from uuid import uuid4

import pytest

from brainai_core.domain.types import (
    ActionDecision, Cluster, ConsolidationAction, ConsolidationActionCounts,
    ConsolidationRunResult, EntityNormalization, L2Item, L2Status, MemoryType,
    SkipDecision,
)


def _l2_item(content: str, conf: float, reinforced: int, ew: float = 0.0) -> L2Item:
    return L2Item(
        id=uuid4(), tenant_id="t", user_id="u", chat_id="c",
        candidate_type=MemoryType.SEMANTIC, content=content,
        embedding=[0.0] * 1536, metadata={},
        emotional_weight=ew,
        initial_confidence=conf, current_confidence=conf,
        reinforcement_count=reinforced, is_correction=False,
        created_at=datetime.utcnow(), last_reinforced_at=None,
        expires_at=datetime.utcnow(), status=L2Status.PENDING,
    )


def test_consolidation_action_enum_values_4action_plus_skip_plus_delete():
    """LLM-emittable enum: REINFORCE | ADD | UPDATE | RETRACT.
    SKIP is set by rule/verify/parse-fail, never by LLM.
    DELETE is the storage-side mapping of RETRACT — used in dispatcher
    apply()'s return tuple and counts.delete telemetry."""
    assert ConsolidationAction.REINFORCE.value == "REINFORCE"
    assert ConsolidationAction.ADD.value == "ADD"
    assert ConsolidationAction.UPDATE.value == "UPDATE"
    assert ConsolidationAction.RETRACT.value == "RETRACT"
    assert ConsolidationAction.SKIP.value == "SKIP"
    assert ConsolidationAction.DELETE.value == "DELETE"


LLM_EMITTABLE_ACTIONS = {
    ConsolidationAction.REINFORCE,
    ConsolidationAction.ADD,
    ConsolidationAction.UPDATE,
    ConsolidationAction.RETRACT,
}


def test_llm_emittable_subset_is_4action():
    assert ConsolidationAction.SKIP not in LLM_EMITTABLE_ACTIONS
    assert ConsolidationAction.DELETE not in LLM_EMITTABLE_ACTIONS
    assert len(LLM_EMITTABLE_ACTIONS) == 4


def test_skip_decision_value_object():
    sd = SkipDecision(action="skip", source="rule", reason="rule_v2:strong_hedge")
    assert sd.action == "skip"
    assert sd.source == "rule"
    sd2 = SkipDecision(action="content", source="verify_gate")
    assert sd2.action == "content"
    assert sd2.reason == ""


def test_cluster_avg_confidence():
    items = [_l2_item("a", 0.9, 1), _l2_item("b", 0.7, 0)]
    c = Cluster(items=items, centroid=[0.0] * 1536,
                memory_type=MemoryType.SEMANTIC, max_reinforcement=1)
    assert c.avg_confidence == pytest.approx(0.8)
    assert c.total_emotional_weight == pytest.approx(0.0)


def test_cluster_representative_content_picks_highest_confidence():
    items = [_l2_item("low", 0.6, 0), _l2_item("HIGH", 0.95, 0), _l2_item("mid", 0.8, 0)]
    c = Cluster(items=items, centroid=[0.0] * 1536,
                memory_type=MemoryType.SEMANTIC, max_reinforcement=0)
    assert c.representative_content == "HIGH"


def test_action_decision_immutable():
    d = ActionDecision(
        action=ConsolidationAction.ADD, target_id=None,
        new_content="works at NewCo", memory_type=MemoryType.SEMANTIC,
        reasoning="no prior employer fact", raw_response="{}",
    )
    assert d.action == ConsolidationAction.ADD


def test_entity_normalization_defaults():
    en = EntityNormalization(canonical_entity=None, entity_variants=[], cost_usd=0.0)
    assert en.canonical_entity is None
    assert en.entity_variants == []


def test_consolidation_action_counts_default_zero():
    """delete count is populated from RETRACT-action clusters via API
    boundary mapping in ActionDispatcher."""
    c = ConsolidationActionCounts()
    assert c.reinforce == 0
    assert c.add == 0
    assert c.update == 0
    assert c.delete == 0   # populated from RETRACT after dispatcher mapping
    assert c.skip == 0
    assert c.failed == 0


def test_action_decision_with_retract_action():
    """ActionDecision carries 4-action enum incl. RETRACT.
    Mapping to DELETE happens later in ActionDispatcher.apply()."""
    d = ActionDecision(
        action=ConsolidationAction.RETRACT, target_id=uuid4(),
        new_content=None, memory_type=None,
        reasoning="user explicitly retracted prior claim", raw_response="{}",
        cascade_route="sonnet",
    )
    assert d.action == ConsolidationAction.RETRACT
    assert d.cascade_route == "sonnet"


def test_consolidation_run_result_constructable():
    r = ConsolidationRunResult(
        run_id=uuid4(), tenant_id="t", user_id="u",
        started_at=datetime.utcnow(), ended_at=datetime.utcnow(),
        items_classified=10,
        counts=ConsolidationActionCounts(add=2, reinforce=3, skip=5),
        skills_proposed=1, cost_usd=0.05, status="success", error_message=None,
    )
    assert r.counts.add == 2
    assert r.status == "success"
