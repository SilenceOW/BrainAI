"""Unit tests for cost-events read model."""
import pytest
from datetime import datetime, timezone, timedelta

from brainai_core.cost_events import (
    aggregate_cost_breakdown,
    CostBreakdownEntry,
)


def _ev(stage: str, agent: str, model: str, cost: float, days_ago: int = 0):
    return {
        "pipeline_stage": stage,
        "agent": agent,
        "model": model,
        "cost_usd": cost,
        "occurred_at": datetime.now(timezone.utc) - timedelta(days=days_ago),
    }


def test_aggregates_by_stage():
    events = [
        _ev("embed", "agent-a", "voyage-3", 0.10),
        _ev("embed", "agent-b", "voyage-3", 0.20),
        _ev("recall", "agent-a", "claude-sonnet", 1.50),
    ]
    out = aggregate_cost_breakdown(events)
    by_stage = {e.key: e.cost_usd for e in out["by_stage"]}
    assert by_stage == {"embed": pytest.approx(0.30), "recall": pytest.approx(1.50)}


def test_aggregates_by_model():
    events = [
        _ev("recall", "a", "claude-opus", 3.00),
        _ev("recall", "b", "claude-opus", 2.00),
        _ev("embed", "c", "voyage-3", 0.05),
    ]
    out = aggregate_cost_breakdown(events)
    by_model = {e.key: e.count for e in out["by_model"]}
    assert by_model == {"claude-opus": 2, "voyage-3": 1}


def test_total():
    events = [_ev("embed", "a", "m", 0.50), _ev("recall", "b", "m", 1.50)]
    out = aggregate_cost_breakdown(events)
    assert out["total_usd"] == pytest.approx(2.00)
