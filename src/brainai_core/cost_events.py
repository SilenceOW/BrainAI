"""Cost-events read model: aggregations for Usage screen."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass(frozen=True)
class CostBreakdownEntry:
    key: str
    category: str  # "pipeline_stage" | "agent" | "model"
    cost_usd: float
    count: int


def aggregate_cost_breakdown(
    events: Iterable[Mapping[str, object]],
) -> dict[str, object]:
    """Aggregate raw cost-event rows into 3 breakdowns + total.

    Each event must have: pipeline_stage, agent, model, cost_usd, occurred_at.
    """
    by_stage: dict[str, list[float]] = {}
    by_agent: dict[str, list[float]] = {}
    by_model: dict[str, list[float]] = {}
    total = 0.0

    for ev in events:
        cost = float(ev["cost_usd"])
        total += cost
        by_stage.setdefault(str(ev["pipeline_stage"]), []).append(cost)
        agent = ev.get("agent")
        if agent:
            by_agent.setdefault(str(agent), []).append(cost)
        by_model.setdefault(str(ev["model"]), []).append(cost)

    def entries(d: dict[str, list[float]], cat: str) -> list[CostBreakdownEntry]:
        return [
            CostBreakdownEntry(
                key=k, category=cat, cost_usd=sum(v), count=len(v)
            )
            for k, v in sorted(d.items(), key=lambda kv: -sum(kv[1]))
        ]

    return {
        "total_usd": total,
        "by_stage": entries(by_stage, "pipeline_stage"),
        "by_agent": entries(by_agent, "agent"),
        "by_model": entries(by_model, "model"),
    }
