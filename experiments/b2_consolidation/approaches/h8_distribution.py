"""H8: action class distribution analysis — pure, no LLM.

Reads dataset.jsonl, counts gold_action / difficulty / language / topic /
memory_type / cluster_size, writes results/h8_action_distribution.json.

This is a calibration / sanity check, not a competitive hypothesis. It runs
"for free" (no API cost) and is always part of Tier 1.

Output keys:
  - total_cases
  - by_action: {ADD: int, REINFORCE: int, UPDATE: int, DELETE: int, SKIP: int}
  - by_action_ratio: {ADD: 0..1, ...}
  - by_difficulty: {easy: int, medium: int, adversarial: int}
  - by_language: {ru: int, en: int}
  - by_topic: {work: int, ...}
  - by_gold_memory_type: {episodic: int, ...}
  - cluster_size_histogram: {1: int, 2: int, 3: int, ...}
  - existing_facts_size_stats: {min, max, mean, median}
  - target_distribution: ratios from HYPOTHESES.md (for comparison)
  - drift: action_ratio - target_ratio (signed, per action)

The harness calls run() once with the loaded dataset; no API/openrouter access
is needed. The harness writes the JSON to results/h8_action_distribution.json
and surfaces a single one-line summary in the per-hypothesis loop.
"""

from __future__ import annotations

import statistics
from typing import Any

# Target distribution per HYPOTHESES.md §"Dataset design"
TARGET_ACTION_RATIO = {
    "ADD": 0.40,
    "REINFORCE": 0.15,
    "UPDATE": 0.15,
    "DELETE": 0.10,
    "SKIP": 0.20,
}


def analyze(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute the distribution analysis. Pure function — no I/O."""
    total = len(cases)
    by_action: dict[str, int] = {}
    by_difficulty: dict[str, int] = {}
    by_language: dict[str, int] = {}
    by_topic: dict[str, int] = {}
    by_mem_type: dict[str, int] = {}
    cluster_size_hist: dict[int, int] = {}
    existing_sizes: list[int] = []

    for c in cases:
        action = c.get("gold_action", "?")
        by_action[action] = by_action.get(action, 0) + 1

        diff = c.get("difficulty", "?")
        by_difficulty[diff] = by_difficulty.get(diff, 0) + 1

        lang = c.get("language", "?")
        by_language[lang] = by_language.get(lang, 0) + 1

        topic = c.get("topic", "?")
        by_topic[topic] = by_topic.get(topic, 0) + 1

        mtype = c.get("gold_memory_type", "?")
        by_mem_type[mtype] = by_mem_type.get(mtype, 0) + 1

        cluster = c.get("cluster") or {}
        items = cluster.get("items") or []
        n_items = len(items)
        cluster_size_hist[n_items] = cluster_size_hist.get(n_items, 0) + 1

        existing_sizes.append(len(c.get("existing_facts") or []))

    # Ratios
    by_action_ratio = {k: (v / total if total else 0.0) for k, v in by_action.items()}
    drift = {
        k: round(by_action_ratio.get(k, 0.0) - TARGET_ACTION_RATIO.get(k, 0.0), 4)
        for k in TARGET_ACTION_RATIO
    }

    if existing_sizes:
        existing_stats = {
            "min": min(existing_sizes),
            "max": max(existing_sizes),
            "mean": round(statistics.mean(existing_sizes), 2),
            "median": int(statistics.median(existing_sizes)),
        }
    else:
        existing_stats = {"min": 0, "max": 0, "mean": 0.0, "median": 0}

    return {
        "total_cases": total,
        "by_action": by_action,
        "by_action_ratio": {k: round(v, 4) for k, v in by_action_ratio.items()},
        "target_action_ratio": TARGET_ACTION_RATIO,
        "drift": drift,
        "by_difficulty": by_difficulty,
        "by_language": by_language,
        "by_topic": by_topic,
        "by_gold_memory_type": by_mem_type,
        "cluster_size_histogram": cluster_size_hist,
        "existing_facts_size_stats": existing_stats,
    }


def one_line_summary(report: dict[str, Any]) -> str:
    """Compact summary for harness console output."""
    n = report["total_cases"]
    a = report["by_action"]
    drift = report["drift"]
    return (
        f"H8 distribution: N={n}, "
        f"ADD={a.get('ADD', 0)} REINF={a.get('REINFORCE', 0)} "
        f"UPD={a.get('UPDATE', 0)} DEL={a.get('DELETE', 0)} "
        f"SKIP={a.get('SKIP', 0)} | drift={drift}"
    )
