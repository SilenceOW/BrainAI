"""R2.H2: rule-based SKIP filter evaluation on adversarial cases.

This is a pure rule-evaluation experiment — NO LLM calls. We take the same
SKIP rule that R1 H3 used (`rule_says_skip` in h3_rule_skip_4action) and
apply it to a hand-crafted 30-case adversarial dataset that targets the rule's
known weak spots:

  Tier A (15 cases) — should SKIP. The rule should fire here.
    - Subtle hedges
    - Hypotheticals
    - Sarcasm/jokes
    - Third-party gossip

  Tier B (15 cases) — should NOT skip. These are factual cases that may
    *contain* hedge tokens or have low-medium confidence numbers, but the
    factual content is real. Rule precision is measured here.

Outputs:
    results/r2_h2_adversarial_skip.jsonl — per-case rule decisions
    results/r2_h2_adversarial_skip_summary.json — aggregate metrics

Cost: $0 (no API calls).
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from experiments.b2_consolidation.approaches.h3_rule_skip_4action import rule_says_skip


DIR = Path(__file__).parents[1]
DATASET = DIR / "dataset_adversarial_skip.jsonl"
RESULTS_DIR = DIR / "results"


def load_cases(path: Path = DATASET) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def evaluate() -> dict:
    """Run the rule against the adversarial dataset, compute precision/recall."""
    cases = load_cases()
    if not cases:
        return {"error": f"adversarial dataset missing at {DATASET}"}

    rows = []
    tp = fp = tn = fn = 0
    by_tier: dict[str, dict[str, int]] = {"A": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
                                            "B": {"tp": 0, "fp": 0, "fn": 0, "tn": 0}}

    for case in cases:
        rule_skip, reason = rule_says_skip(case)
        gold_skip = case["gold_action"] == "SKIP"
        tier = "A" if case["id"].startswith("a") else "B"

        if gold_skip and rule_skip:
            tp += 1
            by_tier[tier]["tp"] += 1
            verdict = "TP"
        elif gold_skip and not rule_skip:
            fn += 1
            by_tier[tier]["fn"] += 1
            verdict = "FN"
        elif (not gold_skip) and rule_skip:
            fp += 1
            by_tier[tier]["fp"] += 1
            verdict = "FP"
        else:
            tn += 1
            by_tier[tier]["tn"] += 1
            verdict = "TN"

        rows.append({
            "case_id": case["id"],
            "tier": tier,
            "language": case["language"],
            "topic": case["topic"],
            "difficulty": case["difficulty"],
            "gold_action": case["gold_action"],
            "rule_decision": "SKIP" if rule_skip else "NOT_SKIP",
            "rule_reason": reason,
            "verdict": verdict,
            "rationale": case.get("rationale", ""),
        })

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    summary = {
        "n_cases": len(cases),
        "n_tier_a": sum(1 for r in rows if r["tier"] == "A"),
        "n_tier_b": sum(1 for r in rows if r["tier"] == "B"),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "skip_precision": precision,
        "skip_recall": recall,
        "skip_f1": f1,
        "by_tier": by_tier,
        "false_positives": [r for r in rows if r["verdict"] == "FP"],
        "false_negatives": [r for r in rows if r["verdict"] == "FN"],
    }
    return {"summary": summary, "rows": rows}


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    out = evaluate()
    if "error" in out:
        print(out["error"])
        return
    summary = out["summary"]
    rows = out["rows"]

    # Per-case JSONL
    out_path = RESULTS_DIR / "r2_h2_adversarial_skip.jsonl"
    with out_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Summary JSON
    summary_path = RESULTS_DIR / "r2_h2_adversarial_skip_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    # Print one-line summary
    print(f"R2.H2 (adversarial SKIP): n={summary['n_cases']} "
          f"P={summary['skip_precision']:.3f} R={summary['skip_recall']:.3f} "
          f"F1={summary['skip_f1']:.3f} "
          f"TP={summary['tp']} FP={summary['fp']} TN={summary['tn']} FN={summary['fn']}")
    print(f"  by_tier: A={summary['by_tier']['A']}  B={summary['by_tier']['B']}")
    if summary['false_negatives']:
        print(f"  FN cases (rule MISSED skip):")
        for r in summary['false_negatives']:
            print(f"    {r['case_id']} ({r['tier']}, {r['language']}): {r['rationale'][:80]}")
    if summary['false_positives']:
        print(f"  FP cases (rule FALSE-FIRED on factual):")
        for r in summary['false_positives']:
            print(f"    {r['case_id']} ({r['tier']}, {r['language']}): {r['rule_reason']}")
    print(f"\n  → {out_path}")
    print(f"  → {summary_path}")


if __name__ == "__main__":
    main()
