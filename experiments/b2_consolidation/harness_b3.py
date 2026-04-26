"""B3 harness — measure the LLM-verify gate (B3.H1) against rule-only baseline.

Combined adversarial set:
  1. dataset_adversarial_skip.jsonl (R2's 40 cases, used in R3.H2 eval)
  2. dataset_skip_borderline.jsonl  (25 new B3 borderline cases)

For each case we measure:

  a) rule_only_baseline — what R3.H2 v2 alone would predict.
     - rule says SKIP → predicted SKIP
     - rule says NOT_SKIP → predicted "NOT_SKIP" (for binary metric)
        (we don't need full LLM-pipeline simulation here; the SKIP precision
         is the only metric that depends on rule output)

  b) B3.H1 — full pipeline (rule + verify gate + rescue path).
     - rule says NOT_SKIP → not a SKIP prediction (the LLM pipeline takes over)
     - rule says SKIP, verify trigger False → predict SKIP
     - rule says SKIP, verify says SKIP → predict SKIP
     - rule says SKIP, verify says CONTENT → R3.H5 pipeline runs
        (final action ∈ {ADD, REINFORCE, UPDATE, DELETE}; SKIP=False)

We then compute:

  SKIP precision = TP / (TP + FP), where TP = correctly predicted SKIP,
                                       FP = predicted SKIP, gold ≠ SKIP
  SKIP recall    = TP / (TP + FN), FN = gold SKIP, predicted ≠ SKIP
  Added cost     = mean(cost_usd) over LLM-verified cases
                 — also expressed as effective overhead per cluster
                   (verify_call_rate × mean_verify_cost)
  Latency overhead = mean verify latency on triggered cases.

Decision criteria (B3 spec):
  * SKIP precision ≥ 0.92 (FP ≤ 8%)
  * SKIP recall    ≥ 0.90
  * Added cost     ≤ $0.0005/cluster overall
  * All three → adopt; any fail → reject.

Usage:
    uv run python -m experiments.b2_consolidation.harness_b3
    uv run python -m experiments.b2_consolidation.harness_b3 --concurrency 5
    uv run python -m experiments.b2_consolidation.harness_b3 --budget-cap 0.80
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from brainai_core.adapters.openrouter import OpenRouterAdapter

# Load .env early.
load_dotenv(Path(__file__).parents[2] / ".env")

# Make package-relative imports work whether run as -m or as a script.
from experiments.b2_consolidation.harness import load_dataset, RESULTS_DIR
from experiments.b2_consolidation.approaches.r3_h2_expanded_skip import (
    rule_says_skip_v2,
)
from experiments.b2_consolidation.approaches.b3_h1_skip_verify import (
    classify as b3_h1_classify,
    needs_verify,
    haiku_verify,
    normal_pipeline,
)
from experiments.b2_consolidation.registry import Prediction


DIR = Path(__file__).parent
ADVERSARIAL_DATASET = DIR / "dataset_adversarial_skip.jsonl"
BORDERLINE_DATASET = DIR / "dataset_skip_borderline.jsonl"


# ── Rule-only baseline ──────────────────────────────────────────────────────


def rule_only_baseline(cases: list[dict]) -> list[dict]:
    """Run the R3.H2 v2 SKIP rule on each case. Output one row per case
    with predicted_skip = True/False and gold_skip = True/False."""
    rows = []
    for c in cases:
        skip, reason = rule_says_skip_v2(c)
        rows.append({
            "case_id": c["id"],
            "gold_action": c["gold_action"],
            "gold_skip": c["gold_action"] == "SKIP",
            "predicted_skip": skip,
            "predicted_action": "SKIP" if skip else "NOT_SKIP",
            "rule_reason": reason,
            "verify_triggered": False,
            "verify_decision": None,
            "verify_cost": 0.0,
            "verify_latency_ms": 0.0,
        })
    return rows


# ── B3.H1 batch runner ──────────────────────────────────────────────────────


async def run_b3_h1(cases: list[dict], openrouter: OpenRouterAdapter,
                    concurrency: int, budget_cap: float
                    ) -> tuple[list[dict], float]:
    """Run B3.H1 on every case. Returns (rows, total_cost).

    Each row records:
      - rule_decision (SKIP / NOT_SKIP), rule_reason
      - verify_triggered (bool), verify_decision (SKIP/CONTENT/None)
      - verify_cost, verify_latency_ms
      - rescue_pipeline_cost, rescue_pipeline_latency_ms (if rescued)
      - predicted_action (final output: SKIP or one of ADD/REINF/UPD/DEL)
      - prediction_correct_skip (binary: predicted_skip == gold_skip)
    """
    sem = asyncio.Semaphore(concurrency)
    cumulative_cost = 0.0
    cost_lock = asyncio.Lock()
    aborted = False
    rows: list[dict | None] = [None] * len(cases)

    async def one(idx: int, case: dict) -> None:
        nonlocal cumulative_cost, aborted
        if aborted:
            return
        async with sem:
            row: dict = {
                "case_id": case["id"],
                "gold_action": case["gold_action"],
                "gold_skip": case["gold_action"] == "SKIP",
                "rule_decision": None,
                "rule_reason": "",
                "verify_triggered": False,
                "verify_decision": None,
                "verify_cost": 0.0,
                "verify_latency_ms": 0.0,
                "rescue_pipeline_cost": 0.0,
                "rescue_pipeline_latency_ms": 0.0,
                "predicted_action": None,
                "predicted_skip": None,
                "skip_verdict": None,
                "raw_response": "",
                "error": None,
            }
            try:
                rule_skip, rule_reason = rule_says_skip_v2(case)
                row["rule_decision"] = "SKIP" if rule_skip else "NOT_SKIP"
                row["rule_reason"] = rule_reason

                if not rule_skip:
                    # Rule says NOT_SKIP — full pipeline runs (no verify).
                    pred = await normal_pipeline(case, openrouter)
                    row["predicted_action"] = pred.predicted_action
                    row["raw_response"] = pred.raw_response[:200]
                    row["rescue_pipeline_cost"] = pred.cost_usd
                    row["rescue_pipeline_latency_ms"] = pred.latency_ms
                    row["error"] = pred.error
                else:
                    # Rule says SKIP. Check verify-gate trigger.
                    trigger = needs_verify(case)
                    row["verify_triggered"] = trigger
                    if not trigger:
                        # Trust rule.
                        row["predicted_action"] = "SKIP"
                        row["raw_response"] = (
                            f"v2_{rule_reason}|verify_skipped:no_trigger"
                        )
                    else:
                        # Run verify.
                        decision, vcost, vlat, vraw = await haiku_verify(
                            case, openrouter
                        )
                        row["verify_decision"] = decision
                        row["verify_cost"] = vcost
                        row["verify_latency_ms"] = vlat
                        if decision == "SKIP":
                            row["predicted_action"] = "SKIP"
                            row["raw_response"] = (
                                f"v2_{rule_reason}|verify=SKIP|raw={vraw[:60]!r}"
                            )
                        else:
                            # Rescue path
                            pred = await normal_pipeline(
                                case, openrouter,
                                verify_cost=0.0, verify_latency=0.0,
                                verify_raw=vraw, verify_decision="CONTENT",
                            )
                            row["predicted_action"] = pred.predicted_action
                            row["raw_response"] = pred.raw_response[:200]
                            row["rescue_pipeline_cost"] = pred.cost_usd
                            row["rescue_pipeline_latency_ms"] = pred.latency_ms
                            row["error"] = pred.error

                row["predicted_skip"] = row["predicted_action"] == "SKIP"
                row["skip_verdict"] = (
                    "TP" if row["gold_skip"] and row["predicted_skip"] else
                    "FP" if (not row["gold_skip"]) and row["predicted_skip"] else
                    "FN" if row["gold_skip"] and (not row["predicted_skip"]) else
                    "TN"
                )
            except Exception as e:
                row["error"] = f"runner_failed: {e}"
                row["predicted_action"] = "SKIP"  # defensive: failures count as SKIP
                row["predicted_skip"] = True
                row["skip_verdict"] = (
                    "TP" if row["gold_skip"] else "FP"
                )
            rows[idx] = row

            async with cost_lock:
                total = (
                    (row.get("verify_cost") or 0.0)
                    + (row.get("rescue_pipeline_cost") or 0.0)
                )
                cumulative_cost += total
                if cumulative_cost > budget_cap and not aborted:
                    print(f"!! Budget cap ${budget_cap:.2f} exceeded at "
                          f"case {case['id']}. Aborting.", file=sys.stderr)
                    aborted = True

    print(f"Running B3.H1 on {len(cases)} cases (concurrency={concurrency})...",
          file=sys.stderr)
    await asyncio.gather(*(one(i, c) for i, c in enumerate(cases)))

    final_rows: list[dict] = []
    for i, r in enumerate(rows):
        if r is None:
            final_rows.append({
                "case_id": cases[i]["id"],
                "gold_action": cases[i]["gold_action"],
                "gold_skip": cases[i]["gold_action"] == "SKIP",
                "predicted_action": "SKIP",
                "predicted_skip": True,
                "skip_verdict": "TP" if cases[i]["gold_action"] == "SKIP" else "FP",
                "error": "aborted",
            })
        else:
            final_rows.append(r)
    return final_rows, cumulative_cost


# ── Metrics ─────────────────────────────────────────────────────────────────


def skip_metrics(rows: list[dict]) -> dict:
    """Compute SKIP P/R/F1 and supporting stats from rows containing
    'gold_skip' and 'predicted_skip'."""
    tp = sum(1 for r in rows if r["gold_skip"] and r["predicted_skip"])
    fp = sum(1 for r in rows if (not r["gold_skip"]) and r["predicted_skip"])
    fn = sum(1 for r in rows if r["gold_skip"] and (not r["predicted_skip"]))
    tn = sum(1 for r in rows if (not r["gold_skip"]) and (not r["predicted_skip"]))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )
    return {
        "n": len(rows),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "skip_precision": precision,
        "skip_recall": recall,
        "skip_f1": f1,
        "false_positives": [
            {"case_id": r["case_id"], "gold_action": r["gold_action"],
             "rule_reason": r.get("rule_reason"),
             "verify_decision": r.get("verify_decision"),
             "predicted_action": r.get("predicted_action")}
            for r in rows if r.get("skip_verdict") == "FP"
        ],
        "false_negatives": [
            {"case_id": r["case_id"], "gold_action": r["gold_action"],
             "rule_reason": r.get("rule_reason"),
             "verify_decision": r.get("verify_decision"),
             "predicted_action": r.get("predicted_action")}
            for r in rows if r.get("skip_verdict") == "FN"
        ],
    }


def cost_overhead(rows: list[dict]) -> dict:
    """Compute verify-call overhead and total cost from B3.H1 rows."""
    n = len(rows)
    n_triggered = sum(1 for r in rows if r.get("verify_triggered"))
    verify_costs = [r.get("verify_cost", 0.0) for r in rows if r.get("verify_triggered")]
    rescue_costs = [
        r.get("rescue_pipeline_cost", 0.0) for r in rows
        if r.get("verify_decision") == "CONTENT"
    ]
    verify_latencies = [
        r.get("verify_latency_ms", 0.0) for r in rows if r.get("verify_triggered")
    ]
    total_cost = sum(
        (r.get("verify_cost") or 0.0) + (r.get("rescue_pipeline_cost") or 0.0)
        for r in rows
    )
    mean_verify_call = (
        statistics.mean(verify_costs) if verify_costs else 0.0
    )
    mean_rescue_call = (
        statistics.mean(rescue_costs) if rescue_costs else 0.0
    )
    return {
        "n": n,
        "n_verify_triggered": n_triggered,
        "verify_trigger_rate": (n_triggered / n) if n else 0.0,
        "mean_verify_cost_per_call": mean_verify_call,
        "effective_verify_overhead_per_cluster": (
            mean_verify_call * (n_triggered / n) if n else 0.0
        ),
        "mean_rescue_cost_per_call": mean_rescue_call,
        "total_cost_usd": total_cost,
        "mean_total_cost_per_cluster": total_cost / n if n else 0.0,
        "verify_latency_p95_ms": (
            sorted(verify_latencies)[int(len(verify_latencies) * 0.95)]
            if verify_latencies else 0.0
        ),
    }


def decision_table(rows: list[dict]) -> dict:
    """Tally rule × verify × final decision pattern."""
    pat: dict[str, int] = {}
    for r in rows:
        rd = r.get("rule_decision") or "NA"
        vd = r.get("verify_decision") or "NA"
        pa = r.get("predicted_action") or "NA"
        gs = "SKIP" if r.get("gold_skip") else "CONTENT"
        key = f"rule={rd}|verify={vd}|gold={gs}|predicted={pa}"
        pat[key] = pat.get(key, 0) + 1
    return pat


# ── Main ────────────────────────────────────────────────────────────────────


async def main() -> None:
    parser = argparse.ArgumentParser(description="B3.H1 LLM-verify gate harness")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--budget-cap", type=float, default=0.80)
    args = parser.parse_args()

    if not ADVERSARIAL_DATASET.exists():
        print(f"!! Missing {ADVERSARIAL_DATASET}", file=sys.stderr)
        sys.exit(1)
    if not BORDERLINE_DATASET.exists():
        print(f"!! Missing {BORDERLINE_DATASET}\n"
              f"   Run: uv run python -m experiments.b2_consolidation.borderline_skip_generator",
              file=sys.stderr)
        sys.exit(1)

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("!! OPENROUTER_API_KEY missing in .env", file=sys.stderr)
        sys.exit(1)

    adversarial_cases = load_dataset(ADVERSARIAL_DATASET)
    borderline_cases = load_dataset(BORDERLINE_DATASET)
    combined = adversarial_cases + borderline_cases
    n_combined = len(combined)
    print(f"Combined dataset: {n_combined} cases "
          f"({len(adversarial_cases)} adversarial + {len(borderline_cases)} borderline)",
          file=sys.stderr)

    # Rule-only baseline (free, instant)
    print("\n[rule-only baseline]", file=sys.stderr)
    rule_rows = rule_only_baseline(combined)
    rule_stats = skip_metrics(rule_rows)
    print(f"  P={rule_stats['skip_precision']:.3f} R={rule_stats['skip_recall']:.3f} "
          f"F1={rule_stats['skip_f1']:.3f}  TP={rule_stats['tp']} FP={rule_stats['fp']} "
          f"FN={rule_stats['fn']} TN={rule_stats['tn']}", file=sys.stderr)

    # B3.H1 with verify gate
    openrouter = OpenRouterAdapter(api_key=api_key)
    started = time.time()
    try:
        print("\n[B3.H1 LLM-verify gate]", file=sys.stderr)
        b3_rows, total_cost = await run_b3_h1(
            combined, openrouter, args.concurrency, args.budget_cap,
        )
    finally:
        await openrouter.close()
    elapsed = time.time() - started

    b3_stats = skip_metrics(b3_rows)
    cost_stats = cost_overhead(b3_rows)
    pattern = decision_table(b3_rows)

    print(f"  P={b3_stats['skip_precision']:.3f} R={b3_stats['skip_recall']:.3f} "
          f"F1={b3_stats['skip_f1']:.3f}  TP={b3_stats['tp']} FP={b3_stats['fp']} "
          f"FN={b3_stats['fn']} TN={b3_stats['tn']}", file=sys.stderr)
    print(f"  verify_trigger_rate={cost_stats['verify_trigger_rate']:.2%}  "
          f"effective_overhead=${cost_stats['effective_verify_overhead_per_cluster']:.6f}/cluster  "
          f"total_cost=${cost_stats['total_cost_usd']:.4f}  "
          f"elapsed={elapsed:.1f}s",
          file=sys.stderr)

    # Decision criteria
    precision_ok = b3_stats["skip_precision"] >= 0.92
    recall_ok = b3_stats["skip_recall"] >= 0.90
    cost_ok = cost_stats["effective_verify_overhead_per_cluster"] <= 0.0005
    verdict = (
        "ADOPT" if (precision_ok and recall_ok and cost_ok) else "REJECT"
    )
    print(f"\n[decision] precision_ok={precision_ok}  recall_ok={recall_ok}  "
          f"cost_ok={cost_ok}  → {verdict}", file=sys.stderr)

    # Persist results
    RESULTS_DIR.mkdir(exist_ok=True)
    rule_path = RESULTS_DIR / "b3_rule_only_baseline.jsonl"
    b3_rows_path = RESULTS_DIR / "b3_h1_skip_verify.jsonl"
    summary_path = RESULTS_DIR / "b3_h1_skip_verify_summary.json"

    with rule_path.open("w") as f:
        for r in rule_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with b3_rows_path.open("w") as f:
        for r in b3_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "n_combined": n_combined,
        "n_adversarial": len(adversarial_cases),
        "n_borderline": len(borderline_cases),
        "rule_only_baseline": rule_stats,
        "b3_h1_verify_gate": b3_stats,
        "cost_overhead": cost_stats,
        "decision_pattern_counts": pattern,
        "decision": {
            "precision_ok": precision_ok,
            "recall_ok": recall_ok,
            "cost_ok": cost_ok,
            "verdict": verdict,
        },
        "elapsed_seconds": elapsed,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nResults written:\n  {rule_path}\n  {b3_rows_path}\n  {summary_path}",
          file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
