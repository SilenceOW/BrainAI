"""B2 Round 2 harness.

Runs the R2 hypotheses (r2_h1_sonnet_retract, r2_h3_escalation_05/07) on the
same dataset.jsonl as R1 plus the dedicated adversarial-skip rule check (no
LLM, runs as a separate sub-step).

R1 is left untouched — this script does NOT re-run R1 hypotheses.

Reuses harness.py utilities (load_dataset, run_hypothesis, compute_metrics,
metrics_to_verdict, write_predictions_jsonl, update_summary). Only the CLI
and the budget split are R2-specific.

Usage:
    uv run python -m experiments.b2_consolidation.harness_r2 --budget-cap 1.50
    uv run python -m experiments.b2_consolidation.harness_r2 --hypothesis r2_h1
    uv run python -m experiments.b2_consolidation.harness_r2 --skip-adversarial
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from brainai_core.adapters.openrouter import OpenRouterAdapter

# Load .env early — same pattern as harness.py
load_dotenv(Path(__file__).parents[2] / ".env")

from experiments.b2_consolidation.harness import (
    DATASET,
    RESULTS_DIR,
    load_approaches,
    load_dataset,
    run_hypothesis,
    compute_metrics,
    metrics_to_verdict,
    write_predictions_jsonl,
    metrics_to_row,
    update_summary,
    SUMMARY_CSV,
)
from experiments.b2_consolidation.registry import HYPOTHESES


# R2 hypothesis IDs (those starting with r2_)
R2_DEFAULTS = [
    "r2_h1_sonnet_retract",
    "r2_h3_escalation_05",
    "r2_h3_escalation_07",
]


def expand_r2_ids(raw: str) -> list[str]:
    """Expand 'r2_h1' → 'r2_h1_sonnet_retract', etc.

    Aliases:
      r2_h1            -> r2_h1_sonnet_retract
      r2_h3            -> r2_h3_escalation_07 (default to 0.7 threshold)
      r2_h3_05/r2_h3_07 -> r2_h3_escalation_05 / r2_h3_escalation_07
    """
    requested = [tok.strip() for tok in raw.split(",") if tok.strip()]
    available = list(HYPOTHESES.keys())
    out: list[str] = []
    for tok in requested:
        if tok in available:
            out.append(tok)
            continue
        # Aliases for short forms
        candidates = [hid for hid in available if hid.startswith(tok)]
        if len(candidates) == 1:
            out.append(candidates[0])
        elif len(candidates) > 1 and tok == "r2_h3":
            out.extend(candidates)  # both threshold variants
        elif len(candidates) > 1:
            print(f"!! Ambiguous prefix '{tok}' → matches {candidates}.", file=sys.stderr)
            sys.exit(1)
        else:
            print(f"!! Unknown hypothesis id: {tok}.", file=sys.stderr)
            sys.exit(1)
    return out


def run_adversarial_skip() -> dict:
    """Run the R2.H2 adversarial SKIP rule evaluation (no LLM)."""
    from experiments.b2_consolidation.approaches.r2_h2_adversarial_skip import evaluate

    out = evaluate()
    if "error" in out:
        print(f"!! {out['error']}", file=sys.stderr)
        return {}
    summary = out["summary"]
    rows = out["rows"]

    # Persist same way harness writes things
    out_path = RESULTS_DIR / "r2_h2_adversarial_skip.jsonl"
    with out_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary_path = RESULTS_DIR / "r2_h2_adversarial_skip_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    print(f"\n[r2_h2_adversarial_skip] (no LLM, $0)", file=sys.stderr)
    print(f"  P={summary['skip_precision']:.3f} R={summary['skip_recall']:.3f} "
          f"F1={summary['skip_f1']:.3f} | "
          f"TP={summary['tp']} FP={summary['fp']} TN={summary['tn']} FN={summary['fn']}",
          file=sys.stderr)
    if summary["false_positives"]:
        print(f"  ↑ {len(summary['false_positives'])} false positives "
              f"(rule fired on factual content):", file=sys.stderr)
        for r in summary["false_positives"]:
            print(f"      {r['case_id']} ({r['language']}, {r['topic']}): "
                  f"{r['rule_reason']}", file=sys.stderr)
    if summary["false_negatives"]:
        print(f"  ↓ {len(summary['false_negatives'])} false negatives "
              f"(rule missed adversarial SKIP):", file=sys.stderr)
        for r in summary["false_negatives"]:
            print(f"      {r['case_id']} ({r['language']}, {r['topic']}): "
                  f"{r['rationale'][:80]}", file=sys.stderr)
    return summary


async def main() -> None:
    parser = argparse.ArgumentParser(description="B2 Round 2 hypothesis runner")
    parser.add_argument("--hypothesis", help=("Comma-separated R2 hypothesis ids "
                                              f"(default: {','.join(R2_DEFAULTS)})"))
    parser.add_argument("--cases", type=int, default=None,
                        help="Limit number of cases (default: all)")
    parser.add_argument("--budget-cap", type=float, default=1.50,
                        help="Abort each hypothesis if cost exceeds this (default $1.50)")
    parser.add_argument("--concurrency", type=int, default=5,
                        help="Parallel API calls (default 5)")
    parser.add_argument("--skip-adversarial", action="store_true",
                        help="Skip R2.H2 adversarial SKIP eval")
    parser.add_argument("--list", action="store_true",
                        help="List registered R2 hypotheses")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    load_approaches()

    if args.list:
        print("Registered R2 hypotheses:")
        for hid, (desc, _) in sorted(HYPOTHESES.items()):
            if hid.startswith("r2_"):
                print(f"  {hid}: {desc}")
        return

    if args.hypothesis:
        ids = expand_r2_ids(args.hypothesis)
    else:
        ids = R2_DEFAULTS

    cases = load_dataset(DATASET)
    if not cases:
        print(f"!! Dataset missing at {DATASET}", file=sys.stderr)
        sys.exit(1)
    if args.cases:
        cases = cases[: args.cases]
    n_cases = len(cases)
    print(f"\n=== B2 Round 2 ===", file=sys.stderr)
    print(f"Dataset: {n_cases} cases", file=sys.stderr)
    print(f"Hypotheses: {ids}", file=sys.stderr)
    print(f"Budget cap (per hypothesis run, will share total): ${args.budget_cap:.2f}",
          file=sys.stderr)

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("!! OPENROUTER_API_KEY missing in .env", file=sys.stderr)
        sys.exit(1)
    openrouter = OpenRouterAdapter(api_key=api_key)

    summary_rows: list[dict[str, str]] = []
    cumulative_total = 0.0
    started = time.time()

    try:
        # 1) Run adversarial SKIP rule first — free, fast, informative
        if not args.skip_adversarial:
            run_adversarial_skip()

        # 2) Run each R2 hypothesis with shared budget
        for hid in ids:
            if hid not in HYPOTHESES:
                print(f"!! '{hid}' not registered. Skip.", file=sys.stderr)
                continue
            description, classify_func = HYPOTHESES[hid]

            remaining = max(0.0, args.budget_cap - cumulative_total)
            if remaining <= 0:
                print(f"!! Budget exhausted before {hid}. Skipping.", file=sys.stderr)
                continue

            predictions, run_cost = await run_hypothesis(
                hid, description, classify_func, cases, openrouter,
                concurrency=args.concurrency,
                budget_cap=remaining,
            )
            cumulative_total += run_cost
            metrics = compute_metrics(cases, predictions)
            verdict, good_count, statuses = metrics_to_verdict(metrics)

            jsonl_path = write_predictions_jsonl(hid, cases, predictions)
            metric_path = RESULTS_DIR / f"{hid}_metrics.json"
            metric_path.write_text(json.dumps({
                "hypothesis_id": hid,
                "description": description,
                "metrics": {k: v for k, v in metrics.items() if k != "per_class"},
                "per_class": metrics["per_class"],
                "confusion": metrics["confusion"],
                "verdict": verdict,
                "good_count": good_count,
                "statuses": statuses,
            }, ensure_ascii=False, indent=2))

            row = metrics_to_row(hid, description, metrics, verdict, good_count)
            summary_rows.append(row)
            print(
                f"  [{hid}] macroF1={metrics['macro_f1']:.3f} "
                f"upd_rec={metrics['update_recall']:.3f} "
                f"del_rec={metrics['delete_recall']:.3f} "
                f"reinf_p={metrics['reinforce_precision']:.3f} "
                f"$/cluster={metrics['mean_cost_per_cluster']:.5f} "
                f"p95={metrics['p95_latency_ms']:.0f}ms "
                f"GOOD={good_count}/6 → {verdict}",
                file=sys.stderr,
            )
    finally:
        await openrouter.close()

    if summary_rows:
        update_summary(summary_rows)
        print(f"\nSummary updated: {SUMMARY_CSV}", file=sys.stderr)
    elapsed = time.time() - started
    print(f"R2 cumulative spend: ${cumulative_total:.4f} (cap ${args.budget_cap:.2f}) "
          f"in {elapsed:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
