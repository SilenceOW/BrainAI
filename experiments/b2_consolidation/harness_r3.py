"""B2 Round 3 harness.

Runs the R3 hypotheses (r3_h1_haiku_retract, r3_h3_cascade_regex,
r3_h5_combined) on the original dataset.jsonl plus the held-out
dataset_holdout.jsonl. Includes the free R3.H2 (expanded SKIP rule)
evaluation.

Reuses harness.py utilities for LLM hypotheses; R3.H2 is a no-LLM step
called inline.

Usage:
    uv run python -m experiments.b2_consolidation.harness_r3 --hypothesis r3_h1
    uv run python -m experiments.b2_consolidation.harness_r3 --r3-h2-only
    uv run python -m experiments.b2_consolidation.harness_r3 --hypothesis r3_h1 --dataset holdout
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

DIR = Path(__file__).parent
HOLDOUT_DATASET = DIR / "dataset_holdout.jsonl"

R3_DEFAULTS = [
    "r3_h1_haiku_retract",
    "r3_h3_cascade_regex",
]


def expand_r3_ids(raw: str) -> list[str]:
    """Expand 'r3_h1' → 'r3_h1_haiku_retract', etc."""
    requested = [tok.strip() for tok in raw.split(",") if tok.strip()]
    available = list(HYPOTHESES.keys())
    out: list[str] = []
    for tok in requested:
        if tok in available:
            out.append(tok)
            continue
        candidates = [hid for hid in available if hid.startswith(tok)]
        if len(candidates) == 1:
            out.append(candidates[0])
        elif len(candidates) > 1:
            print(f"!! Ambiguous prefix '{tok}' → matches {candidates}.", file=sys.stderr)
            sys.exit(1)
        else:
            print(f"!! Unknown hypothesis id: {tok}.", file=sys.stderr)
            sys.exit(1)
    return out


def run_r3_h2() -> dict:
    """Run R3.H2 expanded-skip evaluation. No LLM, free."""
    from experiments.b2_consolidation.approaches.r3_h2_expanded_skip import (
        evaluate_adversarial,
        evaluate_main_skip_subset,
    )

    adv = evaluate_adversarial()
    if "error" in adv:
        print(f"!! {adv['error']}", file=sys.stderr)
        return {}
    main_eval = evaluate_main_skip_subset()

    out_path = RESULTS_DIR / "r3_h2_expanded_skip.jsonl"
    with out_path.open("w") as f:
        for r in adv["rows"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary_path = RESULTS_DIR / "r3_h2_expanded_skip_summary.json"
    summary_path.write_text(json.dumps({
        "adversarial": adv["summary"],
        "main_skip_subset": main_eval if "error" not in main_eval else {"error": main_eval["error"]},
    }, ensure_ascii=False, indent=2))

    s = adv["summary"]
    print(f"\n[r3_h2_expanded_skip] (no LLM, $0)", file=sys.stderr)
    print(f"  adversarial: P={s['skip_precision']:.3f} R={s['skip_recall']:.3f} "
          f"F1={s['skip_f1']:.3f} TP={s['tp']} FP={s['fp']} TN={s['tn']} FN={s['fn']}",
          file=sys.stderr)
    if "error" not in main_eval:
        m = main_eval
        print(f"  main SKIP subset: P={m['skip_precision']:.3f} R={m['skip_recall']:.3f} "
              f"F1={m['skip_f1']:.3f} TP={m['tp']} FP={m['fp']} TN={m['tn']} FN={m['fn']}",
              file=sys.stderr)
    return {"adversarial": adv["summary"],
            "main_skip_subset": main_eval if "error" not in main_eval else None}


async def main() -> None:
    parser = argparse.ArgumentParser(description="B2 Round 3 hypothesis runner")
    parser.add_argument("--hypothesis", help=("R3 hypothesis ids "
                                              f"(default: {','.join(R3_DEFAULTS)})"))
    parser.add_argument("--cases", type=int, default=None)
    parser.add_argument("--budget-cap", type=float, default=2.00)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--r3-h2-only", action="store_true",
                        help="Run only the free R3.H2 expanded-skip eval")
    parser.add_argument("--skip-h2", action="store_true",
                        help="Skip R3.H2 (e.g. when re-running LLM hypotheses)")
    parser.add_argument("--dataset", choices=["main", "holdout"], default="main",
                        help="Run against main dataset or held-out (R3.H4)")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    load_approaches()

    if args.list:
        print("Registered R3 hypotheses:")
        for hid, (desc, _) in sorted(HYPOTHESES.items()):
            if hid.startswith("r3_"):
                print(f"  {hid}: {desc}")
        return

    if args.r3_h2_only:
        run_r3_h2()
        return

    if args.hypothesis:
        ids = expand_r3_ids(args.hypothesis)
    else:
        ids = R3_DEFAULTS

    # Load dataset (main vs holdout)
    if args.dataset == "holdout":
        ds_path = HOLDOUT_DATASET
        suffix = "_holdout"
    else:
        ds_path = DATASET
        suffix = ""

    cases = load_dataset(ds_path)
    if not cases:
        print(f"!! Dataset missing at {ds_path}", file=sys.stderr)
        sys.exit(1)
    if args.cases:
        cases = cases[: args.cases]
    n_cases = len(cases)

    print(f"\n=== B2 Round 3 ({args.dataset}) ===", file=sys.stderr)
    print(f"Dataset: {ds_path.name} ({n_cases} cases)", file=sys.stderr)
    print(f"Hypotheses: {ids}", file=sys.stderr)
    print(f"Budget cap: ${args.budget_cap:.2f}", file=sys.stderr)

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("!! OPENROUTER_API_KEY missing in .env", file=sys.stderr)
        sys.exit(1)
    openrouter = OpenRouterAdapter(api_key=api_key)

    summary_rows: list[dict[str, str]] = []
    cumulative_total = 0.0
    started = time.time()

    try:
        # Always run R3.H2 first if main dataset and not skipped
        if not args.skip_h2 and args.dataset == "main":
            run_r3_h2()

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

            # Write to suffixed paths so holdout runs don't overwrite main
            output_id = hid + suffix
            jsonl_path = RESULTS_DIR / f"{output_id}.jsonl"
            case_by_id = {c["id"]: c for c in cases}
            with jsonl_path.open("w") as f:
                from dataclasses import asdict
                for pred in predictions:
                    case = case_by_id.get(pred.case_id, {})
                    row = {
                        "case_id": pred.case_id,
                        "gold_action": case.get("gold_action"),
                        "gold_target_index": case.get("gold_target_index"),
                        "gold_memory_type": case.get("gold_memory_type"),
                        "topic": case.get("topic"),
                        "difficulty": case.get("difficulty"),
                        "language": case.get("language"),
                        **asdict(pred),
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            metric_path = RESULTS_DIR / f"{output_id}_metrics.json"
            metric_path.write_text(json.dumps({
                "hypothesis_id": output_id,
                "description": description,
                "dataset": args.dataset,
                "metrics": {k: v for k, v in metrics.items() if k != "per_class"},
                "per_class": metrics["per_class"],
                "confusion": metrics["confusion"],
                "verdict": verdict,
                "good_count": good_count,
                "statuses": statuses,
            }, ensure_ascii=False, indent=2))

            row = metrics_to_row(output_id, description + (f" [{args.dataset}]" if suffix else ""),
                                metrics, verdict, good_count)
            summary_rows.append(row)
            print(
                f"  [{output_id}] macroF1={metrics['macro_f1']:.3f} "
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
    print(f"R3 cumulative spend: ${cumulative_total:.4f} (cap ${args.budget_cap:.2f}) "
          f"in {elapsed:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
