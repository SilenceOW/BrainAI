"""B2 consolidation experiment harness.

Loads dataset.jsonl, dispatches each case through one or more registered
approach functions, and writes per-hypothesis JSONL + summary CSV under
`results/`.

Per-case output (one line per case in `results/h{N}.jsonl`):
    {
      "case_id": ..., "gold_action": ..., "predicted_action": ...,
      "predicted_target_index": ..., "predicted_new_content": ...,
      "predicted_memory_type": ..., "raw_response": ...,
      "parse_failed": bool, "cost_usd": float, "latency_ms": float,
      "topic": ..., "difficulty": ..., "language": ...,
      "error": null or str
    }

Per-hypothesis aggregate (one row per hypothesis in `results/summary.csv`):
    hypothesis_id, description,
    macro_f1, accuracy,
    add_p / add_r / add_f1 ... skip_p / skip_r / skip_f1,
    update_recall, delete_recall, reinforce_precision,
    parse_failure_rate,
    total_cost_usd, mean_cost_per_cluster,
    avg_latency_ms, p50_latency_ms, p95_latency_ms,
    good_count, verdict

Verdict (HYPOTHESES.md §"Decision rule"):
    GOLD          = 6/6 GOOD
    PRODUCTION_OK = OK везде, GOOD ≥ 3/6
    NEEDS_WORK    = OK везде, GOOD < 3/6
    REJECTED      = at least one POOR

Usage:
    uv run python -m experiments.b2_consolidation.harness --dry-run
    uv run python -m experiments.b2_consolidation.harness --hypothesis h0_sonnet,h1_haiku
    uv run python -m experiments.b2_consolidation.harness --hypothesis h0,h1,h2,h3,h7,h8 --budget-cap 5.00
    uv run python -m experiments.b2_consolidation.harness --all
    uv run python -m experiments.b2_consolidation.harness --list

Module-mode (`python -m`) is mandatory because approach modules import each
other through the `experiments.b2_consolidation.*` package path.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import importlib
import json
import os
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from brainai_core.adapters.openrouter import OpenRouterAdapter

# Load .env early so OPENROUTER_API_KEY is available for the adapter.
load_dotenv(Path(__file__).parents[2] / ".env")

from experiments.b2_consolidation.approaches import h7_entity_deepseek, h8_distribution
from experiments.b2_consolidation.registry import (
    HYPOTHESES,
    LABELS,
    Prediction,
    THRESHOLDS,
    metric_status,
)

DIR = Path(__file__).parent
DATASET = DIR / "dataset.jsonl"
ENTITY_DATASET = DIR / "entity_dataset.jsonl"
RESULTS_DIR = DIR / "results"
SUMMARY_CSV = RESULTS_DIR / "summary.csv"


# ── Dataset loading ──────────────────────────────────────────────────────────


def load_dataset(path: Path = DATASET) -> list[dict]:
    """Load cluster cases from a JSONL file. Skips empty lines."""
    if not path.exists():
        return []
    cases: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                cases.append(json.loads(line))
            except Exception as e:
                print(f"!! malformed line in {path.name}: {e}", file=sys.stderr)
    return cases


# ── Cost estimation for --dry-run ────────────────────────────────────────────


# Average tokens per cluster case for a 5-action prompt (HYPOTHESES.md §1.2).
# Calibrated from Phase-3 §12: ~1500 in / 200 out per Sonnet call.
EST_INPUT_TOKENS = 1500
EST_OUTPUT_TOKENS = 200

# Per-1M token rates (USD) — kept in lockstep with approaches/_common.py PRICING
EST_PRICING = {
    "h0_sonnet":            (3.00, 15.00),
    "h1_haiku":             (0.80,  4.00),
    "h2_deepseek":          (0.27,  1.10),
    # H3 calls Haiku on ~70-80% of cases (rest are rule-skipped).
    "h3_rule_skip_4action": (0.80,  4.00),
}

# H7 entity normalizer estimate uses smaller token counts (~150 in / 30 out)
# and runs Haiku + DeepSeek side-by-side on the entity_dataset (default 50).
EST_H7_INPUT_TOKENS = 150
EST_H7_OUTPUT_TOKENS = 30


def estimate_cost(hypothesis_ids: list[str], n_cases: int,
                  n_entity_cases: int = 50) -> dict[str, float]:
    """Return per-hypothesis estimated cost in USD."""
    out: dict[str, float] = {}
    for hid in hypothesis_ids:
        if hid == "h8_distribution":
            out[hid] = 0.0
            continue
        if hid == "h7_entity_deepseek":
            # 2 models × n_entity_cases × small token cost
            haiku_cost = (
                EST_H7_INPUT_TOKENS * 0.80 + EST_H7_OUTPUT_TOKENS * 4.00
            ) / 1_000_000 * n_entity_cases
            deepseek_cost = (
                EST_H7_INPUT_TOKENS * 0.27 + EST_H7_OUTPUT_TOKENS * 1.10
            ) / 1_000_000 * n_entity_cases
            out[hid] = haiku_cost + deepseek_cost
            continue
        if hid not in EST_PRICING:
            out[hid] = 0.0
            continue
        in_rate, out_rate = EST_PRICING[hid]
        per_call = (
            EST_INPUT_TOKENS * in_rate + EST_OUTPUT_TOKENS * out_rate
        ) / 1_000_000
        # H3 only calls LLM on ~75% of cases (rule covers ~25%)
        coverage = 0.75 if hid == "h3_rule_skip_4action" else 1.0
        out[hid] = per_call * n_cases * coverage
    return out


# ── Per-hypothesis runner ────────────────────────────────────────────────────


async def run_hypothesis(
    hypothesis_id: str,
    description: str,
    classify_func,
    cases: list[dict],
    openrouter: OpenRouterAdapter,
    concurrency: int = 5,
    budget_cap: float | None = None,
    progress_every: int = 10,
) -> tuple[list[Prediction], float]:
    """Run one hypothesis over `cases`. Aborts if cumulative cost crosses
    `budget_cap`. Returns (predictions, total_cost)."""
    sem = asyncio.Semaphore(concurrency)
    cumulative_cost = 0.0
    cost_lock = asyncio.Lock()
    aborted = False
    completed = 0

    predictions: list[Prediction | None] = [None] * len(cases)

    async def one(idx: int, case: dict) -> None:
        nonlocal cumulative_cost, aborted, completed
        if aborted:
            return
        async with sem:
            t0 = time.perf_counter()
            try:
                pred = await classify_func(case, openrouter)
            except Exception as e:
                pred = Prediction(
                    case_id=case["id"],
                    predicted_action="SKIP",
                    predicted_target_index=None,
                    predicted_new_content=None,
                    predicted_memory_type=None,
                    raw_response="",
                    parse_failed=True,
                    cost_usd=0.0,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    error=f"classify_raised: {e}",
                )
            if pred.latency_ms == 0.0:
                pred.latency_ms = (time.perf_counter() - t0) * 1000
            predictions[idx] = pred

            async with cost_lock:
                cumulative_cost += pred.cost_usd
                completed += 1
                if budget_cap is not None and cumulative_cost > budget_cap and not aborted:
                    print(
                        f"!! [{hypothesis_id}] budget cap ${budget_cap:.2f} exceeded "
                        f"at case {completed}/{len(cases)} (cost ${cumulative_cost:.4f}). Aborting.",
                        file=sys.stderr,
                    )
                    aborted = True
                if completed % progress_every == 0:
                    print(
                        f"  [{hypothesis_id}] {completed}/{len(cases)} | "
                        f"cost ${cumulative_cost:.4f}",
                        file=sys.stderr,
                    )

    print(f"\n[{hypothesis_id}] {description}", file=sys.stderr)
    print(f"  running on {len(cases)} cases (concurrency={concurrency})...", file=sys.stderr)
    await asyncio.gather(*(one(i, c) for i, c in enumerate(cases)))

    # Filter Nones (skipped after abort) — replace with marker SKIPs.
    final: list[Prediction] = []
    for i, p in enumerate(predictions):
        if p is None:
            final.append(Prediction(
                case_id=cases[i]["id"],
                predicted_action="SKIP",
                predicted_target_index=None,
                predicted_new_content=None,
                predicted_memory_type=None,
                raw_response="",
                parse_failed=True,
                cost_usd=0.0,
                latency_ms=0.0,
                error="aborted_due_to_budget_cap",
            ))
        else:
            final.append(p)

    return final, cumulative_cost


# ── Per-hypothesis JSONL writer ──────────────────────────────────────────────


def write_predictions_jsonl(hypothesis_id: str, cases: list[dict],
                            predictions: list[Prediction]) -> Path:
    """Persist one row per case to results/{hypothesis_id}.jsonl."""
    out = RESULTS_DIR / f"{hypothesis_id}.jsonl"
    case_by_id = {c["id"]: c for c in cases}
    with out.open("w") as f:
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
    return out


# ── Metrics ───────────────────────────────────────────────────────────────────


def compute_metrics(cases: list[dict],
                    predictions: list[Prediction]) -> dict:
    """Compute per-class precision/recall/F1, macro-F1, parse_failure_rate,
    cost stats, and latency percentiles.

    Returns a flat dict suitable for the summary CSV.
    """
    # Build confusion matrix on the gold/predicted action labels.
    confusion = {l: {l2: 0 for l2 in LABELS} for l in LABELS}
    by_id = {c["id"]: c for c in cases}
    n = len(predictions)

    for p in predictions:
        case = by_id.get(p.case_id, {})
        gold = case.get("gold_action", "SKIP")
        pred = p.predicted_action if p.predicted_action in LABELS else "SKIP"
        if gold not in LABELS:
            gold = "SKIP"
        confusion[gold][pred] += 1

    per_class: dict[str, dict[str, float]] = {}
    for c in LABELS:
        tp = confusion[c][c]
        fp = sum(confusion[other][c] for other in LABELS if other != c)
        fn = sum(confusion[c][other] for other in LABELS if other != c)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[c] = {
            "precision": precision, "recall": recall, "f1": f1,
            "support": tp + fn, "tp": tp, "fp": fp, "fn": fn,
        }

    accuracy = sum(confusion[c][c] for c in LABELS) / n if n else 0.0
    macro_f1 = sum(per_class[c]["f1"] for c in LABELS) / len(LABELS)

    parse_fails = sum(1 for p in predictions if p.parse_failed)
    parse_failure_rate = parse_fails / n if n else 0.0

    total_cost = sum(p.cost_usd for p in predictions)
    mean_cost = total_cost / n if n else 0.0

    latencies = sorted(p.latency_ms for p in predictions if p.error is None)
    if latencies:
        p50 = latencies[len(latencies) // 2]
        p95_idx = max(0, min(len(latencies) - 1, int(len(latencies) * 0.95)))
        p95 = latencies[p95_idx]
        avg_lat = statistics.mean(latencies)
    else:
        p50 = p95 = avg_lat = 0.0

    # Confusion in CSV-friendly form
    confusion_flat = {f"cm_{a}_{b}": confusion[a][b] for a in LABELS for b in LABELS}

    return {
        "n": n,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion": confusion,
        "confusion_flat": confusion_flat,
        "update_recall": per_class["UPDATE"]["recall"],
        "delete_recall": per_class["DELETE"]["recall"],
        "reinforce_precision": per_class["REINFORCE"]["precision"],
        "parse_failure_rate": parse_failure_rate,
        "parse_fails": parse_fails,
        "total_cost_usd": total_cost,
        "mean_cost_per_cluster": mean_cost,
        "avg_latency_ms": avg_lat,
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
    }


def metrics_to_verdict(metrics: dict) -> tuple[str, int, dict[str, str]]:
    """Apply the four-status decision rule from HYPOTHESES.md.

    Six metrics are scored:
        macro_f1, update_recall, delete_recall, reinforce_precision,
        cost_per_cluster, latency_p95_ms
    """
    metric_values = {
        "macro_f1":            metrics["macro_f1"],
        "update_recall":       metrics["update_recall"],
        "delete_recall":       metrics["delete_recall"],
        "reinforce_precision": metrics["reinforce_precision"],
        "cost_per_cluster":    metrics["mean_cost_per_cluster"],
        "latency_p95_ms":      metrics["p95_latency_ms"],
    }
    statuses = {k: metric_status(k, v) for k, v in metric_values.items()}
    good = sum(1 for s in statuses.values() if s == "GOOD")
    ok = sum(1 for s in statuses.values() if s == "OK")
    poor = any(s == "POOR" for s in statuses.values())

    if poor:
        verdict = "REJECTED"
    elif good == 6:
        verdict = "GOLD"
    elif good + ok == 6 and good >= 3:
        verdict = "PRODUCTION_OK"
    else:
        verdict = "NEEDS_WORK"
    return verdict, good, statuses


# ── CSV summary ──────────────────────────────────────────────────────────────

SUMMARY_FIELDS = [
    "hypothesis_id", "description",
    "n_cases", "accuracy", "macro_f1",
    "add_p", "add_r", "add_f1",
    "reinforce_p", "reinforce_r", "reinforce_f1",
    "update_p", "update_r", "update_f1",
    "delete_p", "delete_r", "delete_f1",
    "skip_p", "skip_r", "skip_f1",
    "update_recall", "delete_recall", "reinforce_precision",
    "parse_failure_rate", "parse_fails",
    "total_cost_usd", "mean_cost_per_cluster",
    "avg_latency_ms", "p50_latency_ms", "p95_latency_ms",
    "good_count", "verdict",
]


def metrics_to_row(hypothesis_id: str, description: str, metrics: dict,
                    verdict: str, good_count: int) -> dict[str, str]:
    pc = metrics["per_class"]
    row = {
        "hypothesis_id": hypothesis_id,
        "description": description,
        "n_cases": metrics["n"],
        "accuracy": f"{metrics['accuracy']:.4f}",
        "macro_f1": f"{metrics['macro_f1']:.4f}",
        "update_recall": f"{metrics['update_recall']:.4f}",
        "delete_recall": f"{metrics['delete_recall']:.4f}",
        "reinforce_precision": f"{metrics['reinforce_precision']:.4f}",
        "parse_failure_rate": f"{metrics['parse_failure_rate']:.4f}",
        "parse_fails": metrics["parse_fails"],
        "total_cost_usd": f"{metrics['total_cost_usd']:.4f}",
        "mean_cost_per_cluster": f"{metrics['mean_cost_per_cluster']:.6f}",
        "avg_latency_ms": f"{metrics['avg_latency_ms']:.0f}",
        "p50_latency_ms": f"{metrics['p50_latency_ms']:.0f}",
        "p95_latency_ms": f"{metrics['p95_latency_ms']:.0f}",
        "good_count": f"{good_count}/6",
        "verdict": verdict,
    }
    for cls in LABELS:
        prefix = cls.lower()
        row[f"{prefix}_p"] = f"{pc[cls]['precision']:.4f}"
        row[f"{prefix}_r"] = f"{pc[cls]['recall']:.4f}"
        row[f"{prefix}_f1"] = f"{pc[cls]['f1']:.4f}"
    return row


def update_summary(rows: list[dict[str, str]]) -> Path:
    """Append/update the summary CSV. Existing hypothesis rows are overwritten."""
    existing: list[dict[str, str]] = []
    if SUMMARY_CSV.exists():
        with SUMMARY_CSV.open() as f:
            existing = list(csv.DictReader(f))
    by_id = {r["hypothesis_id"]: r for r in existing}
    for r in rows:
        by_id[r["hypothesis_id"]] = r
    with SUMMARY_CSV.open("w") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        for r in by_id.values():
            # Ensure all fields present (older rows might lack new columns).
            for k in SUMMARY_FIELDS:
                r.setdefault(k, "")
            w.writerow(r)
    return SUMMARY_CSV


# ── Approach loader ──────────────────────────────────────────────────────────


def load_approaches() -> None:
    """Import every approaches/h*.py so they self-register via @register."""
    pkg = "experiments.b2_consolidation.approaches"
    approaches_dir = DIR / "approaches"
    for f in sorted(approaches_dir.glob("*.py")):
        if f.name.startswith("_"):
            continue
        # h7 (entity) and h8 (distribution) don't register classify functions
        # in HYPOTHESES — they're handled separately. We still import them so
        # any side-effects (none currently) run.
        try:
            importlib.import_module(f"{pkg}.{f.stem}")
        except Exception as e:
            print(f"!! Failed to import {pkg}.{f.stem}: {e}", file=sys.stderr)


# ── Hypothesis ID expansion ──────────────────────────────────────────────────


def expand_ids(raw: str) -> list[str]:
    """Turn '--hypothesis h0,h1,h7' into matching registered IDs.

    Accepts both short prefix ('h0') and full id ('h0_sonnet'). Resolves
    short prefixes against HYPOTHESES + the special h7/h8 sentinels.
    """
    requested = [tok.strip() for tok in raw.split(",") if tok.strip()]
    available = list(HYPOTHESES.keys()) + ["h7_entity_deepseek", "h8_distribution"]
    out: list[str] = []
    for tok in requested:
        # Exact match first.
        if tok in available:
            out.append(tok)
            continue
        # Short prefix match (e.g. 'h0' → 'h0_sonnet').
        match = [hid for hid in available if hid.split("_")[0] == tok]
        if len(match) == 1:
            out.append(match[0])
        elif len(match) > 1:
            print(f"!! Ambiguous prefix '{tok}' → matches {match}. Use full id.",
                  file=sys.stderr)
            sys.exit(1)
        else:
            print(f"!! Unknown hypothesis id: {tok}. Use --list.", file=sys.stderr)
            sys.exit(1)
    return out


# ── Special handlers: H7 entity + H8 distribution ────────────────────────────


async def run_h7_entity(openrouter: OpenRouterAdapter, max_cases: int | None,
                         concurrency: int, budget_cap: float | None) -> dict:
    """Run the entity normalizer experiment on entity_dataset.jsonl.

    Two side-by-side runs (Haiku baseline + DeepSeek challenger). Writes
    results/h7_entity_deepseek.jsonl with one row per case for BOTH models.
    Returns a summary dict with entity_f1, canonical accuracy, variants F1,
    cost & latency for each model.
    """
    cases = load_dataset(ENTITY_DATASET)
    if not cases:
        print(f"!! Entity dataset missing or empty at {ENTITY_DATASET}.\n"
              f"   Run: uv run python -m experiments.b2_consolidation.entity_dataset_generator",
              file=sys.stderr)
        return {}
    if max_cases:
        cases = cases[:max_cases]

    print(f"\n[h7_entity_deepseek] entity normalization: Haiku vs DeepSeek "
          f"on {len(cases)} cases", file=sys.stderr)

    out_path = RESULTS_DIR / "h7_entity_deepseek.jsonl"
    summary: dict[str, dict] = {"haiku": {}, "deepseek": {}}

    for runner_name, runner in (
        ("haiku", h7_entity_deepseek.normalize_with_haiku),
        ("deepseek", h7_entity_deepseek.normalize_with_deepseek),
    ):
        sem = asyncio.Semaphore(concurrency)
        cumulative_cost = 0.0
        cost_lock = asyncio.Lock()
        aborted = False
        results: list[h7_entity_deepseek.EntityPrediction | None] = [None] * len(cases)

        async def one(idx: int, case: dict, _runner=runner) -> None:
            nonlocal cumulative_cost, aborted
            if aborted:
                return
            async with sem:
                pred = await _runner(case, openrouter)
                results[idx] = pred
                async with cost_lock:
                    cumulative_cost += pred.cost_usd
                    if budget_cap is not None and cumulative_cost > budget_cap and not aborted:
                        print(f"!! [h7_{runner_name}] budget cap ${budget_cap:.2f} hit, aborting",
                              file=sys.stderr)
                        aborted = True

        await asyncio.gather(*(one(i, c) for i, c in enumerate(cases)))

        # Score
        canonical_correct = 0
        variant_f1s: list[float] = []
        parse_fails = 0
        latencies: list[float] = []
        total_cost = 0.0
        rows: list[dict] = []
        for case, pred in zip(cases, results):
            if pred is None:
                continue
            ok = h7_entity_deepseek.score_canonical(pred.predicted_canonical,
                                                    case.get("gold_canonical"))
            v_p, v_r, v_f1 = h7_entity_deepseek.score_variants(
                pred.predicted_variants, case.get("gold_variants") or [])
            canonical_correct += int(ok)
            variant_f1s.append(v_f1)
            if pred.parse_failed:
                parse_fails += 1
            latencies.append(pred.latency_ms)
            total_cost += pred.cost_usd
            rows.append({
                "case_id": pred.case_id,
                "model": pred.model,
                "category": case.get("category"),
                "language": case.get("language"),
                "gold_canonical": case.get("gold_canonical"),
                "gold_variants": case.get("gold_variants"),
                "predicted_canonical": pred.predicted_canonical,
                "predicted_variants": pred.predicted_variants,
                "canonical_correct": ok,
                "variants_precision": v_p,
                "variants_recall": v_r,
                "variants_f1": v_f1,
                "parse_failed": pred.parse_failed,
                "cost_usd": pred.cost_usd,
                "latency_ms": pred.latency_ms,
                "raw_response": pred.raw_response,
                "error": pred.error,
            })

        # Append to same file (one combined JSONL with both models)
        mode = "a" if out_path.exists() and runner_name == "deepseek" else "w"
        with out_path.open(mode) as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        n = len(rows) or 1
        summary[runner_name] = {
            "n_cases": n,
            "canonical_accuracy": canonical_correct / n,
            "variants_f1_mean": statistics.mean(variant_f1s) if variant_f1s else 0.0,
            "entity_f1": (
                2 * (canonical_correct / n) * (statistics.mean(variant_f1s) if variant_f1s else 0.0) /
                ((canonical_correct / n) + (statistics.mean(variant_f1s) if variant_f1s else 0.0))
                if ((canonical_correct / n) + (statistics.mean(variant_f1s) if variant_f1s else 0.0)) > 0
                else 0.0
            ),
            "parse_failure_rate": parse_fails / n,
            "total_cost_usd": total_cost,
            "mean_cost_per_call": total_cost / n,
            "avg_latency_ms": statistics.mean(latencies) if latencies else 0.0,
        }
        print(
            f"  [h7/{runner_name}] canonical_acc={summary[runner_name]['canonical_accuracy']:.3f} "
            f"variants_f1={summary[runner_name]['variants_f1_mean']:.3f} "
            f"entity_f1={summary[runner_name]['entity_f1']:.3f} "
            f"$/call={summary[runner_name]['mean_cost_per_call']:.6f} "
            f"parse_fail={summary[runner_name]['parse_failure_rate']:.3f}",
            file=sys.stderr,
        )

    (RESULTS_DIR / "h7_entity_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    return summary


def run_h8_distribution(cases: list[dict]) -> dict:
    """Run H8: pure analysis, no LLM. Writes results/h8_action_distribution.json."""
    report = h8_distribution.analyze(cases)
    out = RESULTS_DIR / "h8_action_distribution.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(h8_distribution.one_line_summary(report), file=sys.stderr)
    print(f"  → {out}", file=sys.stderr)
    return report


# ── CLI ──────────────────────────────────────────────────────────────────────


async def main() -> None:
    parser = argparse.ArgumentParser(description="B2 consolidation experiment runner")
    parser.add_argument("--hypothesis", help="Comma-separated hypothesis ids "
                        "(e.g. 'h0,h1,h2,h3,h7,h8' or 'h0_sonnet,h1_haiku')")
    parser.add_argument("--all", action="store_true", help="Run all registered hypotheses + h7 + h8")
    parser.add_argument("--list", action="store_true", help="List registered hypotheses")
    parser.add_argument("--summary", action="store_true",
                        help="Print existing summary CSV without running anything")
    parser.add_argument("--cases", type=int, default=None,
                        help="Limit number of cases (default: all)")
    parser.add_argument("--budget-cap", type=float, default=None,
                        help="Abort if cumulative cost exceeds this many USD")
    parser.add_argument("--concurrency", type=int, default=5,
                        help="Parallel API calls per hypothesis (default 5)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate setup, estimate cost, no API calls")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    load_approaches()

    if args.list:
        print("Registered hypotheses (HYPOTHESES dict):")
        for hid, (desc, _) in sorted(HYPOTHESES.items()):
            print(f"  {hid}: {desc}")
        print("\nSpecial runners:")
        print("  h7_entity_deepseek: entity normalizer comparison (Haiku vs DeepSeek)")
        print("  h8_distribution: action distribution analysis (no LLM)")
        return

    if args.summary:
        if SUMMARY_CSV.exists():
            with SUMMARY_CSV.open() as f:
                print(f.read())
        else:
            print("No summary yet. Run hypotheses first.")
        return

    # Determine which hypotheses to run.
    if args.all:
        ids = list(HYPOTHESES.keys()) + ["h7_entity_deepseek", "h8_distribution"]
    elif args.hypothesis:
        ids = expand_ids(args.hypothesis)
    else:
        parser.print_help()
        return

    # Load dataset.
    cases = load_dataset(DATASET)
    if not cases and not args.dry_run:
        print(f"!! Dataset missing or empty at {DATASET}.\n"
              f"   Run: uv run python -m experiments.b2_consolidation.dataset_generator --target 100",
              file=sys.stderr)
        sys.exit(1)
    if args.cases:
        cases = cases[: args.cases]
    n_cases = len(cases)

    # Dry-run: print plan and exit.
    if args.dry_run:
        n_entity_cases = (
            sum(1 for line in ENTITY_DATASET.open() if line.strip())
            if ENTITY_DATASET.exists() else 0
        )
        print(f"=== B2 dry-run plan ===")
        print(f"Dataset: {DATASET}  ({n_cases} cases)")
        print(f"Entity dataset: {ENTITY_DATASET}  ({n_entity_cases} cases)")
        print(f"Hypotheses to run: {ids}")
        ests = estimate_cost(ids, n_cases or 100, n_entity_cases or 50)
        total_est = sum(ests.values())
        for hid in ids:
            est = ests.get(hid, 0.0)
            print(f"  {hid:30s} estimated cost ${est:.4f}")
        print(f"  {'TOTAL':30s} estimated cost ${total_est:.4f}")
        if args.budget_cap is not None:
            print(f"Budget cap: ${args.budget_cap:.2f}")
            if total_est > args.budget_cap:
                print("  (exceeds cap — actual run would abort early)")
        return

    # Real run.
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("!! OPENROUTER_API_KEY missing in .env", file=sys.stderr)
        sys.exit(1)
    openrouter = OpenRouterAdapter(api_key=api_key)

    summary_rows: list[dict[str, str]] = []
    cumulative_total = 0.0

    try:
        for hid in ids:
            # Special: H8 — no API calls.
            if hid == "h8_distribution":
                run_h8_distribution(cases)
                continue
            # Special: H7 — runs on entity_dataset, not main dataset.
            if hid == "h7_entity_deepseek":
                remaining_budget = (
                    None if args.budget_cap is None
                    else max(0.0, args.budget_cap - cumulative_total)
                )
                summary = await run_h7_entity(
                    openrouter, args.cases, args.concurrency, remaining_budget,
                )
                cumulative_total += sum(
                    s.get("total_cost_usd", 0.0) for s in summary.values() if isinstance(s, dict)
                )
                continue

            if hid not in HYPOTHESES:
                print(f"!! Hypothesis '{hid}' not registered.", file=sys.stderr)
                continue
            description, classify_func = HYPOTHESES[hid]

            remaining_budget = (
                None if args.budget_cap is None
                else max(0.0, args.budget_cap - cumulative_total)
            )
            predictions, run_cost = await run_hypothesis(
                hid, description, classify_func, cases, openrouter,
                concurrency=args.concurrency,
                budget_cap=remaining_budget,
            )
            cumulative_total += run_cost
            metrics = compute_metrics(cases, predictions)
            verdict, good_count, statuses = metrics_to_verdict(metrics)

            # Per-hypothesis JSONL
            jsonl_path = write_predictions_jsonl(hid, cases, predictions)

            # Per-hypothesis JSON metric snapshot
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
    print(f"Total spend: ${cumulative_total:.4f}", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
