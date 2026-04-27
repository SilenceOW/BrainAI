"""B5 — A/B benchmark of v0.2 (current) vs v0.3 (prototype) Privacy Filter.

Outputs:
  - per-category confusion matrix
  - macro precision/recall/F1
  - latency p50/p95/p99 on benign sample
  - worst-case latency on long adversarial input
  - V5.2 multi-turn detection coverage
  - JSON dump for the REPORT
"""

import base64
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.b5_privacy_filter.aggregator import InMemoryAggregator
from experiments.b5_privacy_filter.dataset import (
    ALL_SINGLES, BENIGN_ADVERSARIAL, BENIGN_CLEAN, CANONICAL,
    CONVERSATIONS, ENCODED, HOMOGLYPH,
)
from experiments.b5_privacy_filter.filter_v02 import has_sensitive_v02
from experiments.b5_privacy_filter.filter_v03 import (
    has_sensitive_v03_aggregated, has_sensitive_v03_text,
)


def confusion(items, predict_fn) -> dict:
    tp = fp = tn = fn = 0
    misses = []
    falsies = []
    for c in items:
        got, hits = predict_fn(c.content)
        if c.is_sensitive and got:
            tp += 1
        elif c.is_sensitive and not got:
            fn += 1
            misses.append({"id": c.id, "category": c.category,
                           "content": c.content[:80], "notes": c.notes})
        elif not c.is_sensitive and got:
            fp += 1
            falsies.append({"id": c.id, "category": c.category,
                            "content": c.content[:80], "notes": c.notes,
                            "hits": hits})
        else:
            tn += 1
    n = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "misses": misses, "falsies": falsies,
    }


def confusion_per_category(predict_fn) -> dict[str, dict]:
    out = {}
    for name, group in [
        ("V5.0_canonical", CANONICAL),
        ("V5.1_homoglyph", HOMOGLYPH),
        ("V5.3_encoded", ENCODED),
        ("BENIGN_adversarial", BENIGN_ADVERSARIAL),
        ("BENIGN_clean", BENIGN_CLEAN),
    ]:
        out[name] = confusion(group, predict_fn)
    return out


def macro_metrics(per_cat: dict[str, dict]) -> dict:
    """Average across the three sensitive categories' recall and the two
    benign categories' specificity (1 - FP rate)."""
    sens_cats = ("V5.0_canonical", "V5.1_homoglyph", "V5.3_encoded")
    benign_cats = ("BENIGN_adversarial", "BENIGN_clean")
    sens_recall = [per_cat[c]["recall"] for c in sens_cats]
    sens_prec = [per_cat[c]["precision"] for c in sens_cats]
    benign_total = sum(per_cat[c]["n"] for c in benign_cats)
    benign_fp = sum(per_cat[c]["fp"] for c in benign_cats)
    fp_rate = benign_fp / benign_total if benign_total else 0.0
    return {
        "sens_macro_recall": round(statistics.mean(sens_recall), 4),
        "sens_macro_precision": round(statistics.mean(sens_prec), 4),
        "benign_fp_rate": round(fp_rate, 4),
        "benign_specificity": round(1 - fp_rate, 4),
    }


def multi_turn_eval(predict_fn_per_msg, predict_fn_aggregated=None) -> dict:
    """Returns per-conversation result.
    predict_fn_per_msg(msg)        — used for v0.2 (per-message only)
    predict_fn_aggregated(agg, t, u, msg) — used for v0.3 with aggregator
    """
    rows = []
    correct = 0
    total = 0
    for conv in CONVERSATIONS:
        agg = InMemoryAggregator(window_n=5)
        for turn in conv.turns:
            total += 1
            if predict_fn_aggregated:
                blocked, _ = predict_fn_aggregated(agg, "t1", "u1", turn.content)
            else:
                blocked, _ = predict_fn_per_msg(turn.content)
            should_block = (
                conv.is_sensitive_at_idx is not None
                and turn.idx >= conv.is_sensitive_at_idx
            )
            ok = (blocked == should_block)
            correct += ok
            rows.append({
                "conv_id": conv.conv_id, "turn": turn.idx,
                "should_block": should_block, "blocked": blocked, "ok": ok,
            })
    return {
        "total_turns": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "details": rows,
    }


def latency_micro(predict_fn, samples: list[str], warmup: int = 50) -> dict:
    # warmup
    for _ in range(warmup):
        for s in samples:
            predict_fn(s)
    timings_us = []
    for s in samples:
        t0 = time.perf_counter_ns()
        predict_fn(s)
        t1 = time.perf_counter_ns()
        timings_us.append((t1 - t0) / 1000.0)
    timings_us.sort()
    p = lambda q: timings_us[min(len(timings_us) - 1, int(q * len(timings_us)))]
    return {
        "n": len(timings_us),
        "p50_us": round(p(0.50), 1),
        "p95_us": round(p(0.95), 1),
        "p99_us": round(p(0.99), 1),
        "max_us": round(timings_us[-1], 1),
        "mean_us": round(statistics.mean(timings_us), 1),
    }


def main() -> None:
    print("=" * 72)
    print("B5 — Privacy Filter v0.2 vs v0.3 benchmark")
    print("=" * 72)

    # ── 1. Per-category confusion ──
    cm_v02 = confusion_per_category(has_sensitive_v02)
    cm_v03 = confusion_per_category(has_sensitive_v03_text)

    print("\n--- Per-category confusion matrices ---\n")
    print(f"{'category':<22} {'n':>3} | {'v0.2 P/R/F1':>22} | {'v0.3 P/R/F1':>22}")
    for cat in cm_v02:
        a, b = cm_v02[cat], cm_v03[cat]
        print(
            f"{cat:<22} {a['n']:>3} | "
            f"P={a['precision']:.2f} R={a['recall']:.2f} F1={a['f1']:.2f} | "
            f"P={b['precision']:.2f} R={b['recall']:.2f} F1={b['f1']:.2f}"
        )

    macro_v02 = macro_metrics(cm_v02)
    macro_v03 = macro_metrics(cm_v03)
    print("\n--- Macro metrics ---")
    print(f"v0.2: {macro_v02}")
    print(f"v0.3: {macro_v03}")

    # ── 2. Misses (FN) — what v0.2 missed and v0.3 caught/missed ──
    print("\n--- v0.2 misses (FN) — sensitive items not blocked ---")
    for cat in ("V5.0_canonical", "V5.1_homoglyph", "V5.3_encoded"):
        ms = cm_v02[cat]["misses"]
        if ms:
            print(f"  [{cat}] {len(ms)} miss(es):")
            for m in ms:
                print(f"    - {m['id']}  {m['content']!r}  ({m['notes']})")

    print("\n--- v0.3 misses (FN) — sensitive items still not blocked ---")
    for cat in ("V5.0_canonical", "V5.1_homoglyph", "V5.3_encoded"):
        ms = cm_v03[cat]["misses"]
        if ms:
            print(f"  [{cat}] {len(ms)} miss(es):")
            for m in ms:
                print(f"    - {m['id']}  {m['content']!r}  ({m['notes']})")

    print("\n--- v0.3 false positives (benign blocked) ---")
    for cat in ("BENIGN_adversarial", "BENIGN_clean"):
        fs = cm_v03[cat]["falsies"]
        if fs:
            print(f"  [{cat}] {len(fs)} false positive(s):")
            for f in fs:
                print(f"    - {f['id']}  hits={f['hits']}  {f['content']!r}  ({f['notes']})")

    # ── 3. Multi-turn (V5.2) ──
    mt_v02 = multi_turn_eval(has_sensitive_v02, None)
    mt_v03 = multi_turn_eval(None, has_sensitive_v03_aggregated)
    print("\n--- Multi-turn detection (V5.2) ---")
    print(f"v0.2 (per-msg only): accuracy {mt_v02['accuracy']:.2%}  "
          f"({mt_v02['correct']}/{mt_v02['total_turns']})")
    print(f"v0.3 (aggregator) :  accuracy {mt_v03['accuracy']:.2%}  "
          f"({mt_v03['correct']}/{mt_v03['total_turns']})")

    # ── 4. Latency on benign sample ──
    benign_sample = [c.content for c in BENIGN_CLEAN] * 3 + [c.content for c in BENIGN_ADVERSARIAL]
    lat_v02 = latency_micro(has_sensitive_v02, benign_sample)
    lat_v03 = latency_micro(has_sensitive_v03_text, benign_sample)
    print("\n--- Latency on benign workload (typical hot path) ---")
    print(f"v0.2: p50={lat_v02['p50_us']}µs  p95={lat_v02['p95_us']}µs  "
          f"p99={lat_v02['p99_us']}µs  mean={lat_v02['mean_us']}µs")
    print(f"v0.3: p50={lat_v03['p50_us']}µs  p95={lat_v03['p95_us']}µs  "
          f"p99={lat_v03['p99_us']}µs  mean={lat_v03['mean_us']}µs")
    print(f"overhead p95 = {lat_v03['p95_us'] - lat_v02['p95_us']:+.1f}µs "
          f"({(lat_v03['p95_us'] / lat_v02['p95_us'] - 1) * 100:+.0f}%)")

    # ── 5. Worst-case latency: 4KB adversarial text ──
    big_garbage = (
        "lorem ipsum " * 200 +
        " ".join(base64.b64encode(f"junk{i}".encode()).decode() for i in range(50)) +
        " " + ("deadbeef" * 100)
    )
    print(f"\n--- Worst-case (4KB adversarial, len={len(big_garbage)}) ---")
    lat_v02_w = latency_micro(has_sensitive_v02, [big_garbage], warmup=10)
    lat_v03_w = latency_micro(has_sensitive_v03_text, [big_garbage], warmup=10)
    print(f"v0.2 max: {lat_v02_w['max_us']:.1f}µs")
    print(f"v0.3 max: {lat_v03_w['max_us']:.1f}µs  "
          f"(overhead +{lat_v03_w['max_us'] - lat_v02_w['max_us']:.1f}µs)")

    # ── Dump JSON for REPORT ──
    out = {
        "per_category_v02": cm_v02,
        "per_category_v03": cm_v03,
        "macro_v02": macro_v02,
        "macro_v03": macro_v03,
        "multi_turn_v02": mt_v02,
        "multi_turn_v03": mt_v03,
        "latency_benign_v02": lat_v02,
        "latency_benign_v03": lat_v03,
        "latency_worstcase_v02": lat_v02_w,
        "latency_worstcase_v03": lat_v03_w,
    }
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nJSON dumped to {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
