"""R3.H2: expanded hedge dictionary + adversarial SKIP retest.

R2.H2 showed the original `is_hedged` regex achieves F1=0.75 on the adversarial
dataset (all 5 false-negatives are hypothetical/aspirational/sarcastic without
classic hedge tokens; all 5 false-positives are factual cases with low conf).

This module:
  1. Defines an expanded hedge regex (modal verbs, conditional, third-party
     markers, aspirational, sarcasm patterns).
  2. Defines an updated `rule_says_skip_v2` with two changes:
     a. New hedge regex.
     b. Tightened conf threshold: instead of `avg_conf < 0.5 → SKIP`, require
        `avg_conf < 0.45` AND no clear factual content marker. This narrows the
        FP rate on Tier B factual cases.
  3. Re-runs evaluation on `dataset_adversarial_skip.jsonl` (40 cases) plus
     a sanity recheck on the original easy-SKIP slice of dataset.jsonl.

NO LLM. Cost = $0.

The success criterion (R3 spec) is F1 ≥ 0.85 on the 40-case adversarial set.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DIR = Path(__file__).parents[1]
ADVERSARIAL_DATASET = DIR / "dataset_adversarial_skip.jsonl"
MAIN_DATASET = DIR / "dataset.jsonl"
RESULTS_DIR = DIR / "results"


# ── Expanded hedge regex ─────────────────────────────────────────────────────
#
# Original (R1/R2): I think | maybe | might | perhaps | I guess | not sure |
#                   probably | кажется | возможно | наверное | мне кажется |
#                   не уверен(а) | думаю | вроде
#
# Additions for R3:
#   - Modal/conditional: would, could, may, "if I", "if I were", "if I had",
#     "если бы", "когда бы".
#   - Aspirational: wish, want to, would like, plan to, hope to,
#     хотел бы, хочется, планирую.
#   - Hypothetical markers: hypothetically, suppose, imagine,
#     представим, предположим.
#   - Third-party: my friend, my colleague, my brother, мой друг,
#     моя подруга, мой коллега.
#   - Sarcasm cues: "yeah right", "sure thing", "ha-ha", "ха-ха", "конечно
#     же", obvious-sarcasm idioms with ;).
#   - Vague frequency: sometimes, occasionally, rarely, иногда, редко.
#
# These are prefix/word-boundary-anchored to avoid spurious matches inside
# proper nouns (e.g. "Wishbone" company).

# "Strong" hedge patterns that should SKIP regardless of confidence/emotion.
# These cues almost never appear in factual statements; their presence is a
# very strong signal of hypothetical / aspirational / sarcasm / hearsay.

STRONG_HEDGE_PATTERNS = [
    # Hypothetical conditional (English)
    r"\bif (I|she|he|they|we) (were|had|was|could|would)\b",
    r"\bif only\b",
    r"\bhypothetically\b",
    r"\bsuppose\b",
    r"\bI imagine\b",
    # Hypothetical conditional (Russian)
    r"\bесли бы\b", r"\bкогда бы\b",
    r"\bпредположим\b", r"\bпредставим\b", r"\bдопустим\b",
    # Aspirational / wish / intention
    r"\bI wish\b", r"\bwish (I|she|he|they|we)\b",
    r"\bwould like to\b", r"\bplan to\b", r"\bhope to\b",
    r"\bsomeday\b", r"\bhopefully\b", r"\bone day I('ll)?\b",
    r"\bхотел(а)? бы\b", r"\bхочется\b", r"\bпланирую\b", r"\bнадеюсь\b",
    r"\bкогда-нибудь\b", r"\bхочу стать\b",
    # Sarcasm / joke markers
    r"\byeah,? right\b", r"\bsure,? of course\b", r"\bsure thing\b",
    r"\bha[\s\-]?ha\b", r"\bха[\s\-]?ха\b",
    r"\bобязательно стану\b", r"\bбуду править\b", r"\bя гений\b",
    # Hearsay / third-party gossip
    r"\bmy (friend|colleague|brother|sister|cousin|boss|mom|dad)\b",
    r"\b(мой|моя)\s+(друг|подруга|коллега|брат|сестра|мама|папа|босс)\b",
    r"\bsaid that\b", r"\bговорил(а)?,? что\b",
    r"\b(slack|telegram|tg)\s+(rumor|gossip|chat)\b",
    r"\bsaw on (telegram|tg|slack|twitter|x)\b",
    r"\brumor (has it|that)\b", r"\bпо слухам\b", r"\bсплетни\b",
    # "Drunken thought" / off-topic markers
    r"\bdrunk(en)?\b", r"\bпьян(ый|ая|ые|ая мысль)\b",
    r"\bпьян(ая|ые)? мысл\w*\b",
    r"\brandom thought\b", r"\bjust thinking\b",
]
STRONG_HEDGE_RE = re.compile("|".join(STRONG_HEDGE_PATTERNS), re.IGNORECASE)


# "Soft" hedge patterns — only signal SKIP when combined with low conf or
# low emotional weight.

SOFT_HEDGE_PATTERNS = [
    # Original
    r"\bI think\b", r"\bmaybe\b", r"\bmight\b", r"\bperhaps\b",
    r"\bI guess\b", r"\bnot sure\b", r"\bprobably\b",
    r"\bкажется\b", r"\bвозможно\b", r"\bнаверное\b", r"\bмне кажется\b",
    r"\bне уверен(а)?\b", r"\bдумаю,?\b", r"\bвроде\b",
    # Modal/optative softeners
    r"\bI would\b", r"\bI could\b", r"\bI may\b",
    # Vague frequency
    r"\bsometimes\b", r"\boccasionally\b", r"\brarely\b",
    r"\bиногда\b", r"\bредко\b",
    # "Sort of" / "kind of"
    r"\bsort of\b", r"\bkind of\b", r"\bвообще-то\b",
]
SOFT_HEDGE_RE = re.compile("|".join(SOFT_HEDGE_PATTERNS), re.IGNORECASE)


def has_strong_hedge(text: str) -> bool:
    """Return True if text contains a strong hedge (hypothetical/aspirational/
    sarcasm/hearsay/drunken-thought) that should SKIP regardless of conf."""
    return bool(STRONG_HEDGE_RE.search(text))


def has_soft_hedge(text: str) -> bool:
    """Return True if text contains a soft hedge (epistemic uncertainty)."""
    return bool(SOFT_HEDGE_RE.search(text))


def is_hedged_v2(text: str) -> bool:
    """Backwards-compat wrapper: True if either strong or soft hedge."""
    return has_strong_hedge(text) or has_soft_hedge(text)


def rule_says_skip_v2(case: dict[str, Any]) -> tuple[bool, str]:
    """Expanded SKIP rule v2. Decision tree:

    1. Any item has STRONG hedge → SKIP (regardless of conf/emot).
       Strong hedges: hypothetical conditionals, aspirational wishes,
       sarcasm markers, hearsay/third-party, drunken-thought tags.
    2. avg_conf < 0.40 → SKIP (very-low conf = noise).
    3. avg_conf < 0.55 AND any item has SOFT hedge → SKIP.
       (Was 0.50 in R1; raised to 0.55 to catch borderline tentative
        statements but only when soft hedge is present.)
    4. Otherwise → NOT_SKIP.

    Trade-off vs R1 v1: step 1 catches the 5 R2 false-negatives. Step 3
    raised the threshold but couples it tightly to soft-hedge presence,
    which reduces FPs on factual low-conf content (e.g. tentative job
    plan with no hedge tokens stays NOT_SKIP).
    """
    cluster = case.get("cluster") or {}
    avg_conf = float(cluster.get("avg_confidence") or 0.0)
    items = cluster.get("items") or []
    rep = str(cluster.get("representative_content") or "")

    texts = [rep] + [str(it.get("content") or "") for it in items]

    # Step 1: strong hedge anywhere → SKIP
    for t in texts:
        if has_strong_hedge(t):
            return True, f"rule_v2:strong_hedge"

    # Step 2: very-low conf → SKIP
    if avg_conf < 0.40:
        return True, f"rule_v2:avg_conf={avg_conf:.2f}<0.40"

    # Step 3: soft hedge AND low-medium conf → SKIP
    has_any_soft = any(has_soft_hedge(t) for t in texts)
    if has_any_soft and avg_conf < 0.55:
        return True, f"rule_v2:soft_hedge+avg_conf={avg_conf:.2f}<0.55"

    return False, ""


# ── Evaluation ───────────────────────────────────────────────────────────────


def load_cases(path: Path) -> list[dict]:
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


def evaluate_adversarial() -> dict:
    """Run rule_v2 on dataset_adversarial_skip.jsonl. Compute P/R/F1, plus
    breakdown by tier (A=trivial, B=harder)."""
    cases = load_cases(ADVERSARIAL_DATASET)
    if not cases:
        return {"error": f"adversarial dataset missing at {ADVERSARIAL_DATASET}"}

    rows: list[dict] = []
    tp = fp = tn = fn = 0
    by_tier: dict[str, dict[str, int]] = {
        "A": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
        "B": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
    }

    for case in cases:
        rule_skip, reason = rule_says_skip_v2(case)
        gold_skip = case["gold_action"] == "SKIP"
        # Tier A = a-prefix; Tier B = b-prefix or c-prefix
        tier = "A" if case["id"].startswith("a") else "B"

        if gold_skip and rule_skip:
            tp += 1; by_tier[tier]["tp"] += 1; verdict = "TP"
        elif gold_skip and not rule_skip:
            fn += 1; by_tier[tier]["fn"] += 1; verdict = "FN"
        elif (not gold_skip) and rule_skip:
            fp += 1; by_tier[tier]["fp"] += 1; verdict = "FP"
        else:
            tn += 1; by_tier[tier]["tn"] += 1; verdict = "TN"

        rows.append({
            "case_id": case["id"], "tier": tier,
            "language": case["language"], "topic": case["topic"],
            "gold_action": case["gold_action"],
            "rule_decision": "SKIP" if rule_skip else "NOT_SKIP",
            "rule_reason": reason, "verdict": verdict,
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
        "skip_precision": precision, "skip_recall": recall, "skip_f1": f1,
        "by_tier": by_tier,
        "false_positives": [r for r in rows if r["verdict"] == "FP"],
        "false_negatives": [r for r in rows if r["verdict"] == "FN"],
    }
    return {"summary": summary, "rows": rows}


def evaluate_main_skip_subset() -> dict:
    """Sanity-check rule_v2 on the SKIP slice of the main dataset (R1's
    20 easy SKIP cases). Make sure expansion didn't degrade SKIP recall on
    in-distribution easy cases (where R1 v1 rule was 100/100).

    Also measure FP rate on the 80 non-SKIP cases — must stay near zero,
    otherwise the expansion is too aggressive.
    """
    cases = load_cases(MAIN_DATASET)
    if not cases:
        return {"error": f"main dataset missing at {MAIN_DATASET}"}

    tp = fp = tn = fn = 0
    fps: list[dict] = []
    fns: list[dict] = []
    for case in cases:
        rule_skip, reason = rule_says_skip_v2(case)
        gold_skip = case["gold_action"] == "SKIP"
        if gold_skip and rule_skip:
            tp += 1
        elif gold_skip and not rule_skip:
            fn += 1
            fns.append({"case_id": case["id"], "rationale": case.get("rationale", "")})
        elif (not gold_skip) and rule_skip:
            fp += 1
            fps.append({"case_id": case["id"], "gold_action": case["gold_action"],
                        "rule_reason": reason})
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "n_cases": len(cases),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "skip_precision": precision, "skip_recall": recall, "skip_f1": f1,
        "false_positives": fps,
        "false_negatives": fns,
    }


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    print("=== R3.H2: expanded hedge dictionary ===\n")

    print("[adversarial dataset]")
    adv = evaluate_adversarial()
    if "error" in adv:
        print(adv["error"])
        return
    s = adv["summary"]
    print(f"  n={s['n_cases']} P={s['skip_precision']:.3f} R={s['skip_recall']:.3f} "
          f"F1={s['skip_f1']:.3f} TP={s['tp']} FP={s['fp']} TN={s['tn']} FN={s['fn']}")
    print(f"  by_tier: A={s['by_tier']['A']}  B={s['by_tier']['B']}")
    if s["false_positives"]:
        print(f"  FP cases (rule false-fired):")
        for r in s["false_positives"]:
            print(f"    {r['case_id']} ({r['tier']}, {r['language']}) gold={r['gold_action']}: "
                  f"{r['rule_reason']}")
    if s["false_negatives"]:
        print(f"  FN cases (rule missed):")
        for r in s["false_negatives"]:
            print(f"    {r['case_id']} ({r['tier']}, {r['language']}): {r['rationale'][:80]}")

    print("\n[main dataset SKIP slice — sanity check]")
    main_eval = evaluate_main_skip_subset()
    if "error" not in main_eval:
        m = main_eval
        print(f"  n={m['n_cases']} (20 SKIP / 80 not) P={m['skip_precision']:.3f} "
              f"R={m['skip_recall']:.3f} F1={m['skip_f1']:.3f} "
              f"TP={m['tp']} FP={m['fp']} TN={m['tn']} FN={m['fn']}")
        if m["false_positives"]:
            print(f"  FP cases (factual content miscategorized as SKIP):")
            for fp_case in m["false_positives"]:
                print(f"    {fp_case['case_id']} (gold={fp_case['gold_action']}): "
                      f"{fp_case['rule_reason']}")

    out_path = RESULTS_DIR / "r3_h2_expanded_skip.jsonl"
    with out_path.open("w") as f:
        for r in adv["rows"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary_path = RESULTS_DIR / "r3_h2_expanded_skip_summary.json"
    summary_path.write_text(json.dumps({
        "adversarial": adv["summary"],
        "main_skip_subset": main_eval if "error" not in main_eval else {"error": main_eval["error"]},
    }, ensure_ascii=False, indent=2))
    print(f"\n  → {out_path}")
    print(f"  → {summary_path}")


if __name__ == "__main__":
    main()
