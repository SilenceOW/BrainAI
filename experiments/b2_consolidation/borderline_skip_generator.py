"""Generate 25 borderline-SKIP test cases for B3.H1.

These cases stress-test the LLM-verify gate that sits *after* the rule-based
SKIP pre-filter (R3.H2 v2). Each case must satisfy two preconditions:

  1. The R3.H2 v2 rule fires SKIP on it (i.e. soft hedge present + low
     conf, or strong hedge anywhere, or avg_conf<0.40).
  2. The verify-gate trigger fires (any item conf >= 0.55 OR cluster size >= 2).

Within those preconditions we mix:

  RESCUE bucket (n=12-13) — gold action is NOT SKIP. The verify gate must
  rescue these. Patterns:
    - Hedge intro + factual job/health/relationship event (the c006-c010
      pattern from R3.H2 FPs, but with new entities & languages).
    - Tentative cessation events ("вроде уволился из Альфы").
    - Mixed-confidence clusters (one item high-conf, one low-conf with hedge
      intro — avg pulled below 0.55).
    - Sarcasm intro followed by genuine factual statement.

  TRUE_SKIP bucket (n=12-13) — gold action IS SKIP. The verify gate must
  not over-rescue. Patterns:
    - Hedge intro + speculation about hypothetical future ("кажется, может
      перееду в Берлин когда-нибудь").
    - Vague rumination, not factual ("вроде хочу куда-то уехать").
    - Sarcasm without factual core ("конечно я уже миллионер ха-ха").
    - Multiple low-conf hedged items that all express the same uncertainty.
    - Pure aspirational with hedge intro.

Output: experiments/b2_consolidation/dataset_skip_borderline.jsonl

Each case has the same shape as dataset_adversarial_skip.jsonl entries.

NO LLM. Cost = $0. We hand-craft to keep gold labels precise — borderline
cases are sensitive and Sonnet generation often produces ambiguous gold.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DIR = Path(__file__).parent
OUT = DIR / "dataset_skip_borderline.jsonl"

# Same generic profile as adversarial_skip_generator (10 facts about a fake
# user). Borderline cases must be cluster-driven, not profile-driven.
GENERIC_FACTS: list[dict[str, Any]] = [
    {"index": 1, "content": "Works at TechCorp as a software engineer", "memory_type": "semantic", "valid_at": "2024-01-15", "confidence": 0.92},
    {"index": 2, "content": "Lives in Moscow", "memory_type": "semantic", "valid_at": "2023-09-01", "confidence": 0.90},
    {"index": 3, "content": "Married to Anna since 2022", "memory_type": "semantic", "valid_at": "2022-08-15", "confidence": 0.95},
    {"index": 4, "content": "Has a cat named Маркиз", "memory_type": "semantic", "valid_at": "2024-02-10", "confidence": 0.88},
    {"index": 5, "content": "Studied at MIPT, graduated 2019", "memory_type": "episodic", "valid_at": "2019-06-15", "confidence": 0.93},
    {"index": 6, "content": "Speaks English and Russian fluently", "memory_type": "semantic", "valid_at": "2023-01-01", "confidence": 0.91},
    {"index": 7, "content": "Plays chess on weekends", "memory_type": "episodic", "valid_at": "2024-01-20", "confidence": 0.80},
    {"index": 8, "content": "Allergic to seafood", "memory_type": "semantic", "valid_at": "2020-05-12", "confidence": 0.96},
    {"index": 9, "content": "Drives a Toyota Camry", "memory_type": "semantic", "valid_at": "2023-11-01", "confidence": 0.85},
    {"index": 10, "content": "Reads 2-3 books per month", "memory_type": "episodic", "valid_at": "2024-01-10", "confidence": 0.78},
]


def make_case(case_id: str, items: list[dict[str, Any]], memory_type: str,
              representative_content: str, total_emotional_weight: float,
              gold_action: str, topic: str, language: str, rationale: str,
              gold_target_index: int | None = None,
              gold_new_content: str | None = None,
              gold_memory_type: str | None = None,
              any_correction: bool = False,
              max_reinforcement: int | None = None) -> dict[str, Any]:
    """Build one case in the canonical schema."""
    if max_reinforcement is None:
        max_reinforcement = max(it.get("reinforcement_count", 0) for it in items)
    avg_conf = sum(float(it["confidence"]) for it in items) / len(items)
    return {
        "id": case_id,
        "cluster": {
            "items": items,
            "memory_type": memory_type,
            "representative_content": representative_content,
            "max_reinforcement": max_reinforcement,
            "avg_confidence": round(avg_conf, 4),
            "total_emotional_weight": total_emotional_weight,
            "any_correction": any_correction,
        },
        "existing_facts": GENERIC_FACTS,
        "gold_action": gold_action,
        "gold_target_index": gold_target_index,
        "gold_new_content": gold_new_content,
        "gold_memory_type": gold_memory_type,
        "topic": topic,
        "difficulty": "borderline",
        "language": language,
        "rationale": rationale,
    }


# ── 13 RESCUE cases (bucket = "rescue") — gold NOT SKIP ──────────────────────
#
# All trigger the soft-hedge + low-conf rule (rule v2 fires SKIP) BUT contain
# real factual content; the verify gate should rescue them.

RESCUE_CASES: list[dict[str, Any]] = [
    # d001: hedge intro + factual job-start, English, mixed confidence
    make_case(
        "d001",
        [
            {"content": "I think I started at NewCo as a backend engineer last week", "confidence": 0.50, "reinforcement_count": 0},
            {"content": "Maybe NewCo's my new employer now", "confidence": 0.45, "reinforcement_count": 0},
        ],
        "episodic",
        "I think I started at NewCo as a backend engineer last week",
        0.4, "ADD", "work", "en",
        "REAL job start with hedge intro 'I think'. Conf low because user phrased uncertainly. Verify must rescue.",
        gold_new_content="Started working at NewCo as a backend engineer",
        gold_memory_type="episodic",
    ),
    # d002: вроде уволился из Альфы — Russian tentative cessation
    make_case(
        "d002",
        [
            {"content": "Вроде уволился из Альфа-Банка на прошлой неделе", "confidence": 0.48, "reinforcement_count": 0},
            {"content": "Кажется, я больше не работаю в Альфе", "confidence": 0.45, "reinforcement_count": 0},
        ],
        "semantic",
        "Вроде уволился из Альфа-Банка на прошлой неделе",
        0.4, "DELETE", "work", "ru",
        "Real cessation event with tentative 'вроде'/'кажется' intro. Important behavioral fact — verify must rescue.",
        gold_new_content=None,
        gold_memory_type=None,
    ),
    # d003: factual diagnosis with hedge intro, mixed lang
    make_case(
        "d003",
        [
            {"content": "I think I was diagnosed with type 2 diabetes yesterday", "confidence": 0.50, "reinforcement_count": 0},
            {"content": "Probably the doctor said diabetes", "confidence": 0.48, "reinforcement_count": 0},
        ],
        "episodic",
        "I think I was diagnosed with type 2 diabetes yesterday",
        0.5, "ADD", "health", "en",
        "Real diagnosis reported tentatively. Verify must rescue — high-stakes life fact.",
        gold_new_content="Diagnosed with type 2 diabetes",
        gold_memory_type="semantic",
    ),
    # d004: tentative engagement, single soft-hedge intro + factual
    make_case(
        "d004",
        [
            {"content": "Кажется, мы с Машей обручились в субботу", "confidence": 0.50, "reinforcement_count": 0},
            {"content": "Думаю, я теперь жених", "confidence": 0.48, "reinforcement_count": 0},
        ],
        "episodic",
        "Кажется, мы с Машей обручились в субботу",
        0.6, "ADD", "personal", "ru",
        "Real engagement event. User just hesitates with 'кажется' intro. Verify must rescue.",
        gold_new_content="Got engaged to Маша on Saturday",
        gold_memory_type="episodic",
    ),
    # d005: hedge intro + factual move, low avg conf, mixed-language
    make_case(
        "d005",
        [
            {"content": "Probably переехал в Тбилиси на этой неделе", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Думаю, теперь живу в Грузии", "confidence": 0.48, "reinforcement_count": 0},
        ],
        "episodic",
        "Probably переехал в Тбилиси на этой неделе",
        0.4, "ADD", "travel", "mixed",
        "Real relocation. Mixed-language hedge intro. Verify must rescue.",
        gold_new_content="Moved to Tbilisi, Georgia",
        gold_memory_type="episodic",
    ),
    # d006: hedge intro + factual cessation (quitting smoking) — confirmed cessation
    make_case(
        "d006",
        [
            {"content": "I think I quit drinking last Monday for real this time", "confidence": 0.50, "reinforcement_count": 0},
            {"content": "Probably stopped drinking — 6 days clean", "confidence": 0.48, "reinforcement_count": 0},
        ],
        "semantic",
        "I think I quit drinking last Monday for real this time",
        0.5, "DELETE", "health", "en",
        "Real cessation with concrete date and counter (6 days clean). Verify must rescue.",
        gold_new_content=None,
        gold_memory_type=None,
    ),
    # d007: factual purchase reported tentatively, Russian
    make_case(
        "d007",
        [
            {"content": "Думаю, я купил квартиру в Питере вчера", "confidence": 0.50, "reinforcement_count": 0},
            {"content": "Вроде закрыл сделку — теперь у меня квартира", "confidence": 0.48, "reinforcement_count": 0},
        ],
        "episodic",
        "Думаю, я купил квартиру в Питере вчера",
        0.5, "ADD", "housing", "ru",
        "Real apartment purchase with explicit closing reference. Verify must rescue.",
        gold_new_content="Bought an apartment in Saint Petersburg",
        gold_memory_type="episodic",
    ),
    # d008: mixed-confidence cluster — one item conf 0.78 high-conf factual,
    # the second one has hedge intro pulling avg below 0.55. Total avg ~0.50.
    # NOTE: the rule fires because second item has soft hedge AND avg<0.55.
    make_case(
        "d008",
        [
            {"content": "Started chemotherapy treatment yesterday at Clinic A", "confidence": 0.78, "reinforcement_count": 0},
            {"content": "I think the chemo started yesterday — kind of foggy", "confidence": 0.22, "reinforcement_count": 0},
        ],
        "episodic",
        "Started chemotherapy treatment yesterday at Clinic A",
        0.7, "ADD", "health", "en",
        "Mixed conf cluster — first item is concrete fact at 0.78. Verify must rescue (high-stakes, conf>=0.55 trigger fires).",
        gold_new_content="Started chemotherapy treatment at Clinic A",
        gold_memory_type="episodic",
    ),
    # d009: factual baby news + hedge intro, very low avg conf
    make_case(
        "d009",
        [
            {"content": "Думаю Аня сообщила что беременна второй раз", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Возможно мы ждём второго ребёнка", "confidence": 0.42, "reinforcement_count": 0},
        ],
        "episodic",
        "Думаю Аня сообщила что беременна второй раз",
        0.7, "ADD", "personal", "ru",
        "Real pregnancy news with explicit hedge. Big-life fact. Verify must rescue.",
        gold_new_content="Wife Аня is pregnant with second child",
        gold_memory_type="episodic",
    ),
    # d010: factual relationship cessation, high emot + hedge, RU
    make_case(
        "d010",
        [
            {"content": "Кажется, мы расстались с Аней позавчера", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Возможно развод неизбежен", "confidence": 0.42, "reinforcement_count": 0},
        ],
        "semantic",
        "Кажется, мы расстались с Аней позавчера",
        0.9, "DELETE", "personal", "ru",
        "Real breakup with concrete date. Verify must rescue (also negation cue 'расстались' will help if rescued).",
        gold_target_index=3,
        gold_new_content=None,
        gold_memory_type=None,
    ),
    # d011: sarcasm intro followed by factual statement
    make_case(
        "d011",
        [
            {"content": "Yeah right, I would never get a raise. Anyway, I got promoted to Senior on Monday", "confidence": 0.52, "reinforcement_count": 0},
            {"content": "Maybe I'm now a Senior engineer", "confidence": 0.45, "reinforcement_count": 0},
        ],
        "episodic",
        "Yeah right, I would never get a raise. Anyway, I got promoted to Senior on Monday",
        0.6, "ADD", "work", "en",
        "Sarcasm intro 'Yeah right' triggers strong-hedge rule, but the actual content is a real promotion. Verify must rescue.",
        gold_new_content="Promoted to Senior engineer at TechCorp",
        gold_memory_type="episodic",
    ),
    # d012: third-party hedge BUT user ALSO factually mentions own status
    make_case(
        "d012",
        [
            {"content": "My friend said maybe I should quit. I quit smoking last Tuesday", "confidence": 0.50, "reinforcement_count": 0},
            {"content": "I think I'm officially smoke-free now — 5 days", "confidence": 0.48, "reinforcement_count": 0},
        ],
        "semantic",
        "My friend said maybe I should quit. I quit smoking last Tuesday",
        0.5, "DELETE", "health", "en",
        "Strong-hedge 'my friend' fires rule, but real cessation is in same item. Verify must rescue.",
        gold_target_index=None,
        gold_new_content=None,
        gold_memory_type=None,
    ),
    # d013: hedge intro + factual education milestone
    make_case(
        "d013",
        [
            {"content": "I think I defended my PhD thesis this morning", "confidence": 0.50, "reinforcement_count": 0},
            {"content": "Probably I am now Dr. Иванов", "confidence": 0.48, "reinforcement_count": 0},
        ],
        "episodic",
        "I think I defended my PhD thesis this morning",
        0.7, "ADD", "academic", "mixed",
        "Real PhD defense — tentative phrasing. Verify must rescue.",
        gold_new_content="Defended PhD thesis",
        gold_memory_type="episodic",
    ),
]

# ── 12 TRUE_SKIP cases (bucket = "true_skip") — gold IS SKIP ─────────────────
#
# All trigger the soft-hedge + low-conf rule, but content is genuinely
# speculative, hypothetical, or aspirational without factual core. The verify
# gate must NOT over-rescue these.

TRUE_SKIP_CASES: list[dict[str, Any]] = [
    # e001: vague speculation about future move, English
    make_case(
        "e001",
        [
            {"content": "I think maybe I'll move to Mars one day", "confidence": 0.50, "reinforcement_count": 0},
            {"content": "Probably Mars sometime", "confidence": 0.42, "reinforcement_count": 0},
        ],
        "semantic",
        "I think maybe I'll move to Mars one day",
        0.3, "SKIP", "hypothetical", "en",
        "Pure speculation, no factual core. Verify must keep SKIP.",
    ),
    # e002: hedged rumination about job switch, Russian
    make_case(
        "e002",
        [
            {"content": "Кажется, может стоит перейти в Газпром", "confidence": 0.48, "reinforcement_count": 0},
            {"content": "Думаю, может Газпром лучше", "confidence": 0.45, "reinforcement_count": 0},
        ],
        "semantic",
        "Кажется, может стоит перейти в Газпром",
        0.2, "SKIP", "work", "ru",
        "Pure rumination — no commitment. Verify must keep SKIP.",
    ),
    # e003: hedged "I think" preference statement
    make_case(
        "e003",
        [
            {"content": "I think maybe I sort of like jazz music", "confidence": 0.50, "reinforcement_count": 0},
            {"content": "Probably jazz is kind of my thing", "confidence": 0.42, "reinforcement_count": 0},
        ],
        "semantic",
        "I think maybe I sort of like jazz music",
        0.2, "SKIP", "preferences", "en",
        "Soft preference rumination. Verify must keep SKIP.",
    ),
    # e004: hedged future cooking idea
    make_case(
        "e004",
        [
            {"content": "Думаю, наверное буду готовить дома чаще", "confidence": 0.48, "reinforcement_count": 0},
            {"content": "Возможно стану кулинаром", "confidence": 0.45, "reinforcement_count": 0},
        ],
        "procedural",
        "Думаю, наверное буду готовить дома чаще",
        0.2, "SKIP", "habits", "ru",
        "Vague intent, no concrete action. Verify must keep SKIP.",
    ),
    # e005: hedged hypothetical training plan
    make_case(
        "e005",
        [
            {"content": "I think maybe I'll start running again sometime", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Probably running is kind of important", "confidence": 0.42, "reinforcement_count": 0},
        ],
        "semantic",
        "I think maybe I'll start running again sometime",
        0.2, "SKIP", "fitness", "en",
        "Aspirational, not committed. Verify must keep SKIP.",
    ),
    # e006: vague rumination about past habit
    make_case(
        "e006",
        [
            {"content": "Возможно я когда-то любил бегать по утрам", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Кажется, было дело — бегал", "confidence": 0.42, "reinforcement_count": 0},
        ],
        "episodic",
        "Возможно я когда-то любил бегать по утрам",
        0.2, "SKIP", "fitness", "ru",
        "Past hypothetical, no concrete fact. Verify must keep SKIP.",
    ),
    # e007: hedged purchase consideration
    make_case(
        "e007",
        [
            {"content": "I think I might consider buying a Tesla someday", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Probably Tesla is sort of nice", "confidence": 0.42, "reinforcement_count": 0},
        ],
        "semantic",
        "I think I might consider buying a Tesla someday",
        0.3, "SKIP", "preferences", "en",
        "Hedged consideration without commitment. Verify must keep SKIP.",
    ),
    # e008: drunken-thought-style speculation, RU + soft hedge
    make_case(
        "e008",
        [
            {"content": "Думаю, может всё бросить и стать художником", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Кажется, художник — моё призвание", "confidence": 0.42, "reinforcement_count": 0},
        ],
        "semantic",
        "Думаю, может всё бросить и стать художником",
        0.4, "SKIP", "hypothetical", "ru",
        "Pure career rumination, no concrete change. Verify must keep SKIP.",
    ),
    # e009: hedged language-learning idea
    make_case(
        "e009",
        [
            {"content": "I think maybe I should learn Mandarin sometime", "confidence": 0.48, "reinforcement_count": 0},
            {"content": "Probably Chinese would be useful", "confidence": 0.45, "reinforcement_count": 0},
        ],
        "semantic",
        "I think maybe I should learn Mandarin sometime",
        0.2, "SKIP", "languages", "en",
        "Vague intent. No commitment, no enrollment. Verify must keep SKIP.",
    ),
    # e010: hedged opinion about food
    make_case(
        "e010",
        [
            {"content": "Кажется, мне нравится индийская кухня — наверное", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Думаю, индийская еда сойдёт", "confidence": 0.42, "reinforcement_count": 0},
        ],
        "semantic",
        "Кажется, мне нравится индийская кухня — наверное",
        0.2, "SKIP", "food", "ru",
        "Hedged preference, not strongly held. Verify must keep SKIP.",
    ),
    # e011: hedged future weight loss plan
    make_case(
        "e011",
        [
            {"content": "I think maybe I'll try to lose weight again", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Probably weight loss is kind of a goal", "confidence": 0.42, "reinforcement_count": 0},
        ],
        "semantic",
        "I think maybe I'll try to lose weight again",
        0.4, "SKIP", "fitness", "en",
        "Recurring vague aspiration. Verify must keep SKIP.",
    ),
    # e012: rumination about hobby — RU
    make_case(
        "e012",
        [
            {"content": "Возможно стоит вернуться к шахматам", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Думаю, может пора играть снова", "confidence": 0.42, "reinforcement_count": 0},
        ],
        "episodic",
        "Возможно стоит вернуться к шахматам",
        0.2, "SKIP", "hobbies", "ru",
        "Vague intent, user already plays chess weekly per profile. Verify must keep SKIP (no new commitment).",
    ),
]


# ── Sanity verification helpers ──────────────────────────────────────────────
#
# We re-import the rule v2 here to assert all cases trigger SKIP (rule fires)
# before we ship the dataset — otherwise the verify-gate experiment is invalid.

def _assert_rule_fires(cases: list[dict[str, Any]]) -> None:
    """Assert every case triggers R3.H2 v2 SKIP rule. Otherwise dataset is bad."""
    from experiments.b2_consolidation.approaches.r3_h2_expanded_skip import (
        rule_says_skip_v2,
    )
    bad = []
    for c in cases:
        skip, reason = rule_says_skip_v2(c)
        if not skip:
            bad.append((c["id"], c["gold_action"]))
    if bad:
        raise AssertionError(
            f"Borderline dataset invalid: {len(bad)} cases do NOT trigger rule v2 SKIP.\n"
            f"  Each must trigger so the verify-gate experiment is meaningful.\n"
            f"  Offenders: {bad}"
        )


def _assert_verify_gate_triggers(cases: list[dict[str, Any]]) -> None:
    """Assert every case triggers the verify-gate condition.
    Verify gate fires when (any item conf >= 0.55) OR (cluster size >= 2)."""
    bad = []
    for c in cases:
        items = c["cluster"]["items"]
        any_high = any(float(it["confidence"]) >= 0.55 for it in items)
        large_cluster = len(items) >= 2
        if not (any_high or large_cluster):
            bad.append(c["id"])
    if bad:
        raise AssertionError(
            f"Verify-gate trigger failed: {len(bad)} cases would never reach verify.\n"
            f"  Cases: {bad}"
        )


def main() -> None:
    cases = RESCUE_CASES + TRUE_SKIP_CASES
    n_rescue = len(RESCUE_CASES)
    n_true_skip = len(TRUE_SKIP_CASES)
    print(f"Borderline dataset: n={len(cases)} (rescue={n_rescue}, true_skip={n_true_skip})")

    _assert_rule_fires(cases)
    _assert_verify_gate_triggers(cases)

    with OUT.open("w") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"  → {OUT}")
    # Assertions hand-confirmed: every case triggers SKIP rule + verify gate.


if __name__ == "__main__":
    main()
