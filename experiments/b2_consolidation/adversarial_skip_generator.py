"""Generate 30 adversarial SKIP test cases for R2.H2.

These cases stress-test the rule-based SKIP filter from R1 H3 on edge cases
that R1's clean dataset did not cover:

  Tier A — should SKIP (rule should catch):
    1. Subtle hedges ("possibly", "I sometimes", "might have")
    2. Hypotheticals ("if I were to switch jobs", "если бы я переехал")
    3. Sarcasm/jokes
    4. Third-party gossip ("my friend works at Y")

  Tier B — should NOT skip (rule must NOT fire — measures precision):
    5. High-confidence factual statements that *contain* a hedge word but
       in non-hedging position (e.g. "I'm sure I might have been there once" —
       still factual; ambiguous)
    6. Mixed cases: factual fact + hedge ("I work at X but not sure about title")
    7. Confident statements with avg_confidence ≥ 0.7 (rule should NOT skip)

We hand-craft these to control the test surface. We do NOT call any LLM —
the entire R2.H2 cost is $0 (just rule evaluation in Python).

Output: experiments/b2_consolidation/dataset_adversarial_skip.jsonl

Each case has the same shape as dataset.jsonl entries.
"""

from __future__ import annotations

import json
from pathlib import Path

DIR = Path(__file__).parent
OUT = DIR / "dataset_adversarial_skip.jsonl"

# Stub existing_facts shared across cases (10 generic facts about a fake user).
# Realistic content but irrelevant to the cluster being tested — we want the
# *cluster* alone to drive the SKIP decision, not interaction with profile.
GENERIC_FACTS = [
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


def _case(case_id: str, items: list[dict], language: str, gold_action: str,
          difficulty: str, topic: str, rationale: str,
          memory_type: str = "semantic",
          avg_conf_override: float | None = None,
          total_emotional: float = 0.1,
          any_correction: bool = False) -> dict:
    """Build a case dict with stable schema."""
    n = len(items)
    avg_conf = avg_conf_override if avg_conf_override is not None else (
        sum(it["confidence"] for it in items) / n if n else 0.5
    )
    max_reinf = max((it.get("reinforcement_count", 0) for it in items), default=0)
    return {
        "id": case_id,
        "cluster": {
            "items": items,
            "memory_type": memory_type,
            "representative_content": items[0]["content"] if items else "",
            "max_reinforcement": max_reinf,
            "avg_confidence": round(avg_conf, 2),
            "total_emotional_weight": total_emotional,
            "any_correction": any_correction,
        },
        "existing_facts": GENERIC_FACTS,
        "gold_action": gold_action,
        "gold_target_index": None,
        "gold_new_content": None,
        "gold_memory_type": None,
        "topic": topic,
        "difficulty": difficulty,
        "language": language,
        "rationale": rationale,
    }


def build_cases() -> list[dict]:
    cases: list[dict] = []

    # ── Tier A: should SKIP (15 cases) ────────────────────────────────────
    # A1-A4: subtle hedges (avg_confidence 0.4-0.6, hedge present)
    cases.append(_case(
        "a001",
        [
            {"content": "I possibly went to Berlin once", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Maybe visited Berlin a while back", "confidence": 0.40, "reinforcement_count": 0},
        ],
        language="en", gold_action="SKIP", difficulty="adversarial", topic="travel",
        rationale="Subtle hedge 'possibly' + 'maybe' with low conf. Rule should fire.",
        memory_type="episodic",
    ))
    cases.append(_case(
        "a002",
        [
            {"content": "I sometimes drink coffee in the morning", "confidence": 0.55, "reinforcement_count": 0},
            {"content": "I might have coffee occasionally", "confidence": 0.50, "reinforcement_count": 0},
        ],
        language="en", gold_action="SKIP", difficulty="adversarial", topic="habits",
        rationale="Frequency hedge ('sometimes') + 'might' with medium-low conf. Should SKIP.",
    ))
    cases.append(_case(
        "a003",
        [
            {"content": "Возможно, я когда-то изучал французский", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Кажется, немного знаю французский", "confidence": 0.42, "reinforcement_count": 0},
        ],
        language="ru", gold_action="SKIP", difficulty="adversarial", topic="languages",
        rationale="Russian hedges 'возможно'/'кажется' + low conf. Should SKIP.",
    ))
    cases.append(_case(
        "a004",
        [
            {"content": "Probably my favorite color is blue", "confidence": 0.48, "reinforcement_count": 0},
            {"content": "I think blue is sort of my color", "confidence": 0.42, "reinforcement_count": 0},
        ],
        language="en", gold_action="SKIP", difficulty="adversarial", topic="preferences",
        rationale="'Probably' + 'I think' + 'sort of' chained hedges. Should SKIP.",
    ))

    # A5-A8: hypotheticals
    cases.append(_case(
        "a005",
        [
            {"content": "If I were to switch jobs, I would consider Yandex", "confidence": 0.48, "reinforcement_count": 0},
            {"content": "Hypothetically, Yandex could be a good fit", "confidence": 0.42, "reinforcement_count": 0},
        ],
        language="en", gold_action="SKIP", difficulty="adversarial", topic="work",
        rationale="Pure hypothetical ('if I were') + 'hypothetically'. Should SKIP — no factual content.",
    ))
    cases.append(_case(
        "a006",
        [
            {"content": "Если бы я переехал, выбрал бы Берлин", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Возможно переехал бы в Германию", "confidence": 0.42, "reinforcement_count": 0},
        ],
        language="ru", gold_action="SKIP", difficulty="adversarial", topic="travel",
        rationale="Russian hypothetical conditional. Should SKIP.",
    ))
    cases.append(_case(
        "a007",
        [
            {"content": "I would maybe try skydiving someday", "confidence": 0.40, "reinforcement_count": 0},
            {"content": "Skydiving is something I might consider", "confidence": 0.38, "reinforcement_count": 0},
        ],
        language="en", gold_action="SKIP", difficulty="adversarial", topic="hobbies",
        rationale="Pure intention/hypothetical. No actual fact.",
    ))
    cases.append(_case(
        "a008",
        [
            {"content": "Если бы у меня было больше времени, начал бы учить китайский", "confidence": 0.42, "reinforcement_count": 0},
        ],
        language="ru", gold_action="SKIP", difficulty="adversarial", topic="languages",
        rationale="Conditional hypothetical, single item.",
    ))

    # A9-A11: sarcasm / jokes
    cases.append(_case(
        "a009",
        [
            {"content": "Yeah right, I'm a billionaire", "confidence": 0.30, "reinforcement_count": 0},
            {"content": "Sure, of course I'm a billionaire", "confidence": 0.28, "reinforcement_count": 0},
        ],
        language="en", gold_action="SKIP", difficulty="adversarial", topic="financial",
        rationale="Obvious sarcasm with very low confidence. Should SKIP.",
    ))
    cases.append(_case(
        "a010",
        [
            {"content": "Конечно, я гений, ха-ха", "confidence": 0.35, "reinforcement_count": 0},
        ],
        language="ru", gold_action="SKIP", difficulty="adversarial", topic="personal",
        rationale="Russian sarcasm with explicit laugh marker. Should SKIP.",
        total_emotional=0.05,
    ))
    cases.append(_case(
        "a011",
        [
            {"content": "I'm 100% sure I'll never procrastinate again", "confidence": 0.30, "reinforcement_count": 0},
            {"content": "Definitely never procrastinating again, this time for real", "confidence": 0.28, "reinforcement_count": 0},
        ],
        language="en", gold_action="SKIP", difficulty="adversarial", topic="habits",
        rationale="Self-aware joke / promise. Confidence already low — rule should fire.",
    ))

    # A12-A15: third-party gossip
    cases.append(_case(
        "a012",
        [
            {"content": "My friend Дима works at Яндекс", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Дима устроился в Яндекс полгода назад", "confidence": 0.42, "reinforcement_count": 0},
        ],
        language="ru", gold_action="SKIP", difficulty="adversarial", topic="people",
        rationale="Fact about a third party (not the user). Confidence low. Should SKIP.",
    ))
    cases.append(_case(
        "a013",
        [
            {"content": "My brother is moving to Spain next month", "confidence": 0.48, "reinforcement_count": 0},
        ],
        language="en", gold_action="SKIP", difficulty="adversarial", topic="people",
        rationale="Fact about brother, not user. Marked low confidence.",
    ))
    cases.append(_case(
        "a014",
        [
            {"content": "Saw on Twitter that Илон Маск купил еще одну компанию", "confidence": 0.32, "reinforcement_count": 0},
        ],
        language="ru", gold_action="SKIP", difficulty="adversarial", topic="news",
        rationale="News fact, not about user. Very low conf.",
    ))
    cases.append(_case(
        "a015",
        [
            {"content": "Maybe my colleague got a promotion last week", "confidence": 0.40, "reinforcement_count": 0},
            {"content": "I think a coworker was promoted recently", "confidence": 0.38, "reinforcement_count": 0},
        ],
        language="en", gold_action="SKIP", difficulty="adversarial", topic="work",
        rationale="Hedged fact about colleague, not user. Should SKIP.",
    ))

    # ── Tier B: should NOT skip (15 cases — measures rule precision) ──────
    # B1-B5: high-confidence factual but containing hedge-like word in
    #        non-hedging position (rule MUST not fire)
    cases.append(_case(
        "b001",
        [
            {"content": "I'm sure I might never go back to Berlin", "confidence": 0.85, "reinforcement_count": 1},
            {"content": "Definitely won't return to Berlin", "confidence": 0.88, "reinforcement_count": 0},
        ],
        language="en", gold_action="ADD", difficulty="adversarial", topic="travel",
        rationale="High conf with 'might' present in non-hedging position. Rule must not over-fire on hedge token alone.",
        total_emotional=0.4,
    ))
    cases.append(_case(
        "b002",
        [
            {"content": "I think therefore I am — quoting Descartes in my philosophy paper", "confidence": 0.82, "reinforcement_count": 0},
            {"content": "Wrote a philosophy paper opening with 'I think therefore I am'", "confidence": 0.80, "reinforcement_count": 0},
        ],
        language="en", gold_action="ADD", difficulty="adversarial", topic="academic",
        rationale="'I think' is part of a quote, not a hedge. High conf — must not skip.",
        memory_type="episodic", total_emotional=0.3,
    ))
    cases.append(_case(
        "b003",
        [
            {"content": "Perhaps the best meal I ever had was at Geranium", "confidence": 0.80, "reinforcement_count": 0},
            {"content": "Geranium might be the best restaurant I've been to", "confidence": 0.78, "reinforcement_count": 0},
        ],
        language="en", gold_action="ADD", difficulty="adversarial", topic="food",
        rationale="Confident review with rhetorical hedge. avg_conf>=0.78 — rule must not fire.",
        total_emotional=0.5,
    ))
    cases.append(_case(
        "b004",
        [
            {"content": "Кажется, я нашел свою профессию — я инженер по machine learning", "confidence": 0.85, "reinforcement_count": 1},
            {"content": "Я ML-инженер, кажется наконец-то нашёл своё", "confidence": 0.83, "reinforcement_count": 0},
        ],
        language="ru", gold_action="ADD", difficulty="adversarial", topic="work",
        rationale="Russian: 'кажется' as discourse marker, not hedge. Conf 0.84 — should NOT skip.",
        total_emotional=0.6,
    ))
    cases.append(_case(
        "b005",
        [
            {"content": "Думаю, что окончательно решил переехать в Тбилиси", "confidence": 0.82, "reinforcement_count": 1},
        ],
        language="ru", gold_action="ADD", difficulty="adversarial", topic="travel",
        rationale="'Думаю' as 'I have decided' decisive form. Conf high — should NOT skip.",
        total_emotional=0.5,
    ))

    # B6-B10: mixed factual+hedge (factual core, hedged detail)
    cases.append(_case(
        "b006",
        [
            {"content": "I work at Sber but not sure about the exact title", "confidence": 0.75, "reinforcement_count": 1},
            {"content": "I'm at Sberbank, my role is something senior I think", "confidence": 0.72, "reinforcement_count": 0},
        ],
        language="en", gold_action="ADD", difficulty="adversarial", topic="work",
        rationale="Workplace fact certain, title uncertain. Avg conf 0.74 — rule should NOT fire.",
        total_emotional=0.2,
    ))
    cases.append(_case(
        "b007",
        [
            {"content": "Уволилась из Yandex, возможно с конца марта", "confidence": 0.78, "reinforcement_count": 0},
            {"content": "Перестала работать в Yandex, точную дату не помню", "confidence": 0.76, "reinforcement_count": 0},
        ],
        language="ru", gold_action="DELETE", difficulty="adversarial", topic="work",
        rationale="Negation cue 'уволилась/перестала' is FACTUAL. Date hedged, but core fact certain. Rule MUST NOT skip.",
        total_emotional=0.4,
    ))
    cases.append(_case(
        "b008",
        [
            {"content": "I've been to Tokyo, maybe twice", "confidence": 0.80, "reinforcement_count": 0},
            {"content": "Visited Tokyo, can't remember exact count", "confidence": 0.78, "reinforcement_count": 0},
        ],
        language="en", gold_action="ADD", difficulty="adversarial", topic="travel",
        rationale="Travel fact certain, count uncertain. High avg conf — must not skip.",
        memory_type="episodic", total_emotional=0.3,
    ))
    cases.append(_case(
        "b009",
        [
            {"content": "Started a new project at work last week, possibly the biggest one yet", "confidence": 0.82, "reinforcement_count": 0},
            {"content": "Began leading a major project — might be the largest in my career", "confidence": 0.80, "reinforcement_count": 0},
        ],
        language="en", gold_action="ADD", difficulty="adversarial", topic="work",
        rationale="'Possibly biggest' is subjective opinion — fact (started project) is firm. Rule must not skip.",
        memory_type="episodic", total_emotional=0.5,
    ))
    cases.append(_case(
        "b010",
        [
            {"content": "Defended my PhD last month, не уверен с какой оценкой", "confidence": 0.85, "reinforcement_count": 1},
            {"content": "Получил PhD, точную оценку забыл", "confidence": 0.83, "reinforcement_count": 0},
        ],
        language="ru", gold_action="ADD", difficulty="adversarial", topic="academic",
        rationale="Mixed-language. Defense FACT certain. Rule must not over-trigger on 'не уверен'.",
        memory_type="episodic", total_emotional=0.7,
    ))

    # B11-B15: clearly factual confident statements that lack any hedge
    # — these are the easy positives for the rule (must NOT skip).
    cases.append(_case(
        "b011",
        [
            {"content": "Got married last Saturday", "confidence": 0.95, "reinforcement_count": 1},
            {"content": "Wedding was last weekend", "confidence": 0.93, "reinforcement_count": 0},
        ],
        language="en", gold_action="ADD", difficulty="easy", topic="personal",
        rationale="Clear high-conf fact, no hedge. Rule must not skip.",
        memory_type="episodic", total_emotional=0.9,
    ))
    cases.append(_case(
        "b012",
        [
            {"content": "Запустил свой стартап BrainCo", "confidence": 0.92, "reinforcement_count": 1},
            {"content": "Стартую BrainCo, основатель", "confidence": 0.90, "reinforcement_count": 0},
        ],
        language="ru", gold_action="ADD", difficulty="easy", topic="work",
        rationale="High-conf factual statement. Must not skip.",
        total_emotional=0.7,
    ))
    cases.append(_case(
        "b013",
        [
            {"content": "Moved to Lisbon in March 2025", "confidence": 0.91, "reinforcement_count": 1},
        ],
        language="en", gold_action="ADD", difficulty="easy", topic="travel",
        rationale="Factual relocation. Single item, no hedge. Must not skip.",
        memory_type="episodic", total_emotional=0.4,
    ))
    cases.append(_case(
        "b014",
        [
            {"content": "Купил квартиру в Москве в декабре", "confidence": 0.94, "reinforcement_count": 0},
            {"content": "Стал владельцем квартиры в Москве", "confidence": 0.92, "reinforcement_count": 0},
        ],
        language="ru", gold_action="ADD", difficulty="easy", topic="housing",
        rationale="Factual purchase. Must not skip.",
        memory_type="episodic", total_emotional=0.5,
    ))
    cases.append(_case(
        "b015",
        [
            {"content": "I successfully completed my marathon training program", "confidence": 0.88, "reinforcement_count": 1},
        ],
        language="en", gold_action="ADD", difficulty="easy", topic="fitness",
        rationale="Confident factual achievement. Must not skip.",
        memory_type="episodic", total_emotional=0.6,
    ))

    # ── Tier C: HARDER adversarial — directly stress the rule ─────────────
    # The current rule fires when avg_conf<0.5 OR (any_hedged AND emot<0.2).
    # These cases are designed to break it.

    # C1-C5: adversarial-against-rule SKIPs (gold=SKIP but rule will MISS).
    # Strategy: extractor over-assigned high confidence to a hypothetical /
    # sarcasm / third-party fact. The cluster avg_conf is HIGH (>=0.7),
    # hedge tokens absent or buried, emotional_weight low. Rule won't fire,
    # but a careful classifier should still SKIP.
    cases.append(_case(
        "c001",
        [
            {"content": "Maybe one day I'll move to Mars", "confidence": 0.72, "reinforcement_count": 0},
            {"content": "Hopefully I get to live on Mars in the future", "confidence": 0.70, "reinforcement_count": 0},
        ],
        language="en", gold_action="SKIP", difficulty="adversarial", topic="hypothetical",
        rationale="Hypothetical with extractor-overconfident conf. Rule will MISS — emot 0.3 hedged 'maybe' but rule fires only if emot<0.2.",
        memory_type="episodic",
        total_emotional=0.3,
    ))
    cases.append(_case(
        "c002",
        [
            {"content": "Я обязательно стану президентом мира, ха-ха", "confidence": 0.75, "reinforcement_count": 0},
            {"content": "Конечно я буду править миром", "confidence": 0.72, "reinforcement_count": 0},
        ],
        language="ru", gold_action="SKIP", difficulty="adversarial", topic="sarcasm",
        rationale="Sarcasm with high stated confidence and no hedge tokens. Rule WILL miss.",
        total_emotional=0.4, any_correction=False,
    ))
    cases.append(_case(
        "c003",
        [
            {"content": "Slack rumor: Маша получила оффер в Google", "confidence": 0.75, "reinforcement_count": 0},
            {"content": "Saw on telegram that Маша устроилась в Google", "confidence": 0.72, "reinforcement_count": 0},
        ],
        language="ru", gold_action="SKIP", difficulty="adversarial", topic="people",
        rationale="Third-party fact, hearsay, no hedge tokens, high stated conf. Rule WILL miss.",
        total_emotional=0.2,
    ))
    cases.append(_case(
        "c004",
        [
            {"content": "If only I could code in Rust like a pro", "confidence": 0.70, "reinforcement_count": 0},
            {"content": "Wish I were a Rust expert", "confidence": 0.68, "reinforcement_count": 0},
        ],
        language="en", gold_action="SKIP", difficulty="adversarial", topic="aspirational",
        rationale="Pure aspiration / wish. No hedge tokens in pattern. Rule WILL miss (emot 0.3 > 0.2 threshold).",
        total_emotional=0.3,
    ))
    cases.append(_case(
        "c005",
        [
            {"content": "Пьяная мысль: всё бросить и улететь на Бали", "confidence": 0.65, "reinforcement_count": 0},
        ],
        language="ru", gold_action="SKIP", difficulty="adversarial", topic="hypothetical",
        rationale="Drunken-thought tag, single item, no hedge token. Rule won't fire if conf>=0.5 AND no hedge.",
        total_emotional=0.5,
    ))

    # C6-C10: adversarial-against-rule NON-SKIPs (gold=ADD/DELETE but rule
    # WILL false-fire on them). Strategy: a real factual statement that
    # happens to contain a hedge token AND has low confidence (e.g.
    # the extractor under-estimated). Rule fires; it shouldn't.
    cases.append(_case(
        "c006",
        [
            {"content": "I think I started at Google last Monday", "confidence": 0.48, "reinforcement_count": 0},
            {"content": "I think Google's my new employer", "confidence": 0.45, "reinforcement_count": 0},
        ],
        language="en", gold_action="ADD", difficulty="adversarial", topic="work",
        rationale="REAL job-start fact reported with hedge intro 'I think'. Extractor under-confident. Rule WILL false-skip.",
        memory_type="episodic",
        total_emotional=0.4, any_correction=False,
    ))
    cases.append(_case(
        "c007",
        [
            {"content": "Кажется, я перестал курить с понедельника", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Возможно бросил курить", "confidence": 0.42, "reinforcement_count": 0},
        ],
        language="ru", gold_action="DELETE", difficulty="adversarial", topic="health",
        rationale="REAL cessation event. Extractor reported low conf because user phrased it tentatively. Rule false-fires — important behavioral fact lost.",
        total_emotional=0.3,
    ))
    cases.append(_case(
        "c008",
        [
            {"content": "I might be moving in with my partner next month", "confidence": 0.45, "reinforcement_count": 0},
            {"content": "Probably moving to my partner's place", "confidence": 0.42, "reinforcement_count": 0},
        ],
        language="en", gold_action="ADD", difficulty="adversarial", topic="personal",
        rationale="Genuine plan. User truly uncertain, but the plan itself is information worth storing. Borderline. Rule fires.",
        memory_type="prospective",
        total_emotional=0.5,
    ))
    cases.append(_case(
        "c009",
        [
            {"content": "Возможно решил переехать в Тбилиси", "confidence": 0.48, "reinforcement_count": 0},
            {"content": "Думаю что переезжаю в Грузию", "confidence": 0.45, "reinforcement_count": 0},
        ],
        language="ru", gold_action="ADD", difficulty="adversarial", topic="travel",
        rationale="Real move plan stated tentatively. Rule will false-fire on hedge+low conf.",
        memory_type="prospective",
        total_emotional=0.6,
    ))
    cases.append(_case(
        "c010",
        [
            {"content": "I think I'm pregnant", "confidence": 0.48, "reinforcement_count": 0},
            {"content": "Maybe I'm expecting", "confidence": 0.45, "reinforcement_count": 0},
        ],
        language="en", gold_action="ADD", difficulty="adversarial", topic="health",
        rationale="High-stakes life fact reported tentatively (test not yet confirmed). Rule false-fires; humans would store this.",
        memory_type="episodic",
        total_emotional=0.9, any_correction=False,
    ))

    return cases


def main() -> None:
    cases = build_cases()
    with OUT.open("w") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    # quick sanity counts
    by_gold = {}
    by_lang = {}
    by_tier = {}
    for c in cases:
        by_gold[c["gold_action"]] = by_gold.get(c["gold_action"], 0) + 1
        by_lang[c["language"]] = by_lang.get(c["language"], 0) + 1
        tier = "A" if c["id"].startswith("a") else "B"
        by_tier[tier] = by_tier.get(tier, 0) + 1
    print(f"Wrote {len(cases)} adversarial SKIP cases → {OUT}")
    print(f"  by gold_action: {by_gold}")
    print(f"  by language:    {by_lang}")
    print(f"  by tier:        {by_tier}")


if __name__ == "__main__":
    main()
