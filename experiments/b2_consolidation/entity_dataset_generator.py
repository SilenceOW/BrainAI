"""Generate a 50-case entity-normalization mini-dataset for H7 (Phase-3 §4.2).

Each case has the shape:
    {
      "id": "e001",
      "content": "works at AlleCorp as CTO",
      "language": "ru|en",
      "category": "company|project|person|place|product|none",
      "gold_canonical": "allecorp"  # or null for category=none
      "gold_variants": ["AlleCorp", "Алле", "alles"]  # at least one variant if canonical != null
    }

Distribution targets (50 total):
  - 10 company   (RU + EN brand names, transliterations)
  - 10 project   (mix)
  - 10 person    (Russian + English first/last names)
  -  8 place     (cities, regions)
  -  6 product   (software, hardware)
  -  6 none      ("enjoys running" — no nameable entity)

Language: ~60% Russian content, ~40% English.

Run:
    uv run python -m experiments.b2_consolidation.entity_dataset_generator --target 50

Resumable: skips IDs already present in entity_dataset.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv(Path(__file__).parents[2] / ".env")
OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")
MODEL = "anthropic/claude-sonnet-4.5"
DIR = Path(__file__).parent
OUT = DIR / "entity_dataset.jsonl"

CATEGORY_TARGETS = {
    "company": 10,
    "project": 10,
    "person": 10,
    "place": 8,
    "product": 6,
    "none": 6,
}
LANG_RATIOS = {"ru": 0.60, "en": 0.40}
DEFAULT_CONCURRENCY = 5

GEN_PROMPT = """Produce ONE entity-extraction test case for an AI memory system.

CATEGORY: {category}
LANGUAGE: {language} ({language_full})

A "case" is a single short third-person fact about a user (the kind of fact a memory system would store after extraction). Your job: generate the fact AND the canonical entity + variants we want a normalizer to extract from it.

CATEGORY DEFINITIONS:
- company: the fact mentions a company / employer / startup. Canonical = lowercase company name.
- project: the fact mentions a named project, product line, or initiative.
- person: the fact mentions a named person (mentor, partner, client). Canonical = lowercase full name.
- place: the fact mentions a city, region, country, neighborhood.
- product: the fact mentions a specific tool, software, hardware product (e.g. "TypeScript", "iPhone 15").
- none: the fact contains NO nameable proper-noun entity. Examples: "enjoys morning runs", "любит готовить пасту". For category=none, gold_canonical MUST be null and gold_variants MUST be [].

VARIANTS (for non-none categories):
- 2-5 alternative surface forms of the same entity.
- Include declensions (Russian), transliterations (English<->Russian), abbreviations, common typos, casing variants.
- Examples for "Alles": ["AlleCorp", "Алле", "Алес", "alles", "AllesCorp"]

OUTPUT — strict JSON, no markdown fence, no preamble:
{{
  "content": "<short third-person phrase about the user, in {language_full}>",
  "category": "{category}",
  "gold_canonical": "<lowercase entity, OR null for category=none>",
  "gold_variants": ["<variant1>", "<variant2>", ...]
}}

Generate one diverse case now."""


@dataclass
class Slot:
    category: str
    language: str


def build_slots(target: int, seed: int) -> list[Slot]:
    """Allocate slots across categories × language proportionally.

    Total of CATEGORY_TARGETS may not equal target — we scale linearly.
    """
    rng = random.Random(seed)
    if target <= 0:
        return []
    scale = target / sum(CATEGORY_TARGETS.values())
    slots: list[Slot] = []

    def alloc(total: int, ratios: dict[str, float]) -> dict[str, int]:
        raw = {k: total * v for k, v in ratios.items()}
        floor = {k: int(v) for k, v in raw.items()}
        remaining = total - sum(floor.values())
        order = sorted(raw.items(), key=lambda kv: kv[1] - floor[kv[0]], reverse=True)
        for i in range(remaining):
            floor[order[i][0]] += 1
        return floor

    cat_counts: dict[str, int] = {}
    raw_cats = {k: v * scale for k, v in CATEGORY_TARGETS.items()}
    floor = {k: int(v) for k, v in raw_cats.items()}
    remaining = target - sum(floor.values())
    order = sorted(raw_cats.items(), key=lambda kv: kv[1] - floor[kv[0]], reverse=True)
    for i in range(remaining):
        floor[order[i][0]] += 1
    cat_counts = floor

    for cat, n in cat_counts.items():
        lang_counts = alloc(n, LANG_RATIOS)
        for lang, n_l in lang_counts.items():
            for _ in range(n_l):
                slots.append(Slot(category=cat, language=lang))
    rng.shuffle(slots)
    return slots


def load_existing_ids() -> set[str]:
    ids: set[str] = set()
    if not OUT.exists():
        return ids
    with OUT.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if "id" in d:
                    ids.add(d["id"])
            except Exception:
                pass
    return ids


def append_case(case: dict) -> None:
    with OUT.open("a") as f:
        f.write(json.dumps(case, ensure_ascii=False) + "\n")


_LANG_FULL = {"ru": "Russian", "en": "English"}


async def gen_one(slot: Slot, case_id: str, client: AsyncOpenAI) -> dict | None:
    prompt = GEN_PROMPT.format(
        category=slot.category,
        language=slot.language,
        language_full=_LANG_FULL.get(slot.language, slot.language),
    )
    try:
        resp = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
            max_tokens=600,
        )
    except Exception as e:
        print(f"!! API error for {case_id}: {e}", file=sys.stderr)
        return None

    raw = resp.choices[0].message.content or ""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        print(f"!! parse fail for {case_id}: {raw[:200]}", file=sys.stderr)
        return None
    try:
        case = json.loads(m.group(0))
    except Exception:
        last = m.group(0).rfind("}")
        if last > 0:
            try:
                case = json.loads(m.group(0)[: last + 1])
            except Exception:
                print(f"!! json error for {case_id}", file=sys.stderr)
                return None
        else:
            return None

    # Pin metadata so distribution stays accurate even if the LLM drifted.
    case["id"] = case_id
    case["language"] = slot.language
    case["category"] = slot.category
    # Force gold_canonical=None when category=none, defensive normalize.
    if slot.category == "none":
        case["gold_canonical"] = None
        case["gold_variants"] = []
    else:
        if case.get("gold_canonical") in ("null", "None", None, ""):
            # If LLM returned null for a non-none category, drop the case
            # (caller will see one fewer for that slot — harmless).
            return None
    return case


async def run(target: int, seed: int, concurrency: int) -> None:
    if not OPENROUTER_KEY:
        print("!! OPENROUTER_API_KEY missing in .env", file=sys.stderr)
        sys.exit(1)

    existing_ids = load_existing_ids()
    if existing_ids:
        print(f"Found {len(existing_ids)} existing IDs in {OUT}, will resume.")
    slots = build_slots(target, seed)
    print(f"Allocated {len(slots)} slots ({target} target).")
    by_cat: dict[str, int] = {}
    by_lang: dict[str, int] = {}
    for s in slots:
        by_cat[s.category] = by_cat.get(s.category, 0) + 1
        by_lang[s.language] = by_lang.get(s.language, 0) + 1
    print(f"  by category: {by_cat}")
    print(f"  by language: {by_lang}")

    todo: list[tuple[str, Slot]] = []
    for i, s in enumerate(slots, start=1):
        case_id = f"e{i:03d}"
        if case_id not in existing_ids:
            todo.append((case_id, s))
    if not todo:
        print("All cases present. Nothing to do.")
        return
    print(f"Generating {len(todo)} cases (concurrency={concurrency}) via {MODEL}...")

    client = AsyncOpenAI(
        api_key=OPENROUTER_KEY,
        base_url="https://openrouter.ai/api/v1",
        default_headers={"HTTP-Referer": "https://brainai.local", "X-Title": "BrainAI B2 Entity Experiment"},
    )

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    completed = 0
    failed = 0

    async def gated(case_id: str, slot: Slot) -> None:
        nonlocal completed, failed
        async with sem:
            case = await gen_one(slot, case_id, client)
            async with lock:
                if case is None:
                    failed += 1
                else:
                    append_case(case)
                    completed += 1
                if (completed + failed) % 10 == 0:
                    print(f"  ... {completed}/{len(todo)} ok, {failed} failed", file=sys.stderr)

    await asyncio.gather(*(gated(cid, slot) for cid, slot in todo))

    print("\n=== Entity dataset generation complete ===")
    print(f"Generated:  {completed}")
    print(f"Failed:     {failed}")
    print(f"Total file: {len(load_existing_ids())}")
    print(f"Output:     {OUT}")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate B2 entity normalization mini-dataset")
    p.add_argument("--target", type=int, default=50)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    args = p.parse_args()
    asyncio.run(run(args.target, args.seed, args.concurrency))


if __name__ == "__main__":
    main()
