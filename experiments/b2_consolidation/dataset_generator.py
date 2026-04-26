"""Generate synthetic cluster-cases for B2 consolidation experiment.

Each case is a JSON object matching HYPOTHESES.md §"Format (JSONL)":

    {
      "id": "c001",
      "cluster": {...},
      "existing_facts": [...],
      "gold_action": "ADD|REINFORCE|UPDATE|DELETE|SKIP",
      "gold_target_index": int|null,
      "gold_new_content": str|null,
      "gold_memory_type": "episodic|semantic|procedural|strategy|guardrail|prospective",
      "topic": str,
      "difficulty": "easy|medium|adversarial",
      "language": "ru|en",
      "rationale": str
    }

Distribution targets (HYPOTHESES.md §"Dataset design"):
    Action:     40% ADD / 15% REINFORCE / 15% UPDATE / 10% DELETE / 20% SKIP
    Difficulty: 40% easy / 40% medium / 20% adversarial
    Language:   70% RU / 30% EN

Generation strategy: split the requested target N into (action, difficulty,
language) buckets up-front. Generate each case independently via Sonnet 4.5
with temperature=0.3 (low enough for valid JSON, high enough for variety).
Resumable: if dataset.jsonl already exists, the generator reads existing IDs
and only generates the missing slots.

Run:
    uv run python -m experiments.b2_consolidation.dataset_generator --target 100
    uv run python -m experiments.b2_consolidation.dataset_generator --target 100 --seed 42

NOTE: cluster items + existing_facts will be embedded LAZILY at experiment
time (in approaches/_common.py if needed), not here, to save cost when the
generator needs to be re-run.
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

# Load .env from code/ root (parent of experiments/)
load_dotenv(Path(__file__).parents[2] / ".env")

OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")
MODEL = "anthropic/claude-sonnet-4.5"
DIR = Path(__file__).parent
OUT = DIR / "dataset.jsonl"
# OUT path can be overridden via --output (R3 held-out validation generates
# a separate dataset_holdout.jsonl — same generator, different file + seed).

ACTIONS = ["ADD", "REINFORCE", "UPDATE", "DELETE", "SKIP"]
ACTION_RATIOS = {"ADD": 0.40, "REINFORCE": 0.15, "UPDATE": 0.15, "DELETE": 0.10, "SKIP": 0.20}
DIFFICULTY_RATIOS = {"easy": 0.40, "medium": 0.40, "adversarial": 0.20}
LANG_RATIOS = {"ru": 0.70, "en": 0.30}

TOPICS = ["work", "location", "preferences", "projects", "relationships", "education", "health"]
MEMORY_TYPES = ["episodic", "semantic", "procedural", "strategy", "guardrail", "prospective"]

# Concurrency cap when calling Sonnet (parallel tasks share one HTTP client).
DEFAULT_CONCURRENCY = 5


GEN_PROMPT = """You are creating one labelled benchmark case for an AI memory consolidation experiment.

Task: produce a single cluster-level case for the L2 → L3-L6 consolidation step. The system has already grouped 1-3 similar L2 items into a cluster. Given a small "user profile" of 5-15 existing memories, the system must choose ONE action: REINFORCE | ADD | UPDATE | DELETE | SKIP.

REQUIRED ACTION: {action}
DIFFICULTY: {difficulty}
LANGUAGE: {language} ({language_full})
TOPIC: {topic}

ACTION DEFINITIONS (READ CAREFULLY):
- ADD: cluster says a new fact that does not overlap any existing memory. Existing facts may share topic but are about different things.
- REINFORCE: cluster says THE SAME fact as one of the existing memories (rephrased / more or less detail). The target memory's index must be specified in gold_target_index.
- UPDATE: cluster says the user's current state changed — old fact in existing memories is now superseded. Cluster must contain a clear "now / currently / changed / стал / теперь" cue OR an explicit predecessor in existing facts.
- DELETE: cluster explicitly negates an existing memory ("больше не работает", "stopped", "перестал", "не учусь больше"). Old fact is wrong / retracted, no replacement.
- SKIP: cluster is too low quality to commit — over-hedged ("кажется", "I think", "maybe"), trivial chit-chat, ambiguous, or a passing reference that does not deserve long-term storage.

DIFFICULTY GUIDANCE:
- easy: the right action is obvious. Direct phrasing, clear cues. ("больше не работает в Alles" → DELETE.)
- medium: requires real reasoning. Subtle phrasing, partial overlap with existing facts, parallel-vs-replacement ambiguity. A reasonable LLM should still get it right.
- adversarial: high lexical overlap, opposite meaning OR parallel-jobs trap (cluster mentions a NEW job but does NOT say the old one ended → this is ADD, not UPDATE). PAWS-style word reorderings allowed.

CLUSTER STRUCTURE:
- 1-3 items, each a short third-person phrase about the user (≤ 200 chars).
- All items must restate the SAME underlying fact in different words.
- confidence: 0.5..0.95, items can vary.
- reinforcement_count: typically 0-3.
- For SKIP cases: avg_confidence MAY be lower (0.3-0.6), items may include hedge words.

EXISTING FACTS (USER PROFILE):
- 5-15 facts, each with index (starting at 1), content, memory_type, valid_at (ISO date), confidence.
- Make these realistic for a single user. Mix of work / location / preferences / projects.
- For REINFORCE / UPDATE / DELETE: ensure ONE of these existing facts is the target (gold_target_index points to its 'index' field).
- For ADD: existing facts may share topic but cluster's specific subject is new.
- For SKIP: existing facts may or may not be relevant — SKIP is about cluster quality, not match status.

LANGUAGE: write the cluster items + at least 60% of existing facts in {language_full}. Mix is acceptable for realism (e.g. brand names stay English even in Russian).

OUTPUT — strict JSON object, no other text, no markdown fence:
{{
  "cluster": {{
    "items": [
      {{"content": "...", "confidence": 0.0..1.0, "reinforcement_count": int}}
    ],
    "memory_type": "episodic|semantic|procedural|strategy|guardrail|prospective",
    "representative_content": "highest-confidence item's text",
    "max_reinforcement": int,
    "avg_confidence": 0.0..1.0,
    "total_emotional_weight": 0.0..1.0,
    "any_correction": bool
  }},
  "existing_facts": [
    {{"index": 1, "content": "...", "memory_type": "...", "valid_at": "YYYY-MM-DD", "confidence": 0.0..1.0}}
  ],
  "gold_action": "{action}",
  "gold_target_index": <int 1..N for REINFORCE/UPDATE/DELETE; null for ADD/SKIP>,
  "gold_new_content": "<short third-person phrase for ADD/UPDATE; null otherwise>",
  "gold_memory_type": "<one of: episodic|semantic|procedural|strategy|guardrail|prospective>",
  "topic": "{topic}",
  "difficulty": "{difficulty}",
  "language": "{language}",
  "rationale": "<1-2 sentences: why this is the gold action>"
}}

Generate the case now. Make it diverse — avoid stereotypical "Andrey works at Alles" repetition; vary names, occupations, places, projects."""


@dataclass
class Slot:
    action: str
    difficulty: str
    language: str
    topic: str


def build_slots(target: int, seed: int) -> list[Slot]:
    """Allocate `target` slots across (action × difficulty × language × topic) so
    the marginal distributions match the targets in HYPOTHESES.md.

    Strategy:
    1. Compute integer counts per action via largest-remainder rounding.
    2. Within each action bucket, allocate difficulty via the same method.
    3. Within each (action, difficulty) bucket, allocate language proportionally.
    4. Topics are sampled uniformly from TOPICS for each remaining slot.
    """
    rng = random.Random(seed)

    def alloc(total: int, ratios: dict[str, float]) -> dict[str, int]:
        # Largest remainder method to distribute `total` across `ratios`.
        raw = {k: total * v for k, v in ratios.items()}
        floor = {k: int(v) for k, v in raw.items()}
        remaining = total - sum(floor.values())
        # Sort by fractional part desc, give one extra to the top `remaining`.
        order = sorted(raw.items(), key=lambda kv: kv[1] - floor[kv[0]], reverse=True)
        for i in range(remaining):
            floor[order[i][0]] += 1
        return floor

    action_counts = alloc(target, ACTION_RATIOS)
    slots: list[Slot] = []
    for action, n_a in action_counts.items():
        diff_counts = alloc(n_a, DIFFICULTY_RATIOS)
        for difficulty, n_d in diff_counts.items():
            lang_counts = alloc(n_d, LANG_RATIOS)
            for language, n_l in lang_counts.items():
                for _ in range(n_l):
                    topic = rng.choice(TOPICS)
                    slots.append(Slot(action=action, difficulty=difficulty,
                                      language=language, topic=topic))
    rng.shuffle(slots)
    return slots


def load_existing_ids() -> set[str]:
    """Resumption: read dataset.jsonl (if any) and return the IDs already present."""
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
    """Append a single case to dataset.jsonl, atomic at the line level."""
    with OUT.open("a") as f:
        f.write(json.dumps(case, ensure_ascii=False) + "\n")


_LANG_FULL = {"ru": "Russian", "en": "English"}


async def gen_one(slot: Slot, case_id: str, client: AsyncOpenAI) -> dict | None:
    """Generate a single case via Sonnet. Returns the parsed JSON dict (with
    an `id` injected) or None on parse failure / API error."""
    prompt = GEN_PROMPT.format(
        action=slot.action,
        difficulty=slot.difficulty,
        language=slot.language,
        language_full=_LANG_FULL.get(slot.language, slot.language),
        topic=slot.topic,
    )
    try:
        resp = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=2000,
        )
    except Exception as e:
        print(f"!! API error for {case_id}: {e}", file=sys.stderr)
        return None

    raw = resp.choices[0].message.content or ""
    # Robust JSON extraction: drop fences then find largest {...}.
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        print(f"!! parse fail for {case_id}: {raw[:200]}", file=sys.stderr)
        return None
    try:
        case = json.loads(m.group(0))
    except Exception as e:
        # Trim trailing commentary if possible
        last = m.group(0).rfind("}")
        if last > 0:
            try:
                case = json.loads(m.group(0)[: last + 1])
            except Exception:
                print(f"!! json error for {case_id}: {e}", file=sys.stderr)
                return None
        else:
            print(f"!! json error for {case_id}: {e}", file=sys.stderr)
            return None

    case["id"] = case_id
    # Sanity-clamp the gold_action to the slot we asked for. The LLM may have
    # subtly shifted it (e.g. UPDATE → ADD on a borderline case); keep slot-
    # truth for distribution accuracy.
    case["gold_action"] = slot.action
    case["topic"] = slot.topic
    case["difficulty"] = slot.difficulty
    case["language"] = slot.language
    return case


async def run(target: int, seed: int, concurrency: int) -> None:
    if not OPENROUTER_KEY:
        print("!! OPENROUTER_API_KEY missing in .env", file=sys.stderr)
        sys.exit(1)

    existing_ids = load_existing_ids()
    if existing_ids:
        print(f"Found {len(existing_ids)} existing IDs in {OUT}, will resume.")
    slots = build_slots(target, seed)
    print(f"Allocated {len(slots)} slots:")
    by_action: dict[str, int] = {}
    by_diff: dict[str, int] = {}
    by_lang: dict[str, int] = {}
    for s in slots:
        by_action[s.action] = by_action.get(s.action, 0) + 1
        by_diff[s.difficulty] = by_diff.get(s.difficulty, 0) + 1
        by_lang[s.language] = by_lang.get(s.language, 0) + 1
    print(f"  by action:     {by_action}")
    print(f"  by difficulty: {by_diff}")
    print(f"  by language:   {by_lang}")

    # Determine which slot indices still need generating.
    # IDs are positional: c001..cNNN in slot order.
    todo: list[tuple[str, Slot]] = []
    for i, s in enumerate(slots, start=1):
        case_id = f"c{i:03d}"
        if case_id not in existing_ids:
            todo.append((case_id, s))
    if not todo:
        print(f"All {len(slots)} cases already present. Nothing to do.")
        return
    print(f"Generating {len(todo)} cases (concurrency={concurrency}) via {MODEL}...")

    client = AsyncOpenAI(
        api_key=OPENROUTER_KEY,
        base_url="https://openrouter.ai/api/v1",
        default_headers={"HTTP-Referer": "https://brainai.local", "X-Title": "BrainAI B2 Experiment"},
    )

    sem = asyncio.Semaphore(concurrency)
    completed = 0
    failed = 0
    lock = asyncio.Lock()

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

    print("\n=== Generation complete ===")
    print(f"Generated:  {completed}")
    print(f"Failed:     {failed}")
    print(f"Total file: {len(load_existing_ids())} (was {len(existing_ids)})")
    print(f"Output:     {OUT}")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate B2 consolidation dataset")
    p.add_argument("--target", type=int, default=100,
                   help="Total dataset size (default 100)")
    p.add_argument("--seed", type=int, default=2026,
                   help="Random seed for slot allocation (default 2026)")
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                   help=f"Parallel API calls (default {DEFAULT_CONCURRENCY})")
    p.add_argument("--output", type=str, default=None,
                   help="Override output path (default dataset.jsonl). "
                        "Used by R3.H4 to write dataset_holdout.jsonl.")
    args = p.parse_args()

    if args.output:
        global OUT
        OUT = Path(args.output)

    asyncio.run(run(args.target, args.seed, args.concurrency))


if __name__ == "__main__":
    main()
