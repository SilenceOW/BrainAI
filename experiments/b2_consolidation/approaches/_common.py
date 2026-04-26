"""Shared helpers for B2 consolidation approaches.

Contains:
- The exact 5-action and 4-action consolidation prompt templates from the
  Phase 3 spec (`docs/superpowers/specs/2026-04-26-brainai-v02-phase3-consolidator-design.md`).
- The entity normalizer prompt (also verbatim from Phase 3 §4.2).
- Block builders for `existing_facts_block` / `candidates_block`.
- A robust JSON parser that survives markdown fences and trailing commentary.
- Per-1M-token pricing constants for cost computation.
- A thin wrapper around `OpenRouterAdapter.chat_completion` that returns
  `(content, cost_usd, in_tok, out_tok, latency_ms)`.

Hedge regex used by H3 is also defined here so the approach module + tests
share the same source of truth.

NOTE: this module avoids any LLM calls at import time. The harness runs LLM
calls only after dataset.jsonl is loaded.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from brainai_core.adapters.openrouter import OpenRouterAdapter

# ── Pricing (USD per 1M tokens) — verified 2026-04-26 from OpenRouter ─────────

PRICING: dict[str, dict[str, float]] = {
    "anthropic/claude-sonnet-4.5":      {"input": 3.00,  "output": 15.00},
    "anthropic/claude-haiku-4.5":       {"input": 0.80,  "output": 4.00},
    "deepseek/deepseek-chat":           {"input": 0.27,  "output": 1.10},
    "openai/text-embedding-3-small":    {"input": 0.02,  "output": 0.0},
}

# Default models used by approaches
SONNET_MODEL = "anthropic/claude-sonnet-4.5"
HAIKU_MODEL = "anthropic/claude-haiku-4.5"
DEEPSEEK_MODEL = "deepseek/deepseek-chat"


# ── Phase-3 5-action prompt (verbatim from spec §6) ───────────────────────────
#
# Placeholders match the spec: {n}, {existing_facts_block}, {m}, {candidates_block},
# {representative_content}, {cluster_memory_type}, {avg_confidence:.2f},
# {max_reinforcement}, {total_emotional_weight:.2f}, {any_correction}.
#
# Caller MUST escape any literal "{" / "}" elsewhere — here we only have format
# placeholders inside the schema-output JSON example, which we escape with {{ }}.

PHASE3_5ACTION_PROMPT_TEMPLATE = """You are consolidating chat-extracted memory candidates into long-term memory for a user. Decide ONE action for the entire candidate cluster.

USER PROFILE — top {n} existing memories about this user that may be relevant (numbered):
{existing_facts_block}

CANDIDATE CLUSTER — {m} similar L2 items extracted from recent chat (the cluster is one fact rephrased multiple times):
{candidates_block}

CLUSTER STATS:
  representative_text: {representative_content}
  memory_type:         {cluster_memory_type}
  avg_confidence:      {avg_confidence:.2f}
  max_reinforcement:   {max_reinforcement}
  total_emotional:     {total_emotional_weight:.2f}
  any_correction:      {any_correction}

For this cluster, decide ONE of these actions:
  REINFORCE - same fact as existing memory #N (confirms an already-known fact)
  ADD       - new fact that does not overlap any existing memory
  UPDATE    - supersedes existing memory #N (the old fact stops being true; new fact takes its place)
  DELETE    - cancels existing memory #N (the old fact was wrong or was retracted, no replacement)
  SKIP      - too low quality / hedged / not worth long-term storage

RULES (READ CAREFULLY):
  1. People can have parallel jobs, projects, hobbies, relationships - do NOT use UPDATE just because the cluster mentions a different one. Only UPDATE if the cluster explicitly says the old one ended ("уволился", "left", "stopped", "больше не").
  2. Temporal cues - "now", "currently", "started", "стал", "теперь" - typically signal UPDATE *if* a clear predecessor exists in USER PROFILE.
  3. Negation cues - "больше не", "перестал", "stopped", "не работаю" - typically signal DELETE.
  4. Hedged statements - "I think", "maybe", "might", "наверное" - should usually be SKIP.
  5. If REINFORCE: target #N must be the closest semantic match in USER PROFILE. If no good match exists, prefer ADD over a low-confidence REINFORCE.
  6. If ADD: do NOT include any reference to existing facts in new_content. New_content must be a single self-contained third-person phrase about the user.
  7. The cluster's memory_type is {cluster_memory_type} - but you may override in your output if the candidates clearly fit a different type.

Output ONLY this JSON object (no preamble, no markdown fence):
{{
  "action": "REINFORCE|ADD|UPDATE|DELETE|SKIP",
  "target_index": <integer 1..{n} for REINFORCE/UPDATE/DELETE; null for ADD/SKIP>,
  "new_content": "<short third-person phrase, <= 200 chars; null for REINFORCE/DELETE/SKIP>",
  "memory_type": "<episodic|semantic|procedural|strategy|guardrail|prospective; null for REINFORCE/DELETE/SKIP>",
  "reasoning": "<1 short sentence>"
}}"""


# ── Phase-3 4-action variant (drops SKIP — used by H3) ────────────────────────
#
# Same structure as the 5-action prompt but with SKIP removed and a note that
# the rule-based pre-filter has already filtered low-quality clusters.

PHASE3_4ACTION_PROMPT_TEMPLATE = """You are consolidating chat-extracted memory candidates into long-term memory for a user. Decide ONE action for the entire candidate cluster.

This cluster has already been verified by a rule-based pre-filter as worth storing (confidence high enough, not over-hedged). You only need to choose AMONG REINFORCE / ADD / UPDATE / DELETE.

USER PROFILE — top {n} existing memories about this user that may be relevant (numbered):
{existing_facts_block}

CANDIDATE CLUSTER — {m} similar L2 items extracted from recent chat (the cluster is one fact rephrased multiple times):
{candidates_block}

CLUSTER STATS:
  representative_text: {representative_content}
  memory_type:         {cluster_memory_type}
  avg_confidence:      {avg_confidence:.2f}
  max_reinforcement:   {max_reinforcement}
  total_emotional:     {total_emotional_weight:.2f}
  any_correction:      {any_correction}

For this cluster, decide ONE of these actions:
  REINFORCE - same fact as existing memory #N (confirms an already-known fact)
  ADD       - new fact that does not overlap any existing memory
  UPDATE    - supersedes existing memory #N (the old fact stops being true; new fact takes its place)
  DELETE    - cancels existing memory #N (the old fact was wrong or was retracted, no replacement)

RULES (READ CAREFULLY):
  1. People can have parallel jobs, projects, hobbies, relationships - do NOT use UPDATE just because the cluster mentions a different one. Only UPDATE if the cluster explicitly says the old one ended ("уволился", "left", "stopped", "больше не").
  2. Temporal cues - "now", "currently", "started", "стал", "теперь" - typically signal UPDATE *if* a clear predecessor exists in USER PROFILE.
  3. Negation cues - "больше не", "перестал", "stopped", "не работаю" - typically signal DELETE.
  4. If REINFORCE: target #N must be the closest semantic match in USER PROFILE. If no good match exists, prefer ADD over a low-confidence REINFORCE.
  5. If ADD: do NOT include any reference to existing facts in new_content. New_content must be a single self-contained third-person phrase about the user.
  6. The cluster's memory_type is {cluster_memory_type} - but you may override in your output if the candidates clearly fit a different type.

Output ONLY this JSON object (no preamble, no markdown fence):
{{
  "action": "REINFORCE|ADD|UPDATE|DELETE",
  "target_index": <integer 1..{n} for REINFORCE/UPDATE/DELETE; null for ADD>,
  "new_content": "<short third-person phrase, <= 200 chars; null for REINFORCE/DELETE>",
  "memory_type": "<episodic|semantic|procedural|strategy|guardrail|prospective; null for REINFORCE/DELETE>",
  "reasoning": "<1 short sentence>"
}}"""


# ── Phase-3 entity normalizer prompt (verbatim from §4.2) ─────────────────────

ENTITY_NORMALIZER_PROMPT = """Extract the canonical entity from this fact about a user.

Fact: {content}

Rules:
- "Canonical entity" = the proper noun the fact is ABOUT (a company, project, person, place, product). Lowercase exact form.
- If the fact has no nameable entity (e.g. "enjoys running"), return canonical=null.
- "Variants" = other surface forms of the same entity that may appear in user text. Include declensions, transliterations, abbreviations.

Output ONLY JSON:
{{"canonical": "<lowercase entity or null>", "variants": ["<surface 1>", "<surface 2>", ...]}}"""


# ── Hedge detection (used by H3 rule-based SKIP pre-filter) ───────────────────
#
# Russian + English hedging cues. Pattern matches the Phase-3 spec rule #4 plus
# the discussion in HYPOTHESES.md §H3. Word boundaries help avoid spurious
# matches inside other words.

HEDGE_PATTERNS = [
    r"\bI think\b", r"\bmaybe\b", r"\bmight\b", r"\bperhaps\b",
    r"\bI guess\b", r"\bnot sure\b", r"\bprobably\b",
    r"\bкажется\b", r"\bвозможно\b", r"\bнаверное\b", r"\bмне кажется\b",
    r"\bне уверен(а)?\b", r"\bдумаю,?\b", r"\bвроде\b",
]
HEDGE_RE = re.compile("|".join(HEDGE_PATTERNS), re.IGNORECASE)


def is_hedged(text: str) -> bool:
    """Return True if text contains a common hedging cue."""
    return bool(HEDGE_RE.search(text))


# ── Block builders for prompts ────────────────────────────────────────────────


def build_existing_facts_block(facts: list[dict[str, Any]], top_n: int = 15) -> str:
    """Build the `existing_facts_block` used by the 5-action prompt.

    Format (one line per fact, matches Phase-3 §6):
        [1] (semantic, valid 2025-04-01..now, conf 0.95) works at Alles as CTO

    `facts` is a list of dicts with keys: index, content, memory_type,
    valid_at (or valid_from), valid_until (optional), confidence.
    Missing keys are formatted gracefully ("?").
    """
    if not facts:
        return "  (no existing facts about this user)"
    lines: list[str] = []
    for f in facts[:top_n]:
        idx = f.get("index", "?")
        mt = f.get("memory_type", "?")
        conf = f.get("confidence", "?")
        try:
            conf_str = f"{float(conf):.2f}"
        except Exception:
            conf_str = str(conf)
        valid_at = f.get("valid_at") or f.get("valid_from") or "?"
        valid_until = f.get("valid_until") or "now"
        content = f.get("content", "")
        lines.append(
            f"[{idx}] ({mt}, valid {valid_at}..{valid_until}, conf {conf_str}) {content}"
        )
    return "\n".join(lines)


def build_cluster_block(cluster: dict[str, Any]) -> str:
    """Build the `candidates_block` used by the 5-action prompt.

    Format (one bullet per item):
      - "I'm now at NewCo as the CTO" (conf 0.9, reinforced 2x)
    """
    items = cluster.get("items", [])
    if not items:
        return "  (empty cluster)"
    lines: list[str] = []
    for it in items:
        content = it.get("content", "")
        conf = it.get("confidence", "?")
        try:
            conf_str = f"{float(conf):.2f}"
        except Exception:
            conf_str = str(conf)
        rcount = it.get("reinforcement_count", 0)
        lines.append(f'  - "{content}" (conf {conf_str}, reinforced {rcount}x)')
    return "\n".join(lines)


# ── JSON parsing — robust against markdown fences + trailing comments ─────────


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_response(text: str) -> tuple[dict[str, Any] | None, bool]:
    """Extract the first JSON object from `text`. Returns (parsed_or_none, parse_failed).

    Handles three common LLM output styles:
    1. Pure JSON: `{"action": "ADD", ...}`
    2. JSON inside a markdown fence: ` ```json {"action": "ADD"} ``` `
    3. JSON with leading/trailing prose: `Here is the answer: {"action": "ADD"}`

    On any malformed output, returns (None, True). Empty / whitespace-only
    input also returns (None, True).
    """
    if not text or not text.strip():
        return None, True

    # Try fenced block first (some models wrap JSON in ```json ... ```).
    m = _JSON_FENCE_RE.search(text)
    if m:
        try:
            return json.loads(m.group(1)), False
        except Exception:
            pass

    # Greedy match on the largest {...} span, then trim trailing junk.
    m = _JSON_OBJ_RE.search(text)
    if not m:
        return None, True

    candidate = m.group(0)
    try:
        return json.loads(candidate), False
    except Exception:
        # Some models add trailing prose after the JSON. Walk back to last `}`.
        last = candidate.rfind("}")
        if last > 0:
            try:
                return json.loads(candidate[: last + 1]), False
            except Exception:
                pass
    return None, True


# ── Cost computation ──────────────────────────────────────────────────────────


def compute_cost(model_id: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Compute USD cost from token counts for a known model.

    Falls back to 0.0 for unknown models (logged once per process by callers
    that care). Per-1M token rates live in PRICING above.
    """
    p = PRICING.get(model_id)
    if not p:
        return 0.0
    return (prompt_tokens * p["input"] + completion_tokens * p["output"]) / 1_000_000


# ── Validation helper for predictions ─────────────────────────────────────────


def normalize_action(raw: Any, allowed: list[str]) -> str:
    """Normalize a raw `action` field to one of the allowed labels.

    If the raw value (uppercased) is not in allowed, falls back to "SKIP" if
    SKIP is allowed, else "ADD". This is a defensive fallback for malformed
    LLM output where the JSON parsed but the action is unexpected.
    """
    if not isinstance(raw, str):
        return "SKIP" if "SKIP" in allowed else "ADD"
    val = raw.strip().upper()
    if val in allowed:
        return val
    return "SKIP" if "SKIP" in allowed else "ADD"


def normalize_target_index(raw: Any, n_facts: int) -> int | None:
    """Coerce raw target_index to int in [1, n_facts] or None.

    Both integer and string-with-digits are accepted. Out-of-bounds values
    return None (caller treats this as parse failure for actions that need it).
    """
    if raw is None:
        return None
    try:
        v = int(raw)
    except Exception:
        return None
    if 1 <= v <= n_facts:
        return v
    return None


# ── Single chat call wrapper with timing ──────────────────────────────────────


async def chat_call(
    openrouter: OpenRouterAdapter,
    model: str,
    prompt: str,
    max_tokens: int = 400,
    temperature: float = 0.0,
) -> tuple[str, float, int, int, float]:
    """Call OpenRouter chat completion. Returns
    (content, cost_usd, prompt_tokens, completion_tokens, latency_ms).

    Errors propagate to the caller — the harness logs them per-case.
    """
    t0 = time.perf_counter()
    text, usage = await openrouter.chat_completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    in_tok = usage.get("prompt_tokens", 0)
    out_tok = usage.get("completion_tokens", 0)
    cost = compute_cost(model, in_tok, out_tok)
    return text, cost, in_tok, out_tok, latency_ms


# ── Top-level helper: run a 5-action / 4-action prompt and parse to Prediction
#    (used by H0/H1/H2/H3) ─────────────────────────────────────────────────────


def build_5action_prompt(case: dict[str, Any], top_n: int = 15) -> tuple[str, int]:
    """Build the 5-action prompt body for a single case.

    Returns (prompt_text, n_facts) where n_facts is the actual count of
    existing facts that will appear in the prompt (capped at top_n).
    """
    cluster = case.get("cluster", {})
    existing = case.get("existing_facts", [])[:top_n]
    n_facts = len(existing)
    items = cluster.get("items", [])
    return PHASE3_5ACTION_PROMPT_TEMPLATE.format(
        n=n_facts,
        existing_facts_block=build_existing_facts_block(existing, top_n=top_n),
        m=len(items),
        candidates_block=build_cluster_block(cluster),
        representative_content=cluster.get("representative_content", ""),
        cluster_memory_type=cluster.get("memory_type", "semantic"),
        avg_confidence=float(cluster.get("avg_confidence", 0.0)),
        max_reinforcement=int(cluster.get("max_reinforcement", 0)),
        total_emotional_weight=float(cluster.get("total_emotional_weight", 0.0)),
        any_correction=bool(cluster.get("any_correction", False)),
    ), n_facts


def build_4action_prompt(case: dict[str, Any], top_n: int = 15) -> tuple[str, int]:
    """Build the 4-action (no SKIP) prompt body for a single case."""
    cluster = case.get("cluster", {})
    existing = case.get("existing_facts", [])[:top_n]
    n_facts = len(existing)
    items = cluster.get("items", [])
    return PHASE3_4ACTION_PROMPT_TEMPLATE.format(
        n=n_facts,
        existing_facts_block=build_existing_facts_block(existing, top_n=top_n),
        m=len(items),
        candidates_block=build_cluster_block(cluster),
        representative_content=cluster.get("representative_content", ""),
        cluster_memory_type=cluster.get("memory_type", "semantic"),
        avg_confidence=float(cluster.get("avg_confidence", 0.0)),
        max_reinforcement=int(cluster.get("max_reinforcement", 0)),
        total_emotional_weight=float(cluster.get("total_emotional_weight", 0.0)),
        any_correction=bool(cluster.get("any_correction", False)),
    ), n_facts
