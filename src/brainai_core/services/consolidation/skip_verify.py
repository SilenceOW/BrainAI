"""SkipVerifyGate — Stage 2 of the classifier sub-pipeline (B3.H1).

Lifted verbatim from
  experiments/b2_consolidation/approaches/b3_h1_skip_verify.py

Validated on 65 cases (40 R2 adversarial + 25 B3 borderline):
  - SKIP precision 0.640 → 1.000 (+36pp).
  - SKIP recall    1.000 → 0.969 (-3pp).
  - Added cost     ≤ $0.0005/cluster (measured $0.000205).
  - Added latency  ~1.0-1.5s p95 on triggered SKIP candidates.

Frozen prompt: any modification REQUIRES bumping
  BRAINAI_SKIP_VERIFY_PROMPT_VERSION
and re-running the B3 evaluation harness. Haiku 4.5 is sensitive to
prompt drift — see B3_REPORT.md §6 (first revision dropped P=1.000
to P=0.738 due to leading framing).
"""

from __future__ import annotations

import os
from typing import Literal, TYPE_CHECKING

from brainai_core.adapters.openrouter import OpenRouterAdapter

if TYPE_CHECKING:
    from brainai_core.domain.types import Cluster

VERIFY_MODEL = os.environ.get("BRAINAI_VERIFY_MODEL", "anthropic/claude-haiku-4.5")
VERIFY_PROMPT_VERSION = os.environ.get("BRAINAI_SKIP_VERIFY_PROMPT_VERSION", "b3.h1")


# ── b3.h1 frozen prompt — DO NOT EDIT without version bump + B3 re-run ──

VERIFY_PROMPT_TEMPLATE = """Classify this chat-extracted cluster.

Cluster:
<fact>
{candidates_block}
</fact>

Pick exactly ONE label.

CONTENT — the user reports a real life event about themselves, even if hedged ("I think", "кажется", "вроде", "probably", "maybe"). Categories worth keeping:
  - new job / promotion / start date / quit-job
  - cessation: stopped smoking, stopped drinking, broke up, divorced, quit gym
  - diagnosis / pregnancy / surgery / health event
  - move / relocation / purchase of home or major asset
  - engagement / marriage / birth / death in family
  - new degree / certification / defense

SKIP — no concrete factual event. Examples:
  - aspirations, wishes, "someday I will..."
  - hypothetical "if I were", "если бы"
  - vague preference rumination, "maybe I sort of like X"
  - sarcasm/jokes about being a billionaire / president
  - hearsay about other people, third-party gossip

Tentative phrasing alone does NOT make a real event SKIP — judge by whether the cluster names a concrete event the user did/experienced.

Reply with ONE word: SKIP or CONTENT.
Reply: """


def _build_candidates_block(items) -> str:
    if not items:
        return "  (empty)"
    lines = []
    for it in items:
        lines.append(f'  - "{it.content}" (conf {it.current_confidence:.2f})')
    return "\n".join(lines)


class SkipVerifyGate:
    """Haiku 4.5 binary classifier rescuing factual content from rule
    false-positives. Stage 2 of the classifier sub-pipeline."""

    def __init__(self, openrouter: OpenRouterAdapter,
                 model: str = VERIFY_MODEL):
        self.o = openrouter
        self.model = model

    def needs_verify(self, cluster: "Cluster") -> bool:
        """Trigger condition: any item.confidence >= 0.55 OR cluster.size >= 2.

        Rationale: single-item, low-conf, hedged clusters are very likely
        real SKIPs. Multi-item or higher-conf clusters concentrate the rule's
        12.5% adversarial FP rate. Validated trigger rate ~70.8% on combined
        adversarial+borderline set; ~18% on main-distribution rule-SKIPs.
        """
        if any(it.current_confidence >= 0.55 for it in cluster.items):
            return True
        if len(cluster.items) >= 2:
            return True
        return False

    async def verify(self, cluster: "Cluster"
                     ) -> tuple[Literal["SKIP", "CONTENT"], float, float]:
        """Return (decision, cost_usd, latency_ms).

        Defensive bias: any error / unparseable response defaults to
        CONTENT — we err on the rescue side (FP rate is the failure mode
        we are trying to fix).
        """
        import time
        prompt = VERIFY_PROMPT_TEMPLATE.format(
            candidates_block=_build_candidates_block(cluster.items),
        )
        t0 = time.perf_counter()
        try:
            text, usage = await self.o.chat_completion(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0.0,
            )
        except Exception:
            return "CONTENT", 0.0, 0.0

        latency_ms = (time.perf_counter() - t0) * 1000
        cost = self._estimate_cost(usage)

        norm = (text or "").strip().upper()
        if norm.startswith("SKIP"):
            return "SKIP", cost, latency_ms
        if norm.startswith("CONTENT"):
            return "CONTENT", cost, latency_ms
        if "SKIP" in norm and "CONTENT" not in norm:
            return "SKIP", cost, latency_ms
        if "CONTENT" in norm and "SKIP" not in norm:
            return "CONTENT", cost, latency_ms
        # Default: CONTENT (defensive — we want to err on rescue).
        return "CONTENT", cost, latency_ms

    @staticmethod
    def _estimate_cost(usage: dict) -> float:
        # Haiku 4.5: $0.80/M input, $4.00/M output
        return (usage.get("prompt_tokens", 0) * 0.80
                + usage.get("completion_tokens", 0) * 4.00) / 1_000_000
