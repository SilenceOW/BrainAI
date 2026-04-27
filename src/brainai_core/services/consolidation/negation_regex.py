"""NegationCascadeRouter — Stage 3 of the classifier sub-pipeline.

Lifted verbatim from
  experiments/b2_consolidation/approaches/r3_h3_cascade_regex.py

Pattern matches cessation cues (previously-true fact is no longer true).
Triggers escalation to Sonnet 4.5 — the model handles RETRACT correctly
on these cases (B2 R2.H1: del_recall=0.80 with RETRACT prompt).

Validated:
  - Trigger rate: ~12% on synthetic main dataset.
  - Match on gold DELETE: 100% (10/10 cases caught).
  - False-fire rate: 2/100 on negation-shaped UPDATEs (Sonnet handles
    correctly anyway — extra cost ≈ negligible).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from brainai_core.domain.types import Cluster


NEGATION_CESSATION_PATTERNS = [
    # Russian
    r"\bпереста(л|ла|ли|ло|ть)\b",
    r"\bбольше не\b",
    r"\bуже не\b",
    r"\bне работа(ю|ет|ют|л|ла)\b",
    r"\bзакрыл(а)?\b",
    r"\bудалил(а)?\b",
    r"\bотписался\b",
    r"\bуволил(ся|ась|и)\b",
    r"\bотменил(а|и)\b",
    r"\bрасстал(ся|ась|ись)\b",
    r"\bразошл(ись|ас)\b",
    r"\bразлюбил(а)?\b",
    r"\bотказал(ся|ась|ись)\b",
    r"\bбросил(а|и)?\b",
    r"\bне (хожу|играю|занимаюсь|пью|курю|ем|читаю|изучаю)\b",
    # English
    r"\bno longer\b",
    r"\bstopped\b",
    r"\bquit\b",
    r"\bdisabled\b",
    r"\bcancelled\b",
    r"\babandoned\b",
    r"\bterminated\b",
    r"\bunsubscribed\b",
    r"\bbroke up\b",
    r"\bdivorced\b",
    r"\bgave up\b",
    r"\bdoesn't .* (anymore|any more)\b",
    r"\bI don't .* (anymore|any more)\b",
    r"\bnot (working|dating|using|playing) .* (anymore|any more)\b",
    r"\bretracted\b",
    r"\bI was wrong\b",
    r"\bnot true\b",
]
NEGATION_RE = re.compile("|".join(NEGATION_CESSATION_PATTERNS), re.IGNORECASE)


class NegationCascadeRouter:
    """Stage 3: route to Sonnet 4.5 escalation when cluster contains
    cessation cues; otherwise stay on Haiku 4.5 base model."""

    def matches(self, cluster: "Cluster") -> tuple[bool, str]:
        """Return (matched, matched_text). Scan rep + each item.content.
        First match wins; matched_text is included for logging/telemetry."""
        rep = cluster.representative_content or ""
        if rep:
            m = NEGATION_RE.search(rep)
            if m:
                return True, f"rep:{m.group(0)}"
        for it in cluster.items:
            text = it.content or ""
            m = NEGATION_RE.search(text)
            if m:
                return True, f"item:{m.group(0)}"
        return False, ""
