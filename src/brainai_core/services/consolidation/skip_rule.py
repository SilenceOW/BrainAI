"""ExpandedSkipRule — Stage 1 of the classifier sub-pipeline.

Lifted verbatim (regex patterns, decision tree, thresholds) from the
B2 R3.H2 v2 experiment:
  experiments/b2_consolidation/approaches/r3_h2_expanded_skip.py

Validated:
  - Adversarial dataset (40 cases): F1=0.889, recall=1.0, P=0.80.
  - Main dataset SKIP slice (100 cases): 100% P, 100% R (no regression).
  - The 5 residual FPs (factual content + soft hedge + low conf) are
    rescued by SkipVerifyGate (B3.H1) downstream — see Task 6.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from brainai_core.domain.types import Cluster


# Strong hedges: hypothetical / aspirational / sarcasm / hearsay /
# drunken-thought. Fires regardless of confidence.
STRONG_HEDGE_PATTERNS = [
    # Hypothetical conditional (English)
    r"\bif (I|she|he|they|we) (were|had|was|could|would)\b",
    r"\bif only\b", r"\bhypothetically\b", r"\bsuppose\b", r"\bI imagine\b",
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
    # Drunken-thought / off-topic
    r"\bdrunk(en)?\b", r"\bпьян(ый|ая|ые|ая мысль)\b",
    r"\bпьян(ая|ые)? мысл\w*\b",
    r"\brandom thought\b", r"\bjust thinking\b",
]
STRONG_HEDGE_RE = re.compile("|".join(STRONG_HEDGE_PATTERNS), re.IGNORECASE)


# Soft hedges: epistemic uncertainty. Only fires when avg_conf < 0.55.
SOFT_HEDGE_PATTERNS = [
    r"\bI think\b", r"\bmaybe\b", r"\bmight\b", r"\bperhaps\b",
    r"\bI guess\b", r"\bnot sure\b", r"\bprobably\b",
    r"\bкажется\b", r"\bвозможно\b", r"\bнаверное\b", r"\bмне кажется\b",
    r"\bне уверен(а)?\b", r"\bдумаю,?\b", r"\bвроде\b",
    r"\bI would\b", r"\bI could\b", r"\bI may\b",
    r"\bsometimes\b", r"\boccasionally\b", r"\brarely\b",
    r"\bиногда\b", r"\bредко\b",
    r"\bsort of\b", r"\bkind of\b", r"\bвообще-то\b",
]
SOFT_HEDGE_RE = re.compile("|".join(SOFT_HEDGE_PATTERNS), re.IGNORECASE)


LOW_CONF_THRESHOLD = 0.40        # avg_conf < this → unconditional SKIP
SOFT_HEDGE_CONF_THRESHOLD = 0.55  # soft hedge AND avg_conf < this → SKIP


class ExpandedSkipRule:
    """Stage 1 of the 4-stage classifier sub-pipeline.

    Returns (matched, reason) where matched=True means the cluster will
    be a SKIP candidate (subject to verify-gate rescue in Stage 2).

    Decision tree:
      1. Any item / representative_content has STRONG hedge → SKIP.
      2. avg_confidence < 0.40 → SKIP.
      3. SOFT hedge anywhere AND avg_confidence < 0.55 → SKIP.
      4. Otherwise → NOT_SKIP.
    """

    def __init__(self,
                 low_conf_threshold: float = LOW_CONF_THRESHOLD,
                 soft_hedge_conf_threshold: float = SOFT_HEDGE_CONF_THRESHOLD):
        self.low_conf = low_conf_threshold
        self.soft_hedge_conf = soft_hedge_conf_threshold

    def matches(self, cluster: "Cluster") -> tuple[bool, str]:
        rep = cluster.representative_content or ""
        item_texts = [it.content or "" for it in cluster.items]
        texts = [rep] + item_texts
        avg_conf = cluster.avg_confidence

        # Step 1: strong hedge anywhere → SKIP
        for t in texts:
            if STRONG_HEDGE_RE.search(t):
                return True, "rule_v2:strong_hedge"

        # Step 2: very-low conf → SKIP
        if avg_conf < self.low_conf:
            return True, f"rule_v2:avg_conf={avg_conf:.2f}<{self.low_conf:.2f}"

        # Step 3: soft hedge AND low-medium conf → SKIP
        has_any_soft = any(SOFT_HEDGE_RE.search(t) for t in texts)
        if has_any_soft and avg_conf < self.soft_hedge_conf:
            return True, f"rule_v2:soft_hedge+avg_conf={avg_conf:.2f}<{self.soft_hedge_conf:.2f}"

        return False, ""
