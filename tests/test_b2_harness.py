"""Unit tests for B2 consolidation experiment harness + approaches.

These tests do NOT make real API calls. The OpenRouterAdapter is stubbed
through a small MockOpenRouter that records calls and returns canned text.

What's covered:
- approaches/_common.py: parse_json_response handles 5 input shapes correctly.
- approaches/_common.py: compute_cost matches PRICING within rounding.
- approaches/_common.py: build_existing_facts_block / build_cluster_block format.
- approaches/_common.py: is_hedged hits both English + Russian patterns.
- approaches/h0_sonnet, h1_haiku, h2_deepseek: classify() returns a valid
  Prediction even when LLM returns malformed JSON.
- approaches/h3_rule_skip_4action: rule-based SKIP fires on low confidence,
  fires on hedged + low emotional weight, doesn't fire on healthy clusters.
- approaches/h7_entity_deepseek: scoring helpers (score_canonical / score_variants).
- approaches/h8_distribution: analyze() counts correctly on a small fixture.
- harness.compute_metrics: produces correct F1 / recall on a hand-crafted set.
- harness.metrics_to_verdict: applies the locked decision rule.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

# Make experiments package importable in test context.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.b2_consolidation.approaches import (  # noqa: E402
    _common as cmn,
    h0_sonnet,
    h1_haiku,
    h2_deepseek,
    h3_rule_skip_4action,
    h7_entity_deepseek,
    h8_distribution,
)
from experiments.b2_consolidation.harness import (  # noqa: E402
    compute_metrics,
    metrics_to_verdict,
)
from experiments.b2_consolidation.registry import LABELS, Prediction  # noqa: E402


# ── Mock OpenRouter ──────────────────────────────────────────────────────────


class MockOpenRouter:
    """Stub for OpenRouterAdapter.chat_completion. Returns a canned text
    response and a fixed token usage dict so cost calculation has something
    to chew on. The constructor accepts a `responses` dict keyed by model id;
    each value is the literal text the mock returns when called for that
    model. Falls back to `default` for unmapped models."""

    def __init__(self, responses: dict[str, str], default: str = '{"action": "ADD", "target_index": null, "new_content": "x", "memory_type": "semantic", "reasoning": "ok"}'):
        self.responses = responses
        self.default = default
        self.calls: list[dict] = []

    async def chat_completion(self, model: str, messages: list[dict[str, str]],
                              max_tokens: int = 500, temperature: float = 0.0,
                              **extra: Any) -> tuple[str, dict[str, int]]:
        self.calls.append({"model": model, "messages": messages,
                           "max_tokens": max_tokens, "temperature": temperature})
        text = self.responses.get(model, self.default)
        return text, {"prompt_tokens": 1500, "completion_tokens": 200}

    async def close(self) -> None:
        pass

    async def embed(self, *_: Any, **__: Any) -> list[float]:
        return [0.0] * 1536


# ── Fixtures ─────────────────────────────────────────────────────────────────


def _sample_case(gold_action: str = "ADD", **overrides: Any) -> dict:
    """Build a synthetic cluster case for tests."""
    case = {
        "id": "c001",
        "cluster": {
            "items": [
                {"content": "I'm now at NewCo as CTO", "confidence": 0.9, "reinforcement_count": 2},
                {"content": "Moved to NewCo last month, CTO role", "confidence": 0.85, "reinforcement_count": 1},
            ],
            "memory_type": "semantic",
            "representative_content": "I'm now at NewCo as CTO",
            "max_reinforcement": 2,
            "avg_confidence": 0.875,
            "total_emotional_weight": 0.3,
            "any_correction": False,
        },
        "existing_facts": [
            {"index": 1, "content": "works at Alles as CTO", "memory_type": "semantic",
             "valid_at": "2025-04-01", "confidence": 0.95},
            {"index": 2, "content": "lives in Moscow", "memory_type": "semantic",
             "valid_at": "2024-09-01", "confidence": 0.9},
        ],
        "gold_action": gold_action,
        "gold_target_index": 1 if gold_action in ("REINFORCE", "UPDATE", "DELETE") else None,
        "gold_new_content": "works at NewCo as CTO" if gold_action in ("ADD", "UPDATE") else None,
        "gold_memory_type": "semantic",
        "topic": "work",
        "difficulty": "medium",
        "language": "en",
        "rationale": "test",
    }
    case.update(overrides)
    return case


# ── _common.parse_json_response ──────────────────────────────────────────────


def test_parse_json_pure():
    parsed, failed = cmn.parse_json_response('{"action": "ADD"}')
    assert not failed
    assert parsed == {"action": "ADD"}


def test_parse_json_inside_markdown_fence():
    text = 'Here is the answer:\n```json\n{"action": "UPDATE", "target_index": 1}\n```'
    parsed, failed = cmn.parse_json_response(text)
    assert not failed
    assert parsed["action"] == "UPDATE"
    assert parsed["target_index"] == 1


def test_parse_json_with_trailing_prose():
    text = '{"action": "DELETE", "target_index": 2} -- because the user retracted it'
    parsed, failed = cmn.parse_json_response(text)
    assert not failed
    assert parsed["action"] == "DELETE"


def test_parse_json_empty_input():
    parsed, failed = cmn.parse_json_response("")
    assert failed
    assert parsed is None


def test_parse_json_garbage():
    parsed, failed = cmn.parse_json_response("This is not JSON at all.")
    assert failed
    assert parsed is None


def test_parse_json_malformed():
    parsed, failed = cmn.parse_json_response('{"action": "ADD", broken}')
    assert failed
    assert parsed is None


# ── _common.compute_cost ─────────────────────────────────────────────────────


def test_compute_cost_sonnet():
    # 1500 input × $3/1M + 200 output × $15/1M
    cost = cmn.compute_cost("anthropic/claude-sonnet-4.5", 1500, 200)
    expected = (1500 * 3.0 + 200 * 15.0) / 1_000_000
    assert abs(cost - expected) < 1e-9
    assert abs(cost - 0.0075) < 1e-6


def test_compute_cost_haiku():
    cost = cmn.compute_cost("anthropic/claude-haiku-4.5", 1500, 200)
    expected = (1500 * 0.80 + 200 * 4.00) / 1_000_000
    assert abs(cost - expected) < 1e-9


def test_compute_cost_deepseek():
    cost = cmn.compute_cost("deepseek/deepseek-chat", 1500, 200)
    expected = (1500 * 0.27 + 200 * 1.10) / 1_000_000
    assert abs(cost - expected) < 1e-9


def test_compute_cost_unknown_model_returns_zero():
    cost = cmn.compute_cost("nobody/this-model", 1000, 1000)
    assert cost == 0.0


# ── _common.is_hedged ────────────────────────────────────────────────────────


def test_is_hedged_english():
    assert cmn.is_hedged("I think this is true")
    assert cmn.is_hedged("Maybe she likes it")
    assert cmn.is_hedged("I'm not sure but it might work")


def test_is_hedged_russian():
    assert cmn.is_hedged("Кажется, она работает в Yandex")
    assert cmn.is_hedged("Возможно, переехал")
    assert cmn.is_hedged("Не уверен, но вроде бы")


def test_is_hedged_clean_text():
    assert not cmn.is_hedged("works at Alles as CTO")
    assert not cmn.is_hedged("живёт в Москве")


# ── _common.build_existing_facts_block / build_cluster_block ─────────────────


def test_build_existing_facts_block_format():
    facts = [
        {"index": 1, "content": "works at X", "memory_type": "semantic",
         "valid_at": "2025-04-01", "confidence": 0.95},
        {"index": 2, "content": "likes Y", "memory_type": "semantic",
         "valid_at": "2024-09-01", "confidence": 0.8},
    ]
    block = cmn.build_existing_facts_block(facts)
    assert "[1]" in block and "[2]" in block
    assert "semantic" in block
    assert "0.95" in block and "0.80" in block
    assert "works at X" in block


def test_build_existing_facts_block_empty():
    block = cmn.build_existing_facts_block([])
    assert "no existing" in block.lower()


def test_build_cluster_block_format():
    cluster = {"items": [
        {"content": "hello", "confidence": 0.9, "reinforcement_count": 2},
        {"content": "world", "confidence": 0.7, "reinforcement_count": 0},
    ]}
    block = cmn.build_cluster_block(cluster)
    assert "hello" in block and "world" in block
    assert "0.90" in block and "0.70" in block
    assert "reinforced 2x" in block


# ── _common.normalize_action / normalize_target_index ────────────────────────


def test_normalize_action_valid():
    assert cmn.normalize_action("ADD", LABELS) == "ADD"
    assert cmn.normalize_action("update", LABELS) == "UPDATE"


def test_normalize_action_invalid_falls_back_to_skip():
    assert cmn.normalize_action("MAYBE", LABELS) == "SKIP"
    assert cmn.normalize_action(None, LABELS) == "SKIP"


def test_normalize_action_4action_falls_back_to_add():
    labels_4 = ["ADD", "REINFORCE", "UPDATE", "DELETE"]
    assert cmn.normalize_action("BAD", labels_4) == "ADD"


def test_normalize_target_index():
    assert cmn.normalize_target_index(3, 15) == 3
    assert cmn.normalize_target_index("5", 15) == 5
    assert cmn.normalize_target_index(0, 15) is None  # below range
    assert cmn.normalize_target_index(20, 15) is None  # above range
    assert cmn.normalize_target_index(None, 15) is None
    assert cmn.normalize_target_index("abc", 15) is None


# ── h0_sonnet / h1_haiku / h2_deepseek classify() ────────────────────────────


@pytest.mark.asyncio
async def test_h0_sonnet_returns_prediction():
    case = _sample_case()
    mock = MockOpenRouter({
        "anthropic/claude-sonnet-4.5":
            '{"action": "ADD", "target_index": null, "new_content": "works at NewCo as CTO",'
            ' "memory_type": "semantic", "reasoning": "new fact"}'
    })
    pred = await h0_sonnet.classify(case, mock)
    assert pred.case_id == "c001"
    assert pred.predicted_action == "ADD"
    assert pred.predicted_new_content == "works at NewCo as CTO"
    assert pred.predicted_memory_type == "semantic"
    assert not pred.parse_failed
    assert pred.cost_usd > 0
    assert mock.calls and mock.calls[0]["model"] == "anthropic/claude-sonnet-4.5"


@pytest.mark.asyncio
async def test_h1_haiku_returns_prediction():
    case = _sample_case()
    mock = MockOpenRouter({
        "anthropic/claude-haiku-4.5":
            '{"action": "REINFORCE", "target_index": 1, "new_content": null,'
            ' "memory_type": null, "reasoning": "duplicate"}'
    })
    pred = await h1_haiku.classify(case, mock)
    assert pred.predicted_action == "REINFORCE"
    assert pred.predicted_target_index == 1
    assert mock.calls[0]["model"] == "anthropic/claude-haiku-4.5"


@pytest.mark.asyncio
async def test_h2_deepseek_returns_prediction():
    case = _sample_case()
    mock = MockOpenRouter({
        "deepseek/deepseek-chat":
            '{"action": "UPDATE", "target_index": 1, "new_content": "works at NewCo as CTO",'
            ' "memory_type": "semantic", "reasoning": "supersedes"}'
    })
    pred = await h2_deepseek.classify(case, mock)
    assert pred.predicted_action == "UPDATE"
    assert pred.predicted_target_index == 1
    assert mock.calls[0]["model"] == "deepseek/deepseek-chat"


@pytest.mark.asyncio
async def test_h0_sonnet_handles_malformed_json_gracefully():
    case = _sample_case()
    mock = MockOpenRouter(
        responses={"anthropic/claude-sonnet-4.5": "Sorry, I cannot answer that."},
    )
    pred = await h0_sonnet.classify(case, mock)
    assert pred.parse_failed
    assert pred.predicted_action == "SKIP"  # safe fallback
    # Cost still recorded (we paid for the call even if useless)
    assert pred.cost_usd > 0


@pytest.mark.asyncio
async def test_h1_haiku_handles_out_of_range_target_index():
    case = _sample_case()  # only 2 existing_facts → indices 1 and 2 valid
    mock = MockOpenRouter({
        "anthropic/claude-haiku-4.5":
            '{"action": "REINFORCE", "target_index": 99, "new_content": null,'
            ' "memory_type": null, "reasoning": "x"}'
    })
    pred = await h1_haiku.classify(case, mock)
    # Action stays REINFORCE but target_index normalizes to None.
    assert pred.predicted_action == "REINFORCE"
    assert pred.predicted_target_index is None


# ── h3_rule_skip_4action ─────────────────────────────────────────────────────


def test_h3_rule_fires_on_low_confidence():
    case = _sample_case()
    case["cluster"]["avg_confidence"] = 0.3
    skip, reason = h3_rule_skip_4action.rule_says_skip(case)
    assert skip
    assert "avg_confidence" in reason


def test_h3_rule_fires_on_hedged_low_emotional():
    case = _sample_case()
    case["cluster"]["avg_confidence"] = 0.7  # high conf
    case["cluster"]["total_emotional_weight"] = 0.1
    case["cluster"]["items"][0]["content"] = "I think she works at X"
    skip, reason = h3_rule_skip_4action.rule_says_skip(case)
    assert skip
    assert "hedged" in reason


def test_h3_rule_does_not_fire_on_healthy_cluster():
    case = _sample_case()
    case["cluster"]["avg_confidence"] = 0.85
    case["cluster"]["total_emotional_weight"] = 0.5
    skip, reason = h3_rule_skip_4action.rule_says_skip(case)
    assert not skip
    assert reason == ""


def test_h3_rule_does_not_fire_on_hedged_high_emotional():
    case = _sample_case()
    case["cluster"]["avg_confidence"] = 0.85
    case["cluster"]["total_emotional_weight"] = 0.6  # ≥ 0.2
    case["cluster"]["items"][0]["content"] = "I think it's important"
    skip, reason = h3_rule_skip_4action.rule_says_skip(case)
    # Hedged but emotional weight is high → not SKIP.
    assert not skip


@pytest.mark.asyncio
async def test_h3_skips_via_rule_no_llm_call():
    case = _sample_case()
    case["cluster"]["avg_confidence"] = 0.2  # forces rule SKIP
    mock = MockOpenRouter({})
    pred = await h3_rule_skip_4action.classify(case, mock)
    assert pred.predicted_action == "SKIP"
    assert pred.cost_usd == 0.0
    assert pred.raw_response.startswith("rule:")
    assert mock.calls == []  # no LLM call


@pytest.mark.asyncio
async def test_h3_calls_haiku_on_healthy_cluster():
    case = _sample_case()
    mock = MockOpenRouter({
        "anthropic/claude-haiku-4.5":
            '{"action": "ADD", "target_index": null, "new_content": "x",'
            ' "memory_type": "semantic", "reasoning": "ok"}'
    })
    pred = await h3_rule_skip_4action.classify(case, mock)
    assert pred.predicted_action == "ADD"
    assert pred.cost_usd > 0
    assert len(mock.calls) == 1
    assert mock.calls[0]["model"] == "anthropic/claude-haiku-4.5"


@pytest.mark.asyncio
async def test_h3_4action_drops_skip_in_label_set():
    """If the LLM returns SKIP for h3_rule_skip_4action, normalize_action
    should fall back to ADD (since SKIP isn't in the 4-action label set)."""
    case = _sample_case()
    mock = MockOpenRouter({
        "anthropic/claude-haiku-4.5":
            '{"action": "SKIP", "target_index": null, "new_content": null,'
            ' "memory_type": null, "reasoning": "x"}'
    })
    pred = await h3_rule_skip_4action.classify(case, mock)
    assert pred.predicted_action == "ADD"  # SKIP not allowed in 4-action set


# ── h7_entity_deepseek scoring helpers ───────────────────────────────────────


def test_score_canonical_match():
    assert h7_entity_deepseek.score_canonical("alles", "alles") is True
    assert h7_entity_deepseek.score_canonical("ALLES", "alles") is True
    assert h7_entity_deepseek.score_canonical("alles", "yandex") is False


def test_score_canonical_both_none():
    assert h7_entity_deepseek.score_canonical(None, None) is True


def test_score_canonical_one_none():
    assert h7_entity_deepseek.score_canonical("alles", None) is False
    assert h7_entity_deepseek.score_canonical(None, "alles") is False


def test_score_variants_perfect():
    p, r, f1 = h7_entity_deepseek.score_variants(["a", "b"], ["a", "b"])
    assert p == 1.0 and r == 1.0 and f1 == 1.0


def test_score_variants_partial():
    p, r, f1 = h7_entity_deepseek.score_variants(["a", "b", "c"], ["a", "b"])
    # intersection = {a, b} = 2; pred set = 3; gold set = 2.
    assert p == 2 / 3
    assert r == 1.0
    assert abs(f1 - (2 * (2 / 3) * 1.0 / ((2 / 3) + 1.0))) < 1e-9


def test_score_variants_both_empty():
    p, r, f1 = h7_entity_deepseek.score_variants([], [])
    assert p == 1.0 and r == 1.0 and f1 == 1.0


def test_score_variants_disjoint():
    p, r, f1 = h7_entity_deepseek.score_variants(["a"], ["b"])
    assert p == 0.0 and r == 0.0 and f1 == 0.0


# ── h8_distribution.analyze ──────────────────────────────────────────────────


def test_h8_analyze_basic_counts():
    cases = [
        _sample_case("ADD"),
        _sample_case("ADD"),
        _sample_case("UPDATE"),
        _sample_case("DELETE"),
        _sample_case("REINFORCE"),
        _sample_case("SKIP"),
    ]
    # All identical IDs, but H8 doesn't dedupe — it counts gold_actions.
    report = h8_distribution.analyze(cases)
    assert report["total_cases"] == 6
    assert report["by_action"]["ADD"] == 2
    assert report["by_action"]["UPDATE"] == 1
    assert report["by_action_ratio"]["ADD"] == round(2 / 6, 4)
    # Drift should be present for all 5 actions.
    assert set(report["drift"].keys()) == {"ADD", "REINFORCE", "UPDATE", "DELETE", "SKIP"}


def test_h8_analyze_empty_dataset():
    report = h8_distribution.analyze([])
    assert report["total_cases"] == 0


# ── harness.compute_metrics ──────────────────────────────────────────────────


def _make_pred(case_id: str, predicted_action: str, parse_failed: bool = False,
                cost: float = 0.001, latency: float = 100.0) -> Prediction:
    return Prediction(
        case_id=case_id,
        predicted_action=predicted_action,
        predicted_target_index=None,
        predicted_new_content=None,
        predicted_memory_type=None,
        raw_response="",
        parse_failed=parse_failed,
        cost_usd=cost,
        latency_ms=latency,
    )


def test_compute_metrics_perfect_classifier():
    """Hand-crafted: 4 ADDs, 2 UPDATEs, 2 SKIPs, perfectly predicted."""
    cases = [
        {"id": "1", "gold_action": "ADD"},
        {"id": "2", "gold_action": "ADD"},
        {"id": "3", "gold_action": "ADD"},
        {"id": "4", "gold_action": "ADD"},
        {"id": "5", "gold_action": "UPDATE"},
        {"id": "6", "gold_action": "UPDATE"},
        {"id": "7", "gold_action": "SKIP"},
        {"id": "8", "gold_action": "SKIP"},
    ]
    preds = [_make_pred(c["id"], c["gold_action"]) for c in cases]
    m = compute_metrics(cases, preds)
    assert m["accuracy"] == 1.0
    # F1 for present classes is 1.0; absent classes (REINFORCE, DELETE) get 0.
    # macro_f1 = (1+0+1+0+1)/5 = 0.6.
    assert abs(m["macro_f1"] - 0.6) < 1e-9
    assert m["per_class"]["ADD"]["precision"] == 1.0
    assert m["per_class"]["UPDATE"]["recall"] == 1.0
    assert m["update_recall"] == 1.0
    assert m["delete_recall"] == 0.0  # no DELETE cases
    assert m["reinforce_precision"] == 0.0  # no REINFORCE predicted


def test_compute_metrics_one_mistake():
    """One UPDATE misclassified as ADD; others perfect."""
    cases = [
        {"id": "1", "gold_action": "UPDATE"},  # misclassified
        {"id": "2", "gold_action": "UPDATE"},
        {"id": "3", "gold_action": "ADD"},
        {"id": "4", "gold_action": "ADD"},
    ]
    preds = [
        _make_pred("1", "ADD"),    # FP for ADD, FN for UPDATE
        _make_pred("2", "UPDATE"),
        _make_pred("3", "ADD"),
        _make_pred("4", "ADD"),
    ]
    m = compute_metrics(cases, preds)
    # accuracy = 3/4 = 0.75
    assert m["accuracy"] == 0.75
    # UPDATE: tp=1, fn=1, fp=0 → precision=1.0, recall=0.5, f1=0.667
    assert m["per_class"]["UPDATE"]["recall"] == 0.5
    assert abs(m["update_recall"] - 0.5) < 1e-9
    # ADD: tp=2, fp=1, fn=0 → precision=2/3, recall=1.0
    assert abs(m["per_class"]["ADD"]["precision"] - 2 / 3) < 1e-9


def test_compute_metrics_parse_failure_rate():
    cases = [{"id": "1", "gold_action": "ADD"}, {"id": "2", "gold_action": "ADD"}]
    preds = [
        _make_pred("1", "ADD", parse_failed=True),
        _make_pred("2", "ADD", parse_failed=False),
    ]
    m = compute_metrics(cases, preds)
    assert m["parse_failure_rate"] == 0.5
    assert m["parse_fails"] == 1


def test_compute_metrics_cost_aggregation():
    cases = [{"id": str(i), "gold_action": "ADD"} for i in range(4)]
    preds = [_make_pred(str(i), "ADD", cost=0.0025) for i in range(4)]
    m = compute_metrics(cases, preds)
    assert abs(m["total_cost_usd"] - 0.010) < 1e-9
    assert abs(m["mean_cost_per_cluster"] - 0.0025) < 1e-9


def test_compute_metrics_latency_percentiles():
    cases = [{"id": str(i), "gold_action": "ADD"} for i in range(20)]
    preds = [_make_pred(str(i), "ADD", latency=float((i + 1) * 100)) for i in range(20)]
    m = compute_metrics(cases, preds)
    # latencies sorted: 100, 200, ..., 2000
    # p50 = latencies[10] = 1100 (Python integer division, 20 // 2 = 10)
    # p95_idx = max(0, min(19, int(20*0.95))) = min(19, 19) = 19 → 2000
    assert m["p50_latency_ms"] == 1100.0
    assert m["p95_latency_ms"] == 2000.0


# ── harness.metrics_to_verdict ───────────────────────────────────────────────


def _verdict_metrics(macro_f1, update_recall, delete_recall, reinforce_p,
                     cost, p95):
    """Helper: build a fake metrics dict for verdict testing."""
    return {
        "macro_f1": macro_f1,
        "update_recall": update_recall,
        "delete_recall": delete_recall,
        "reinforce_precision": reinforce_p,
        "mean_cost_per_cluster": cost,
        "p95_latency_ms": p95,
    }


def test_verdict_gold_when_all_six_good():
    m = _verdict_metrics(0.85, 0.90, 0.90, 0.95, 0.0009, 2500)
    verdict, good, statuses = metrics_to_verdict(m)
    assert verdict == "GOLD"
    assert good == 6
    assert all(s == "GOOD" for s in statuses.values())


def test_verdict_rejected_on_one_poor():
    m = _verdict_metrics(0.85, 0.90, 0.90, 0.95, 0.0009, 2500)
    m["macro_f1"] = 0.65  # POOR
    verdict, _, statuses = metrics_to_verdict(m)
    assert verdict == "REJECTED"
    assert statuses["macro_f1"] == "POOR"


def test_verdict_production_ok_when_3plus_good_rest_ok():
    # 3 GOOD (macro_f1, update_recall, reinforce_p) + 3 OK (delete_recall, cost, p95)
    m = _verdict_metrics(0.85, 0.90, 0.78, 0.92, 0.003, 6000)
    verdict, good, _ = metrics_to_verdict(m)
    assert verdict == "PRODUCTION_OK"
    assert good >= 3


def test_verdict_needs_work_when_all_ok_few_good():
    # 0 GOOD, 6 OK
    m = _verdict_metrics(0.75, 0.78, 0.78, 0.86, 0.003, 6000)
    verdict, good, _ = metrics_to_verdict(m)
    assert verdict == "NEEDS_WORK"
    assert good < 3


# ── End-to-end sanity: build_5action_prompt produces a non-empty prompt ──────


def test_build_5action_prompt_is_non_empty_and_uses_n_facts():
    case = _sample_case()
    prompt, n = cmn.build_5action_prompt(case, top_n=15)
    assert n == 2
    assert "USER PROFILE" in prompt
    assert "CANDIDATE CLUSTER" in prompt
    assert "[1]" in prompt and "[2]" in prompt
    assert "REINFORCE" in prompt and "ADD" in prompt and "UPDATE" in prompt
    assert "DELETE" in prompt and "SKIP" in prompt


def test_build_4action_prompt_drops_skip():
    case = _sample_case()
    prompt, _ = cmn.build_4action_prompt(case, top_n=15)
    # 4-action prompt mentions REINFORCE/ADD/UPDATE/DELETE in action list but
    # explicitly notes "you only need to choose AMONG REINFORCE / ADD / UPDATE / DELETE"
    assert "REINFORCE / ADD / UPDATE / DELETE" in prompt
    # The action enum line in the JSON output spec must NOT include SKIP.
    enum_line_idx = prompt.find('"action":')
    assert enum_line_idx > 0
    enum_segment = prompt[enum_line_idx:enum_line_idx + 80]
    assert "SKIP" not in enum_segment
