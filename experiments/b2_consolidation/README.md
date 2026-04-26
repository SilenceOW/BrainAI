# B2 — Consolidation experiment

> **Subject:** L2 → L3-L6 cluster-action classification (5-action prompt: REINFORCE / ADD / UPDATE / DELETE / SKIP) for Phase-3 ConsolidatorService.
> **Goal:** validate or replace the spec's Sonnet 4.5 default with a cheaper model.
> **Budget cap:** $10 (target $5).
> **Driver docs:** [`RESEARCH.md`](./RESEARCH.md), [`HYPOTHESES.md`](./HYPOTHESES.md).
> **Plan output:** `REPORT.md` (created after the actual run).

---

## File layout

```
b2_consolidation/
├── README.md                    ← this file
├── RESEARCH.md                  ← literature + competitor + model landscape
├── HYPOTHESES.md                ← locked hypothesis set + metric thresholds
├── dataset_generator.py         ← Sonnet-driven synthetic dataset generator
├── entity_dataset_generator.py  ← H7 entity normalization mini-dataset
├── dataset.jsonl                ← (created by dataset_generator)
├── entity_dataset.jsonl         ← (created by entity_dataset_generator)
├── harness.py                   ← top-level runner (loads approaches, dispatches, scores)
├── registry.py                  ← shared Prediction dataclass + thresholds
├── approaches/
│   ├── __init__.py
│   ├── _common.py               ← exact 5-action / 4-action / entity prompts + helpers
│   ├── h0_sonnet.py             ← H0: Sonnet 4.5 baseline
│   ├── h1_haiku.py              ← H1: Haiku 4.5
│   ├── h2_deepseek.py           ← H2: DeepSeek V3.2
│   ├── h3_rule_skip_4action.py  ← H3: rule-based SKIP + Haiku 4-action
│   ├── h7_entity_deepseek.py    ← H7: entity normalizer (Haiku vs DeepSeek)
│   └── h8_distribution.py       ← H8: dataset distribution analysis (no LLM)
└── results/                     ← (created at first run)
    ├── h0_sonnet.jsonl              per-case predictions
    ├── h0_sonnet_metrics.json       aggregate metrics + confusion
    ├── ...
    ├── h7_entity_deepseek.jsonl     per-case for both Haiku and DeepSeek
    ├── h7_entity_summary.json       compact entity comparison
    ├── h8_action_distribution.json  H8 calibration report
    └── summary.csv                  one row per hypothesis
```

---

## Step-by-step

### 1. Generate the cluster-case dataset (~$1, ~5 min wall clock)

```bash
uv run python -m experiments.b2_consolidation.dataset_generator --target 100
```

Generates 100 cases at concurrency 5 via Sonnet 4.5 (temperature 0.3). Distribution is enforced by slot allocation up-front: 40 ADD / 15 REINFORCE / 15 UPDATE / 10 DELETE / 20 SKIP, with 40/40/20 difficulty split and 70/30 RU/EN. Resumable — re-run picks up where it stopped.

After generation, **spot-check 15-20 cases manually** before running the harness. Watch for:
- gold_action that the LLM "fixed" to a different action than the slot;
- existing_facts where the gold target is ambiguous;
- cluster items that don't actually rephrase the same fact.

### 2. Generate the entity normalization mini-dataset (~$0.10, ~2 min)

```bash
uv run python -m experiments.b2_consolidation.entity_dataset_generator --target 50
```

Generates 50 entity cases across 6 categories (company / project / person / place / product / none). Used only by H7.

### 3. Dry-run the harness (no API spend)

```bash
uv run python -m experiments.b2_consolidation.harness --dry-run --hypothesis h0,h1,h2,h3,h7,h8
```

Prints the planned hypothesis run and **estimated cost per hypothesis** based on average tokens × per-1M rates. Use this to confirm you're within `$5` before kicking off the real run.

### 4. Run Tier 1 (the priority block from HYPOTHESES.md §"Priority for B2 первого прогона")

```bash
uv run python -m experiments.b2_consolidation.harness \
    --hypothesis h0,h1,h2,h3,h7,h8 \
    --budget-cap 5.00 \
    --concurrency 5
```

Estimated wall clock: **~25-35 min** (Sonnet is the slow leg at ~4-5 s per case × 100 cases / concurrency 5 ≈ 80-100 s for H0; Haiku/DeepSeek much faster; entity comparison adds ~2-3 min for 50 cases × 2 models).

Estimated cost (per HYPOTHESES.md §"Cost summary" + my projection):
| ID | Model | Per-cluster | × 100 cases | Notes |
|----|-------|-------------|-------------|-------|
| H0 | Sonnet 4.5 | $0.0075 | **$0.75** | baseline |
| H1 | Haiku 4.5 | $0.0024 | **$0.24** | 3× cheaper |
| H2 | DeepSeek V3.2 | $0.0005 | **$0.05** | 15× cheaper |
| H3 | Haiku 4.5 (75% of cases) | $0.0018 | **$0.18** | rule-skip saves 25% |
| H7 | Haiku + DeepSeek × 50 cases | varies | **$0.04** | 2 mini-runs |
| H8 | analysis only | $0 | **$0** | no LLM |
| **TOTAL** | | | **~$1.26** | well under $5 cap |

The `--budget-cap 5.00` flag is the hard stop: harness aborts mid-run if cumulative cost crosses $5.

### 5. Inspect results

```bash
cat experiments/b2_consolidation/results/summary.csv
```

Per-hypothesis JSONL with one row per case (raw_response included for debugging):

```bash
head experiments/b2_consolidation/results/h0_sonnet.jsonl | jq .
```

Per-hypothesis metric snapshot with confusion matrix:

```bash
cat experiments/b2_consolidation/results/h0_sonnet_metrics.json | jq .
```

H8 distribution drift (compare actual vs target ratios):

```bash
cat experiments/b2_consolidation/results/h8_action_distribution.json | jq .drift
```

### 6. Tier 2 (optional, if Tier 1 budget remains)

H4-H6, H9, H10 — see HYPOTHESES.md. Total Tier 2 budget ~$2.45. Run with:

```bash
uv run python -m experiments.b2_consolidation.harness \
    --hypothesis h4,h5,h6,h9,h10 \
    --budget-cap 3.00
```

(Note: H4-H6, H9, H10 are NOT yet implemented in this commit — Tier 1 only.)

### 7. Write `REPORT.md`

After the run, fill in the analysis using the template from B1/B-graph: decision, verdict table, failure-mode breakdown, action distribution, cost projection.

---

## Decision rule (locked, from HYPOTHESES.md)

Six metrics × three statuses (GOOD / OK / POOR) → one of four verdicts.

| Metric | GOOD | OK | POOR |
|---|---|---|---|
| `macro_f1` | ≥ 0.80 | ≥ 0.70 | < 0.70 |
| `update_recall` | ≥ 0.85 | ≥ 0.75 | < 0.75 |
| `delete_recall` | ≥ 0.85 | ≥ 0.75 | < 0.75 |
| `reinforce_precision` | ≥ 0.90 | ≥ 0.85 | < 0.85 |
| `cost_per_cluster` | ≤ $0.001 | ≤ $0.005 | > $0.005 |
| `latency_p95_ms` | ≤ 3000 | ≤ 8000 | > 8000 |

```
Any POOR        → REJECTED
6/6 GOOD        → GOLD
6/6 OK + ≥3 GOOD → PRODUCTION_OK
otherwise (no POOR, GOOD < 3) → NEEDS_WORK
```

---

## Tests

```bash
uv run pytest tests/test_b2_harness.py -v
```

Covers:
- All approach functions handle a synthetic case correctly (mocked OpenRouter).
- `parse_json_response` survives malformed output / fenced code / trailing prose.
- `compute_cost` matches per-1M rates within rounding.
- `compute_metrics` produces expected F1 on a hand-crafted result set.
- H3 rule-based SKIP detector fires on the right inputs.
- H8 distribution analyzer counts correctly.

No real API calls in tests — all LLM interactions are stubbed.
