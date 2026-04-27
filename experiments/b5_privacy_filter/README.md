# B5 — Privacy Filter v0.2 vs v0.3 benchmark

Empirical A/B comparison of the current Phase 4 filter (`has_sensitive`) and the
proposed v0.3 design (NFKC + confusable fold + base64/hex/rot13 decoders +
multi-turn aggregator).

## Run

```bash
cd code
python3 experiments/b5_privacy_filter/bench.py
```

Outputs `results.json` and prints per-category metrics, multi-turn accuracy,
and latency p50/p95/p99.

## Read

- `REPORT.md` — full findings, recommendations, and residual gaps
- `dataset.py` — corpus design (90 singles + 10 multi-turn convs)
- `filter_v03.py` — prototype implementation (~250 LOC across 4 modules)
