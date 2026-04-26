# B2 Consolidation — Testable Hypotheses

> **Задача:** L2 cluster (1-N similar items) + top-15 existing memories → одно из 5 действий (REINFORCE / ADD / UPDATE / DELETE / SKIP). Эта классификация — Sonnet-bound в Phase 3 spec, $0.0075/cluster, $0.15-0.30/user-batch. Цель эксперимента — найти cheaper / better-prompted альтернативу или подтвердить что Sonnet — единственный кто работает.
>
> **Бюджет:** cap $10, target $5.
> **Методика:** аналогично B1 — synthetic dataset 80-120 cluster-cases, прогон гипотез на той же входе, сравнение по precision/recall/F1/cost/latency.
> **Дата:** 2026-04-26.
> **Статус:** план зафиксирован.

---

## Метрика и winning criteria (зафиксировано до прогона)

### Главные метрики
- `macro_f1` — балансная по 5 классам (или 4 если SKIP вынесли в pre-filter)
- `update_recall` — критическая, потому что пропущенный UPDATE = устаревшая память (high severity)
- `delete_recall` — критическая по той же причине
- `reinforce_precision` — чтобы не сливать разные факты в один (high severity)
- `cost_per_cluster` — экономика
- `latency_p95_ms` — UX

### Severity таблица (для cost-weighted scoring)

| Тип ошибки | User impact | Severity |
|---|---|---|
| ADD FN (пропустили новый факт) → стал SKIP | "AI не помнит что я ему сказал" | 🔴 High |
| UPDATE FN (пропустили супрессию) → стал REINFORCE/ADD | "AI помнит устаревшее как актуальное" | 🔴 Critical |
| DELETE FN (пропустили негацию) → стал REINFORCE/UPDATE | "AI обращается к отозванному факту" | 🔴 Critical |
| REINFORCE FP (слили разные факты) → стал REINFORCE | "AI путает разные вещи" | 🔴 High |
| SKIP FP (пропустили фактический контент) | низкая severity, но эффект кумулятивный | 🟡 Medium |
| SKIP FN (записали мусор) | "В моей памяти каша" — Mem0 issue #4573 | 🟡 Medium |

### Thresholds

| Метрика | GOOD | OK | POOR | Обоснование |
|---|---|---|---|---|
| `macro_f1` | ≥ 0.80 | ≥ 0.70 | < 0.70 | 5-class задача сложнее 3-class; нижняя планка для production |
| `update_recall` | ≥ 0.85 | ≥ 0.75 | < 0.75 | Пропуск = устаревшая память, критично |
| `delete_recall` | ≥ 0.85 | ≥ 0.75 | < 0.75 | Пропуск = призрачные факты, критично |
| `reinforce_precision` | ≥ 0.90 | ≥ 0.85 | < 0.85 | FP мешает rebuilding mental-model юзера |
| `cost_per_cluster` | ≤ $0.001 | ≤ $0.005 | > $0.005 | Sonnet baseline = $0.0075. Cheaper = win. $0.005 — break-even с Phase 3 budget. |
| `latency_p95_ms` | ≤ 3000 | ≤ 8000 | > 8000 | Async batch run, не блокирует UX. 8s — порог для cron sweep target. |

### Decision rule

```
1. Reject any hypothesis with ANY metric POOR.
2. Among survivors: rank by count of GOOD (max 6). Tie-break on cost ASC, then latency ASC, then macro_f1 DESC.
3. Verdict:
    GOLD            = 6/6 GOOD
    PRODUCTION_OK   = OK везде, GOOD ≥ 3/6
    NEEDS_WORK      = OK везде, GOOD < 3/6
    REJECTED        = хотя бы одна POOR
```

---

## Dataset design

### Размер: 80-100 cluster-level cases

Меньше чем B1 (100 пар), потому что:
- Каждый case дороже в генерации — нужно `(cluster, existing_facts, gold_action)` triplet.
- LLM-classification на cluster-level быстрее сходится.

### Балансировка по target action

| Action | Доля | Rationale |
|---|---|---|
| ADD | 40% (~32 cases) | Преобладающий в реальности, после B1 dedup |
| REINFORCE | 15% (~12 cases) | Что прошло B1 — реальные дубли с разной формулировкой |
| UPDATE | 15% (~12 cases) | Карьера / переезды / смена статуса |
| DELETE | 10% (~8 cases) | Явные негации; редкие, но критичные |
| SKIP | 20% (~16 cases) | Hedged / низкокачественные — реальный mix |

### По complexity

| Difficulty | Доля | Описание |
|---|---|---|
| Easy | 40% | Прямое указание ("больше не работает в X" → DELETE) |
| Medium | 40% | Нужна логика ("устроился в Y" + existing "работает в X" → UPDATE если jobs не parallel) |
| Adversarial | 20% | High lexical overlap, неочевидный ответ; PAWS-style; мульти-параллельные jobs (B1 failure mode) |

### По языку

70% русский, 30% английский — соответствует production data BrainAI.

### Format (JSONL)

```jsonl
{
  "id": "c001",
  "cluster": {
    "items": [
      {"content": "I'm now at NewCo as CTO", "confidence": 0.9, "reinforcement_count": 2},
      {"content": "Moved to NewCo last month, CTO role", "confidence": 0.85, "reinforcement_count": 1}
    ],
    "memory_type": "semantic",
    "representative_content": "I'm now at NewCo as CTO",
    "max_reinforcement": 2,
    "avg_confidence": 0.875,
    "total_emotional_weight": 0.3,
    "any_correction": false
  },
  "existing_facts": [
    {"index": 1, "content": "works at Alles as CTO", "memory_type": "semantic", "valid_at": "2025-04-01", "confidence": 0.95},
    {"index": 2, "content": "lives in Moscow", "memory_type": "semantic", "valid_at": "2024-09-01", "confidence": 0.9},
    ...
  ],
  "gold_action": "UPDATE",
  "gold_target_index": 1,
  "gold_new_content": "works at NewCo as CTO",
  "gold_memory_type": "semantic",
  "topic": "work",
  "difficulty": "medium",
  "language": "en",
  "rationale": "Cluster явно говорит 'now' → UPDATE существующий факт о работе в Alles на NewCo."
}
```

Generate via Sonnet 4.5 prompt (~$1 cost). Spot-check 15-20 random cases manually before run.

---

## Гипотезы (sorted by priority — risk × impact)

### H1: Haiku 4.5 заменяет Sonnet 4.5 (3× cheaper)

**Statement:** Claude Haiku 4.5 на той же 5-action промт-структуре достигает `macro_f1 ≥ 0.78` и сохраняет `update_recall ≥ 0.85`, при `cost_per_cluster ≤ $0.0025` (3× дешевле Sonnet baseline).

**Why it matters:**
- B1 уже показал что Haiku хорош на 4-action (F1=0.976). 5-action лишь добавляет SKIP — должно деградировать незначительно.
- Самый прямолинейный win. Если работает — cuts $0.005/cluster × 20 clusters/run = $0.10/run × 1000 users = $100/нiчной cron сэкономлен.
- Native Anthropic tool-use, ZDR-headers — drop-in replacement.

**Eval protocol:**
- Same 80-100 case dataset.
- Run with the **exact** Phase 3 spec prompt (5-action, rules block, existing-facts top-15).
- Measure all 6 metrics.
- Cutoff: `macro_f1 ≥ 0.78 AND update_recall ≥ 0.85 AND delete_recall ≥ 0.85 AND cost ≤ $0.0025`.
- Compare side-by-side with Sonnet 4.5 (baseline H0).

**Estimated cost:** $0.25 (100 cases × $0.0025). Plus $0.75 for Sonnet baseline. **Total: $1.00**.

**Estimated time:** 25 min run + 15 min analysis. Aggregate ~1 hour.

**ROI:** $0.005/cluster savings → $30/year per active user (assuming ~50 consolidations/year × 50 clusters/run avg). **Highest ROI hypothesis.**

---

### H2: DeepSeek V3.2 заменяет Sonnet 4.5 (15× cheaper)

**Statement:** DeepSeek V3.2 на той же 5-action промт-структуре достигает `macro_f1 ≥ 0.75` и `update_recall ≥ 0.80` при `cost_per_cluster ≤ $0.0005` (15× дешевле Sonnet).

**Why it matters:**
- B-graph R2 уже выбрал DeepSeek как rerank winner (on par с Sonnet at 7× cheaper).
- 15× cost saving — game-changer для cron sweep экономики.
- **Главный риск**: JSON-output reliability. DeepSeek strict-mode работает, но менее зрело чем Anthropic. Multi-turn — слабое место (но у нас single-turn).

**Eval protocol:**
- Same dataset as H1.
- Use OpenRouter strict JSON mode (если поддерживается) или explicit schema.
- Track `parse_failure_rate` (доля респонсов где JSON не парсится — secondary metric).
- Cutoff: `macro_f1 ≥ 0.75 AND parse_failure_rate ≤ 5% AND cost ≤ $0.0005`.

**Estimated cost:** $0.05 (100 cases × $0.0005). **Total с buffer: $0.10**.

**Estimated time:** 30 min (включая возможные retries).

**ROI:** $0.007/cluster × 20 clusters × 1000 users = $140/нічной cron сэкономлено.

---

### H3: 4-action prompt (drop SKIP, rule-based pre-filter) на Haiku 4.5

**Statement:** Замена 5-action на **rule-based SKIP pre-filter + 4-action LLM** даёт:
- Coverage SKIP по правилам: `avg_confidence < 0.5 OR (all_items.is_hedged AND total_emotional_weight < 0.2)` → bypass LLM.
- Оставшиеся 4 action классифицируются Haiku.
- Expected: `macro_f1ʼ ≥ 0.82` (выше H1 за счёт упрощения), при `cost ≤ $0.0017` (Haiku × ~80% of clusters; SKIP pre-filter = 0).

**Why it matters:**
- Литература (Mem0, Zep) использует **4-action**. Наша 5-action — extension. Тест: оправдан ли он.
- Если SKIP-предfilter покрывает ≥30% случаев — снижает LLM call count → cost.
- **Главный риск**: rules могут пропустить SKIP-кейсы которые требуют context-понимания ("кстати вспомнил, кажется кто-то говорил..."). Тогда SKIP recall < 0.7.

**Eval protocol:**
- Implement rule-based SKIP detector в harness.
- Run на dataset.
- Track:
  - SKIP rule coverage (доля SKIP-cases которые поймал rule).
  - SKIP rule precision (доля cases где rule сказал SKIP, и это был SKIP).
  - LLM cost saved (доля cases которые не дошли до LLM).
  - 4-action LLM macro_f1 на остатке.
- Cutoff: `macro_f1 ≥ 0.78 AND skip_rule_precision ≥ 0.90 AND cost ≤ $0.0017`.

**Estimated cost:** $0.20 (100 cases × $0.002). **Total: $0.30**.

**Estimated time:** 1.5 hours (rule design + tuning + run).

**ROI:** Cost saving ~30% поверх H1, но реализация сложнее. Если H1 проходит cutoff — H3 second priority.

---

### H4: Cosine threshold 0.80 vs 0.85 vs 0.90 (clustering sensitivity)

**Statement:** Изменение clustering threshold существенно меняет cluster size distribution и downstream action accuracy. Тест:
- Threshold 0.80 → больше items в cluster → меньше clusters, но риск merge разнородных.
- Threshold 0.85 (baseline) → текущий выбор spec.
- Threshold 0.90 → меньше items в cluster → больше clusters, выше cost, но cleaner clusters.

Hypothesis: 0.85 — sweet spot. **Если 0.80 даёт +5% macro_f1 при +10% cost — switch worth it.** Если 0.90 даёт -5% cost при равном macro_f1 — switch worth it.

**Why it matters:**
- Сейчас 0.85 — guess из spec. Не валидировано.
- text-embedding-3-small имеет **сильно более низкие cosine** чем ada-002 — старые рекомендации по threshold не транслируются.
- **Главный риск**: "right" answer зависит от cluster composition в production data, не synthetic. Synthetic test — лишь approximation.

**Eval protocol:**
- Сгенерировать **alternative cluster set** на том же dataset с threshold ∈ {0.80, 0.85, 0.90}.
- Run Haiku 4.5 (winner of H1, если passes) на каждом.
- Track: avg_cluster_size, num_clusters, macro_f1, cost.
- Cutoff: best threshold выбирается по `macro_f1 - 0.5 * normalized_cost`.

**Estimated cost:** $0.50 (3 runs × ~$0.17). **Total: $0.60**.

**Estimated time:** 2 hours.

**ROI:** Если 0.90 win'нет — cuts ~10% cost (фewer clusters). Если 0.80 win'нет — повышает quality at marginal cost.

---

### H5: Without rules block in prompt (test if Haiku needs explicit rules)

**Statement:** Удаление "RULES" секции из 5-action prompt снижает `macro_f1` ≤ 5% но cuts ~30% input tokens (cost reduction).

**Why it matters:**
- Phase 3 spec prompt имеет 7 правил: parallel jobs, temporal cues, hedging, REINFORCE confidence, ADD self-contained, memory_type override, etc.
- Часть правил — workaround для B1 failure mode (UPDATE FP на parallel jobs). Возможно Haiku/Sonnet знают это intuit.
- **Главный риск**: parallel-jobs failure mode (из B1) реактивируется → UPDATE FP → critical errors.

**Eval protocol:**
- Two prompt variants: WITH rules (Phase 3 spec) и WITHOUT rules (только action descriptions + JSON schema).
- Run на Haiku 4.5 (или winner модели).
- Compare macro_f1, update_precision (parallel-job failure), cost.
- Cutoff: WITHOUT rules `macro_f1 - WITH rules macro_f1 ≥ -0.05 AND update_precision drop ≤ 5%`.

**Estimated cost:** $0.50 (2 prompt variants × $0.25 each).

**Estimated time:** 1 hour.

**ROI:** ~30% input tokens saved. На Haiku это $0.0007/cluster → ~10% total cost reduction. Lower priority than H1/H2.

---

### H6: Existing-facts context size: top-5 vs top-15 vs top-25

**Statement:** Top-5 existing facts вместо top-15 даёт:
- input tokens -50% → cost -30%
- Главный риск: пропуск REINFORCE target (если правильный target — 11-й).

Тест: **если top-5 дает `reinforce_recall ≥ 0.85` (всего на 5pp ниже top-15) — экономика worth it.**

**Why it matters:**
- 15 фактов × ~30 tokens = 450 input tokens — большая часть промта.
- Если top-5 покрывает 95% reinforce candidates (cosine-sorted) — overhead не оправдан.
- Сложность реализации: zero (просто параметр n).

**Eval protocol:**
- 3 variants: top-5, top-15, top-25.
- Run Haiku 4.5.
- Track: macro_f1, reinforce_recall (specifically), cost.
- Cutoff: `top-5 reinforce_recall - top-15 reinforce_recall ≥ -0.05 AND macro_f1 - top-15 macro_f1 ≥ -0.03`.

**Estimated cost:** $0.45 (3 runs × $0.15).

**Estimated time:** 45 min.

**ROI:** ~15% cost reduction если работает.

---

### H7: Entity normalizer Haiku → DeepSeek V3.2 (5× cheaper)

**Statement:** DeepSeek V3.2 на entity-extraction промпте Phase 3 spec'а достигает `entity_f1 ≥ 0.85` (vs Haiku baseline) при `cost ≤ $0.00005/call` (5× cheaper than $0.0003 Haiku).

**Why it matters:**
- EntityNormalizer вызывается на ADD/UPDATE — ~50% of clusters.
- B-graph V3 показал +32% retrieval-precision win от entity normalization → этот компонент критичен.
- DeepSeek V3.2 на short JSON extraction — стандартная задача, должен работать.

**Eval protocol:**
- Mini-dataset: 50 entity cases (mix: companies, projects, persons, places, no-entity).
- Gold canonical_entity + gold variants.
- Run Haiku и DeepSeek V3.2 на промте Phase 3.
- Metrics: entity_precision, entity_recall, variants_f1, cost.
- Cutoff: `entity_f1 ≥ 0.85 AND cost ≤ $0.00005`.

**Estimated cost:** $0.10 (50 cases × 2 models × ~$0.001 avg).

**Estimated time:** 45 min.

**ROI:** $0.00025/call × 10 calls/run × 1000 users = $2.5/нічного cron. Smaller win, but easy.

---

### H8: Action class распределение (descriptive, not prescriptive)

**Statement:** В realistic chat data after B1 dedup действия распределены **сильно skewed**:
- ADD: 40-50%
- REINFORCE: 10-20%
- UPDATE: 10-15%
- DELETE: 3-5%
- SKIP: 20-30%

Если данные подтверждают — **stratified test set обязателен** (иначе DELETE / UPDATE blind spot).

**Why it matters:**
- Если SKIP — 30% реально, то SKIP-pre-filter (H3) даёт огромный cost win.
- Если DELETE — 3%, то один failure тащит recall с 100% → 67%. Очень нестабильная метрика на small samples.
- **Это не competitive hypothesis** — это **calibration measurement**.

**Eval protocol:**
- Анализ синтетического dataset'а (control).
- Если есть production данные (Phase 2 ingest logs) — анализ real distribution.
- Если нет real data — fix синтетический dataset'а на 40/15/15/10/20.
- Doc'ed как "action_distribution.md" в эксп. директории.

**Estimated cost:** $0 (только анализ).

**Estimated time:** 30 min.

**ROI:** Calibration. Не immediate cost saving, но качество всех других hypotheses зависит от correctness распределения.

---

### H9: Llama 3.3 70B (free tier) для action classification

**Statement:** Llama 3.3 70B Instruct (free на OpenRouter) на 5-action промте достигает `macro_f1 ≥ 0.70` при `cost = $0`.

**Why it matters:**
- Если работает — **полностью free consolidation**. Game-changer для economics.
- Главный риск: function-calling reliability (Llama требует explicit JSON schema, без native tool-calling). B1 не тестировал Llama.

**Eval protocol:**
- 100-case dataset.
- Use explicit JSON schema in system prompt.
- Track parse_failure_rate (likely high).
- Cutoff: `macro_f1 ≥ 0.70 AND parse_failure_rate ≤ 10%`.

**Estimated cost:** $0 (free tier, with rate limit).

**Estimated time:** 1 hour (включая rate-limit waits, 200 RPD).

**ROI:** **Если passes** — bypass commercial API entirely. Если fail — closed.

**Caveat:** rate limit (200 RPD) делает невозможным production. Это purely "если бы". Но free experiment проверяет lower bound.

---

### H10: Qwen2.5 72B Instruct (multilingual edge для русского)

**Statement:** Qwen2.5 72B на русско-доминированной части датасета (51% русского в production) достигает `macro_f1` на ru-subset ≥ Haiku 4.5 на ru-subset, при `cost_per_cluster ≤ $0.0005` (5× дешевле Haiku).

**Why it matters:**
- Qwen — strong multilingual baseline, особенно на восточно-европейских языках.
- BrainAI production = 51% RU / 47% EN / 2% mixed (B1 dataset).
- Если Qwen лучше на RU — он мог бы быть **default для consolidation, а Haiku — fallback на EN**. Гибкая roting strategy.

**Eval protocol:**
- Same dataset (70% RU / 30% EN).
- Run Qwen2.5 72B and Haiku 4.5.
- Stratify metrics by language.
- Cutoff: `Qwen ru macro_f1 ≥ Haiku ru macro_f1 AND cost ≤ $0.0005`.

**Estimated cost:** $0.30 (Qwen) + reuse Haiku result from H1.

**Estimated time:** 45 min.

**ROI:** Если работает — language-routed model selection cuts ~50% cost on RU subset. Полезно, но complexity addition.

---

## Total cost & priority

### Cost summary

| Hypothesis | Cost | Time | Risk-adjusted ROI |
|---|---|---|---|
| H0 (Sonnet baseline) | $0.75 | — | mandatory baseline |
| **H1 Haiku 4.5** | $0.25 | 1h | ★★★ Highest — drop-in 3× cheaper |
| **H2 DeepSeek V3.2** | $0.10 | 30m | ★★★ Game-changer 15× cheaper |
| H3 4-action + SKIP rules | $0.30 | 1.5h | ★★ Combined cost win on top of H1 |
| H4 Cosine threshold | $0.60 | 2h | ★ Marginal, but cheap to run |
| H5 No rules block | $0.50 | 1h | ★ Marginal cost win |
| H6 Top-5 vs 15 vs 25 | $0.45 | 45m | ★★ Easy win if works |
| **H7 DeepSeek entity** | $0.10 | 45m | ★★ Easy & high impact |
| H8 Action distribution | $0 | 30m | calibration, not optional |
| H9 Llama 3.3 70B free | $0 | 1h | ★ "moonshot" — likely fails |
| H10 Qwen2.5 72B (RU) | $0.30 | 45m | ★ language-routing edge |

**Sum if ALL: $3.35 + buffer $1.00 = $4.35**. **Within $5 target, well under $10 cap.**

### Priority for B2 первого прогона (max $5)

**Tier 1 (must run, total $1.20):**
1. **H0** Sonnet baseline — обязателен для сравнения ($0.75)
2. **H1** Haiku 4.5 — highest ROI ($0.25)
3. **H8** Action distribution — calibration, free ($0)
4. **H2** DeepSeek V3.2 — game-changer test ($0.10)
5. **H7** Entity normalizer DeepSeek — easy win ($0.10)

**Tier 2 (если Tier 1 finished early, total $2.45):**
6. **H6** Top-5 vs 15 — easy win ($0.45)
7. **H3** 4-action + SKIP rules ($0.30)
8. **H10** Qwen multilingual ($0.30)
9. **H5** No rules block ($0.50)
10. **H4** Cosine threshold ($0.60)
11. **H9** Llama free moonshot ($0)

### Recommendation для B2

**Start with Tier 1 ($1.20)**. Это ~80% confidence что найдём cheaper-than-Sonnet replacement.

**Если H1 (Haiku) проходит cutoff** — adopt H1 immediately, run H7 для entity normalizer, остальные defer to B2.5 / Phase 4.

**Если H1 fails AND H2 (DeepSeek) fails** — это значит Sonnet действительно needed, и фокус смещается на H3 (упрощение prompt), H5 (rules block test), H6 (context size). Это будет vindicate Phase 3 spec.

**Если H2 passes но H1 fails** — switching на DeepSeek рискованно (JSON reliability). Run H1 with one prompt iteration first.

---

## Acceptance criteria для B2

После прогона должно быть:

- [ ] Dataset 80-100 cluster cases generated, spot-checked.
- [ ] Для каждой run-tested гипотезы есть `results/h{N}.json` с per-class metrics.
- [ ] `summary.csv` со всеми hypothesis × metric × verdict.
- [ ] `REPORT.md` с:
  - Decision (какой prompt + model для production Phase 3)
  - Verdict table
  - Failure mode analysis для winner'а
  - Action distribution (фактическое vs expected)
  - Cost projection с calibrated numbers
  - Recommendations для Phase 3 implementation (override Phase 3 spec модели если нужно)
- [ ] Total spend ≤ $5 (target) или $10 (cap).
- [ ] Ни одна гипотеза не deviated cost > 2× от estimate без объяснения.

---

## Связанные файлы

- `RESEARCH.md` — literature + competitor + model landscape (drives this file)
- `dataset_generator.py` (TODO) — Sonnet generator для cluster cases
- `dataset.jsonl` (TODO) — итоговый dataset
- `harness.py` (TODO) — runner всех hypotheses
- `approaches/h1_haiku.py` (TODO), `h2_deepseek.py`, ... — implementation per hypothesis
- `results/` (TODO) — results per hypothesis
- `REPORT.md` (TODO) — финальный отчёт после прогона

---

## Related work — что НЕ тестируем (явно out of scope)

- Embedding модель (зафиксировано Phase 2, B-graph)
- Clustering algorithm — greedy single-pass окей
- Advisory lock / pipeline / SkillMiner — infrastructure
- LLM-based skill mining (Phase 4)
- L2 retrieval pool (Phase 4)
- RL-based action learning (Memory-R1 — Phase 5+)
- Adaptive cosine threshold per memory_type (Phase 4)
- Per-tenant model overrides (Phase 5)

---

*Гипотезы зафиксированы 2026-04-26. Решения по адаптации Phase 3 spec — после прогона эксперимента, не до.*
