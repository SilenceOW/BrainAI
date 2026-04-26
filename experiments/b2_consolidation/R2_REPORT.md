# B2 Consolidation — Round 2 Report

> **Эксперимент:** валидация / refute гипотез из R1 (R1 winner H3 — кандидат, не решение).
> **Дата:** 2026-04-26
> **R2 бюджет:** cap $1.50, target $1.00 → **spent $0.7529** (50% of cap)
> **Cumulative R1 + R2:** ≈ $1.57 + $0.75 = **≈ $2.32** (cap $5)
> **Статус:** findings — НЕ финальные решения. Phase 3 spec НЕ обновляется до уточнения.

---

## 1. Что R1 сказал и что осталось неясно

R1 предложил кандидата H3 (rule-SKIP + Haiku 4-action) с macroF1 0.729, но **рубрика отвергла его** из-за `delete_recall = 0.000` (10/10 DELETE → UPDATE). Все 4 LLM-варианта показали ту же картину; только Sonnet иногда (1/10) брал DELETE. Открытые вопросы перед R2:

1. **DELETE→UPDATE — это vocab issue, prompt issue, или semantic blur?**
2. **Rule-SKIP precision = 1.000 в R1 — выдержит ли это adversarial-стресс?**
3. **Помогает ли Sonnet escalation cascade?**

---

## 2. R2 hypotheses chosen + rationale

| ID | Что тестируем | Бюджет | Rationale |
|----|---------------|--------|-----------|
| **R2.H1** | Sonnet 4.5 + DELETE → RETRACT rename | $0.50 | Cleanest test of vocab axis. Sonnet был единственным с del_recall>0 в R1; если rename помогает Sonnet, vocab — главная причина. |
| **R2.H2** | Adversarial SKIP rule eval (no LLM) | $0.00 | R1 заявил "100% rule precision" на легких 20 SKIP. Здесь стрессим: hypotheticals/sarcasm с высокой conf, factual content с низкой conf+hedge. Самый дешёвый и самый информативный тест. |
| **R2.H3a** | Haiku → Sonnet cascade @ self_conf<0.5 | $0.12 | Если Haiku знает когда не уверен, дешёвая escalation поднимет del_recall без переплаты Sonnet. |
| **R2.H3b** | Haiku → Sonnet cascade @ self_conf<0.7 | $0.12 | Чувствительность к threshold. |

**Чего НЕ запускали (и почему):**
- R2.H1' (few-shot DELETE on Sonnet) — отложено, R2.H1 выбран как чище isolating vocab-only.
- R2.H4/H5 (top-k existing facts, drop rules block) — менее информативны для основного открытого вопроса (DELETE).

Total estimated $0.74; actual $0.7529.

---

## 3. R2 results table

| ID | n | macro_F1 | acc | UPD-r | DEL-r | REINF-p | $/cluster | p95 ms | GOOD | Verdict |
|----|---|----------|-----|-------|-------|---------|-----------|--------|------|---------|
| **R2.H1 Sonnet+RETRACT** | 100 | **0.930** | **0.940** | 1.000 | **0.800** | **1.000** | $0.00509 | 3666 | 3/6 | REJECTED* |
| R1 H0 Sonnet (baseline) | 100 | 0.744 | 0.850 | 1.000 | 0.100 | 0.933 | $0.00497 | 3691 | 2/6 | REJECTED |
| **R2.H3 cascade @ 0.5** | 100 | 0.735 | 0.880 | 0.933 | 0.000 | 1.000 | $0.00122 | 2914 | 3/6 | REJECTED |
| **R2.H3 cascade @ 0.7** | 100 | 0.735 | 0.880 | 0.933 | 0.000 | 1.000 | $0.00122 | 2690 | 3/6 | REJECTED |
| R1 H3 Haiku 4-action (R1 candidate) | 100 | 0.729 | 0.870 | 0.933 | 0.000 | 1.000 | $0.00110 | 2485 | 3/6 | REJECTED |

\* R2.H1 хит two GOOD-OK границы (`mean_cost_per_cluster=0.005091` чуть выше OK $0.005, `delete_recall=0.800` чуть ниже GOOD 0.85). Технически рубрика всё ещё отвергает, но **накрытый "delete_recall" gap двигается с -82% от GOOD до -6%**.

| ID | Result |
|----|--------|
| **R2.H2 Adversarial SKIP rule** | n=40 (15 Tier A trivial + 25 Tier B harder/adversarial). **Precision=0.750, Recall=0.750, F1=0.750**. 5 false-positives + 5 false-negatives, все на Tier B. Tier A: 100% perfect (15/15). Tier B (включая 10 adversarial-against-rule cases): 0 TP / 5 FP / 15 TN / 5 FN. |

---

## 4. Key findings (ответы на R1 open questions)

### 4.1 DELETE: was it vocab, prompt, or semantic blur?

**Verdict: ≈80% vocab, ≈20% semantic blur. Prompt clarity is NOT the bottleneck.**

Доказательства:

| Setup | DELETE recall | Δ vs R1 H0 |
|-------|---------------|-----------|
| R1 H0 (Sonnet, label=DELETE, 5-action) | 0.100 (1/10) | baseline |
| R2.H1 (Sonnet, label=RETRACT, 5-action) | **0.800 (8/10)** | **+0.70** |

Single-axis change (только переименование DELETE→RETRACT в action enum + одно слово в правиле). +70 percentage points в delete_recall — **самый сильный эффект, который мы видели в любом R1/R2 эксперименте**.

Что это значит:
1. **Vocab — основной фактор.** Слово "DELETE" вызывает у LLM ассоциацию с "удалить из БД" → модель выбирает мягче (UPDATE). "RETRACT" = "отозвать утверждение" — естественная семантика для сообщений типа "пользователь больше не работает в X".
2. **Prompt-clarity не была проблемой.** Описание DELETE в R1 H0 уже было точным: "cancels existing memory #N (the old fact was wrong or was retracted, no replacement)". Изменение только метки даёт +70pp — описание не было слабым звеном.
3. **Остаются 2/10 — semantic blur.** R2.H1 пропустил `c064` (moved from Portland — Sonnet написал UPDATE с "moved away") и `c076` (stopped drinking coffee — Sonnet выбрал UPDATE с "больше не пьёт кофе"). Это кейсы где cessation сама по себе — фактическое содержание, и Sonnet решает её сохранить как UPDATE с описательным `new_content`. Это **не вытекает из vocab — это свойство задачи**.

**Implication:** "vocabulary fix" — главное направление. Даже если оставить 5-action vocab + переименовать DELETE→RETRACT, Sonnet даст delete_recall ≥ 0.80. Альтернативно: drop DELETE (4-action) + post-hoc негативный регекс — раздельная история.

### 4.2 Does rule-based SKIP hold on adversarial?

**Verdict: NO. Drops from F1=1.000 (R1 easy SKIP) to F1=0.750 on adversarial.**

Detailed breakdown (40 cases — 15 Tier A trivial + 25 Tier B harder):

- **Tier A (15 cases — easy SKIP, как в R1):** P=R=F1=1.000. Подтверждает R1 result.
- **Tier B (25 cases):**
  - 15 negative-control (factual non-SKIP) → 15/15 TN. Rule не срабатывает на чистый factual content.
  - 5 adversarial gold-SKIP (hypotheticals/sarcasm/gossip с high stated conf, no hedge tokens) → **0 TP / 5 FN**. Rule пропускает их полностью.
  - 5 adversarial gold-non-SKIP (factual content с extractor-undermined conf <0.5) → **0 TN / 5 FP**. Rule false-fires из-за `avg_conf<0.5` хотя факт реальный (e.g. "I think I started at Google last Monday" — gold ADD).

**Implication:** rule-based SKIP — **не безопасный single-source-of-truth pre-filter**. Working только если:
1. Extractor (Phase 1) калибрует confidence корректно (hedged statement → low conf, factual → high conf). На наших R1 синтетических данных это так. На adversarial — нет.
2. Hedge token coverage достаточный. Текущие patterns не ловят hypothetical conditional ("if I were", "если бы"), aspirational ("wish", "хотел бы"), sarcasm с no-hedge явно.

В production это означает risky deployment: **либо принять ~25% rule precision drop на adversarial cases, либо не использовать rule alone**. Возможные fixes:
- (a) Расширить hedge-list → "if I", "if I were", "wish", "I would", "хотел бы", "если бы".
- (b) Использовать LLM gate для negative cases (когда rule говорит SKIP — verify через cheap LLM call).
- (c) Принять rule только для high-confidence-trivial cases (e.g. avg_conf < 0.4) и пропускать к LLM всё что в [0.4, 0.7] zone.

**Risk:** в R1 H3 adopted this rule. Если он deployed без stress-test, ~25% adversarial false-positive rate означает что real factual content (cessation events, life updates) будет тихо отброшен.

### 4.3 Does escalation cascade beat single-model?

**Verdict: NO — cascade as designed never fires. Haiku is overconfident.**

Numbers:
- Haiku self_conf distribution на 80 non-rule-skipped cases: **min=0.78, max=0.94, mean=0.89**. **Никогда не уходит ниже 0.7.**
- Cascade @ 0.5 threshold: 0/100 escalations. Cost = $0.00122/cluster (≈ same as R1 H3).
- Cascade @ 0.7 threshold: 0/100 escalations. Те же цифры.
- DELETE cases — все 10 misclassified, и все с self_conf 0.87-0.94. **Модель уверенно неправильна.**

**Implication:** self-reported confidence на 4-action prompt — uncalibrated signal. Escalation как мы её определили — мёртва.

Альтернативные дизайны для R3:
- (a) **External heuristic trigger:** escalate если cluster содержит negation cues ("больше не", "stopped", и т.д.) AND нет явного match для UPDATE. Это ловит DELETE-подобные кейсы детерминированно.
- (b) **Confidence calibration via temperature or chain-of-thought.** Force Haiku к рассуждению о sources of doubt прежде чем cвозвращать confidence.
- (c) **Model disagreement trigger:** run Haiku + DeepSeek в параллели; escalate в Sonnet только при disagreement. Но это удваивает стоимость на каждом cluster.
- (d) **Drop the cascade** — если vocab fix (R2.H1) даёт del_recall=0.80 у Sonnet, может вообще не нужно cascade.

---

## 5. Что осталось неясным (feeds R3)

1. **Haiku 4.5 + RETRACT rename без cascade.** Дала ли rename такой же boost у Haiku, как у Sonnet? Если да — H3 c новым vocab может ≥0.95 macroF1 за $0.0011/cluster. Это NOT-tested в R2.
2. **2 remaining DELETE errors в R2.H1.** Они genuine semantic blur — нужно ли вообще пытаться их fixить, или принять как irreducible 2% floor?
3. **Hedge dictionary expansion** — насколько улучшит rule precision на adversarial. Не тестировано.
4. **Drop rules block (R1 §H5).** Не нужно ли в R3 проверить, что rules-block в prompt действительно вносит value (B1 winner был без rules).
5. **Top-5 vs top-15 existing facts (R1 §H6).** Не тестировано в R2.
6. **DeepSeek RU weakness.** Не тестировано (Qwen 2.5 72B был proposed но не запущен).

---

## 6. Cumulative spend (R1 + R2)

| Round | Sub-total | Budget cap |
|-------|-----------|------------|
| R1 (harness only) | $0.8063 | $5.00 |
| R1 (incl. dataset gen Sonnet ~$0.76) | ≈ $1.57 | — |
| R2 (harness only) | $0.7529 | $1.50 |
| R2 (no extra dataset gen — adversarial generated programmatically, $0) | $0.7529 | — |
| **Cumulative est** | **≈ $2.32** | $5.00 |

Headroom для R3: ≈ **$2.68** (54% unused).

---

## 7. R3 recommendations (top candidates)

### Priority 1: validate Haiku + RETRACT (cheap, high-information)

**R3.H1:** Run Haiku 4.5 + 5-action with RETRACT rename, same dataset.
- **Cost est:** $0.14 (R1 H1 cost).
- **Expected:** if delete_recall ≈ 0.80 (matches Sonnet+RETRACT), then **H3-with-RETRACT** is likely macroF1 ≥ 0.93 at $0.0011/cluster. This would be the single most important Phase 3 candidate.
- **Why first:** the cheapest test that can decide whether R2.H1's win is model-specific or vocab-specific.

### Priority 2: External-trigger escalation cascade

**R3.H2:** Re-do cascade but escalation trigger = regex match on negation cues OR LLM action == UPDATE with target_index AND new_content semantically negates target. Pure rule, no LLM self_conf.
- **Cost est:** $0.30 (Haiku always + Sonnet on ~10% of cases).
- **Expected:** if it catches the DELETE→UPDATE confusion deterministically, cascade works.

### Priority 3: Hedge dictionary expansion + adversarial re-test

**R3.H3:** Expand hedge regex with `if I (were|had|was|could)`, `wish`, `would`, `хотел бы`, `если бы`, etc. Re-run R2.H2 adversarial SKIP eval. Measure precision/recall recovery.
- **Cost:** $0 (no LLM).
- **Expected:** F1 from 0.75 → 0.85+. Worth doing before cementing rule into Phase 3.

### Priority 4 (optional): Top-K existing facts ablation

**R3.H4:** R1 H3 with top-5 vs top-15 existing facts (proposal in R1 HYPOTHESES.md §H6).
- **Cost:** $0.20.
- **Expected:** marginal cost win if reinforce_recall holds.

### Total R3 budget estimate (priorities 1-3): $0.44 — well within $2.68 headroom.

---

## 8. Open questions for human (max 3)

1. **Phase 3 spec change scope.** R2.H1 strongly suggests RETRACT rename works. Do you want R3 to validate Haiku+RETRACT first (Priority 1), or are you ready to fold "rename DELETE→RETRACT" into spec on Sonnet evidence alone? (Recommendation: validate Haiku — cheap, eliminates uncertainty.)
2. **Adversarial SKIP rule risk.** Rule precision = 0.75 on adversarial. Are you OK shipping rule-based SKIP if we expand the hedge dictionary (R3.H3) but residual adversarial precision is, say, 0.85, knowing real factual content can still be silently dropped at ~10-15% rate? Or do you want a defensive design (e.g., LLM-verify low-conf SKIPs)?
3. **Cascade — drop or redesign?** Self-reported confidence is dead. Want to invest R3 budget into external-trigger cascade (Priority 2), or treat cascade as definitively rejected for v0.2?

---

## 9. R2 file deliverables

- `experiments/b2_consolidation/R2_REPORT.md` (this file)
- `experiments/b2_consolidation/dataset_adversarial_skip.jsonl` (40 cases)
- `experiments/b2_consolidation/adversarial_skip_generator.py`
- `experiments/b2_consolidation/approaches/r2_h1_sonnet_retract.py`
- `experiments/b2_consolidation/approaches/r2_h2_adversarial_skip.py`
- `experiments/b2_consolidation/approaches/r2_h3_escalation.py`
- `experiments/b2_consolidation/harness_r2.py`
- `experiments/b2_consolidation/results/r2_h1_sonnet_retract.jsonl` + `_metrics.json`
- `experiments/b2_consolidation/results/r2_h3_escalation_05.jsonl` + `_metrics.json`
- `experiments/b2_consolidation/results/r2_h3_escalation_07.jsonl` + `_metrics.json`
- `experiments/b2_consolidation/results/r2_h2_adversarial_skip.jsonl` + `_summary.json`
- `experiments/b2_consolidation/results/summary.csv` — augmented with R2 rows

**R2 findings are data, not decisions.** Phase 3 spec untouched per user instruction.

---

*Round 2 завершён 2026-04-26. Все цифры — синтетический dataset, mid-fidelity. Phase 4 production data validation остаётся priority перед любым Phase 3 spec lock.*
