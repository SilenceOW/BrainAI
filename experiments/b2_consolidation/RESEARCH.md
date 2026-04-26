# B2 Consolidation — Research Brief

> **Эксперимент:** какой подход к L2 → L3-L6 consolidation использовать в production v0.2 (Phase 3 ConsolidatorService).
> **Дата:** 2026-04-26
> **Статус:** research before hypothesis design — драйвер для эксперимента, не финальный отчёт.

---

## 1. Goal

Phase 3 spec предполагает Sonnet 4.5 для 5-action conflict resolution (REINFORCE / ADD / UPDATE / DELETE / SKIP) + Haiku 4.5 для entity normalization. Это даёт ≈$0.008/cluster и $0.15-0.30/user-batch. **Ничего из этого не валидировано экспериментально** — мы взяли цифры из дизайн-сессии. Цель research: понять что говорит наука и индустрия про:

1. Можно ли заменить Sonnet 4.5 на cheaper model (Haiku 4.5, DeepSeek V3.2, Llama 3.3 70B, Qwen, GPT-4o-mini) **без потери качества** на 5-action классификации?
2. Оптимален ли prompt с 5 действиями? Может ли 3-action / 4-action работать лучше?
3. Правильный ли threshold cosine ≥ 0.85 для clustering на text-embedding-3-small?
4. Стоит ли вообще делать entity normalization на Haiku — может regex/SLM хватит?
5. Какое реальное распределение действий в production chat data? Если 80% = SKIP, то экономика спецификации сильно сдвигается.

Конечный output этого документа — материал для **HYPOTHESES.md**, а не decision.

---

## 2. Scientific Literature Review

### 2.1 Memory consolidation in LLM agents

| Paper | Year | Key finding for B2 |
|---|---|---|
| **Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory** ([arXiv:2504.19413](https://arxiv.org/abs/2504.19413)) | 2025 | **4-action prompt** (ADD / UPDATE / DELETE / NOOP) на **GPT-4o-mini**. Рапортует +26% LLM-as-judge vs OpenAI assistants, 91% lower p95, 90% token savings. Использует function-calling для tool dispatch. Не публикует распределение действий. **B1 уже подтвердил мощь этого prompt-style** — F1=0.976 на Haiku. Но это для **single-fact extraction**, не для cluster-level решений в Phase 3. |
| **Zep: A Temporal Knowledge Graph Architecture for Agent Memory** ([arXiv:2501.13956](https://arxiv.org/abs/2501.13956)) | 2025 | **Bitemporal graph** (event time + ingestion time) с LLM-based conflict detection. Использует **gpt-4o-mini** для graph construction. На LongMemEval: 71.2% (gpt-4o), бьёт MemGPT и Mem0 на temporal tasks. Conflict resolution: новый edge → LLM сравнивает с existing → инвалидирует через `tinvalid` (не удаляет). Подтверждает наш bitemporal дизайн в Phase 3. |
| **A-MEM: Agentic Memory for LLM Agents** ([arXiv:2502.12110](https://arxiv.org/abs/2502.12110)) | 2025 | **Zettelkasten-style** linking: каждый memory note содержит keywords + tags + context, новые memories обновляют старые через "memory evolution". Тестировано на 6 foundation models, рапортует SOTA, но **не даёт breakdown по моделям**. B1 на нашем датасете дал F1=0.628 для упрощённой реализации — значит, наивная aрифметическая смесь не работает, нужна learned representation. |
| **MemGPT: Towards LLMs as Operating Systems** ([arXiv:2310.08560](https://arxiv.org/abs/2310.08560)) | 2023 | Self-editing memory: `memory_replace`, `memory_insert`, `memory_rethink`, `archival_memory_insert`. Прямого 5-action prompt нет — модель сама решает какую функцию вызвать. **Letta** (формальный наследник) не публикует LongMemEval scores; есть только community-репорты ~83.2%. |
| **MemoryBank: Enhancing LLMs with Long-Term Memory** ([arXiv:2305.10250](https://arxiv.org/abs/2305.10250)) | 2023 | Ebbinghaus-curve forgetting: каждый memory имеет `S` (strength), increment при recall, exp-decay по времени. **Не делает 5-action классификацию** — просто decay/reinforce. Этот механизм частично присутствует в нашем Phase 3 через `reference_count` и `last_referenced`. |
| **Generative Agents: Interactive Simulacra of Human Behavior** (Stanford, 2023) | 2023 | "Reflection" триггер: когда сумма importance > threshold, агент синтезирует higher-level insights. Retrieval = recency + importance + relevance (нормализованные). Подтверждает наш sort by `max_reinforcement DESC` для cluster prioritization. |
| **Memory-R1** ([arXiv:2508.19828](https://arxiv.org/abs/2508.19828)) | 2025 | RL-trained agent для memory ops (PPO/GRPO на ADD/UPDATE/DELETE/NOOP). Outcome-driven learning. **Out of scope для v0.2** — нет budget'а на RL training, но подтверждает что 4-action — стандарт индустрии. |
| **Reflective Memory Management for Long-term Personalized Dialogue Agents** ([ACL 2025](https://aclanthology.org/2025.acl-long.413.pdf)) | 2025 | Двухуровневая система: short-term + long-term, с reflection-based consolidation. Не привязано к конкретной model. |

### 2.2 Conflict resolution в knowledge graphs

| Source | Key finding |
|---|---|
| **Knowledge Fusion / KG Survey** ([arXiv:2510.20345](https://arxiv.org/html/2510.20345v1)) | Стандартный пайплайн KG fusion: extract → normalize → match → resolve conflicts. **Каскадирование** small + large LLM работает: small для filtering, large только для ambiguous. |
| **LEMONADE** | Lightweight SLM trained by LLMs достигает ~10× faster inference при +4.4 F1 over baselines. Подтверждает: cheaper model + smart prompt > expensive model + naive prompt. |
| **EARAG** (entity alignment RAG) | Dual-support conflict detection: rule-based similarity + structure-based topology, finally LLM-assisted resolution. SOTA accuracy + interpretability. Аналог нашего hybrid embedding gate + LLM в Phase 3. |
| **Entity Matching using LLMs** ([arXiv:2310.11244](https://arxiv.org/pdf/2310.11244)) | Best fine-tuned Llama3.1 / GPT-mini выходит на +1-10% F1 поверх zero-shot GPT-4. Значит **на entity-related tasks small model + minor tuning может побить large model**. Без tuning — наоборот. |

### 2.3 Action-based memory updates — что уже валидировано

| System | Action schema | Model | Result |
|---|---|---|---|
| Mem0 | ADD / UPDATE / DELETE / NOOP (4) | GPT-4o-mini | LongMemEval: ~49% (single-fact) |
| Zep / Graphiti | INVALIDATE по timestamp + LLM compare | gpt-4o-mini + BGE-m3 embed | LongMemEval: 63.8-71.2% |
| MemGPT/Letta | core_memory_append / archival_memory_insert / memory_replace (multi-tool) | varies | LongMemEval (community): ~83% |
| **B1 winner (наше)** | NOOP/ADD/UPDATE/DELETE → mapped to REINFORCE/NEW/CONTRADICT | Haiku 4.5 | F1=0.976 на нашем 100-пар датасете |

**Ключевой инсайт:** ни один из открытых конкурентов (Mem0, Zep, A-MEM) **не использует 5-action**. Все используют **4-action**. Phase 3 spec добавил SKIP как 5-е действие — это наша новинка, не вычитанная из литературы.

→ **Hypothesis seed:** возможно SKIP можно вынести в pre-filter (rule-based: emotional_weight < 0.2 + confidence < 0.6 → SKIP без LLM call).

### 2.4 Embedding similarity thresholds для clustering

- **text-embedding-3-small** даёт **сильно более низкие cosine** чем старые модели (ada-002). 0.85 на 3-small ≈ 0.95 на ada-002.
- Общепринятый threshold для near-identical paraphrases: 0.85-0.90 на 3-small, 0.95+ на ada-002.
- **Calibration рекомендуется на real labelled pairs** — фиксированный threshold даёт false positives на коротких текстах с общими токенами.
- На 100-пар B1 датасете adversarial subset (PAWS-style) имел cosine 0.85+ при разных истинных метках — что подтверждает: **0.85 не достаточно для отличить REINFORCE от CONTRADICT**, но достаточно чтобы кластер всех реально-похожих.

→ **Hypothesis seed:** для clustering (а не для action classification) 0.85 — нормально. Для **финальной decision** (REINFORCE vs UPDATE) embedding-only ломается на adversarial — это уже установлено в B1.

---

## 3. Direct Competitor Analysis

### 3.1 Mem0

- **Архитектура**: extraction phase (pull facts from message) + update phase (4-action на existing). Tool-call, function-calling схема.
- **Default model**: GPT-5-mini (по их свежей доке) — раньше gpt-4o-mini. **Не разделяют extraction vs update phase model** — оба на одном.
- **Action schema**: ADD / UPDATE / DELETE / NOOP. **Не SKIP** — спорные кейсы становятся NOOP.
- **Известная проблема**: GitHub issue #4573 — audit 10134 mem0 entries показал **97.8% — junk**. Quality memory layer requires careful extraction prompts (хороший urok для нашей B1 + B2).
- **Cost**: рапортуют 7k tokens/conversation на average для memory layer (vs 26k для full-context).
- **Что мы можем взять**: 4-action prompt validated, function-calling reliable on GPT-4o-mini class.

### 3.2 Zep / Graphiti

- **Архитектура**: bitemporal knowledge graph, edges с (t_valid, t_invalid, t_created, t_expired). Conflict resolution = LLM сравнение нового edge с semantically related → invalidate, не delete.
- **Default model**: gpt-4o-mini для graph construction, BGE-m3 для embed.
- **Action schema**: фактически 2-3 действия на edge (CREATE / INVALIDATE / IGNORE). Без явного UPDATE — instead создают новый edge + invalidate старый (что эквивалентно нашему UPDATE через `evolved_from`).
- **Cost claims**: бенчмарки показывают **~2.6s latency vs 29s vanilla full-context**.
- **Что мы можем взять**: bitemporal model (already в Phase 3), pattern "invalidate vs delete" уже у нас (UPDATE = INSERT new + invalidate old).

### 3.3 Letta (formerly MemGPT)

- **Архитектура**: in-context core memory + archival (vector DB) + recall (chat history). Self-editing через function calls.
- **Default model**: variable, поддерживает любой function-calling LLM. Community использует GPT-4 / Claude / Llama.
- **Action schema**: множество tools (memory_replace, memory_insert, memory_rethink, archival_memory_insert, archival_memory_search, conversation_search, ...). **НЕ batch action classification** — модель решает per-message что вызвать.
- **Что мы можем взять**: pattern "agent decides at message-level when to write memory". Сильно отличается от нашей batch-consolidation модели.

### 3.4 A-MEM

- **Архитектура**: каждый memory = note с keywords + tags + context. Новые memories через ChromaDB similarity находят родственные → создают links → возможно update метаданных.
- **Default model**: не привязано, но в коде по умолчанию **gpt-4o-mini**.
- **Action schema**: фактически только ADD + LINK. Нет explicit UPDATE/DELETE.
- **Что мы можем взять**: structured attributes (canonical_entity, entity_variants — мы уже делаем). Memory-evolution loop — **возможно интересно для Phase 4**.

### 3.5 Cognition Devin

- **Memory architecture**: они тестировали memory systems для Devin, но **в production не используют persistent memory layer**. Полагаются на (1) Sonnet 4.5 self-context-management, (2) DeepWiki индексирование репозиториев каждые ~2 часа, (3) Playbooks (custom system prompts).
- **Цитата из их блога**: "memory systems were useful only when explicitly directed... less effective than our existing memory systems".
- **Что мы можем взять**: подтверждение что **infrastructure-level memory ≠ in-context state management**. Они решают вторую задачу. BrainAI решает первую — это разные ниши.

### 3.6 ChatGPT memory feature (OpenAI)

- **Архитектура (по reverse-engineering)**: Saved memories (explicit user-controlled) + Chat history reference (implicit). Извлечение через extraction prompt на каждое сообщение, store в "model set context".
- **Известно**: extraction promp короткий, в формате `"User: <message>\nDoes this message contain personalizable facts? If so, extract them."`. Storing на server-side, нет публичного API.
- **Action schema**: фактически ADD-only. Update = пользователь explicit через memory tab. Нет automatic conflict resolution в публичной версии.
- **Что мы можем взять**: подтверждение что для consumer-grade memory достаточно ADD + manual edit. Но для B2B AI-tutor / companion — этого мало (наша гипотеза).

### 3.7 Anthropic memory (через Claude memory)

- Anthropic launched Claude memory tool 2025. Limited public details. Известно что:
  - Используется Claude itself для extraction.
  - Поддерживается export/import через "extraction prompt" trick (которому Anthropic выпустила helper для миграции с ChatGPT).
- Не публикуют action schema, action distribution, или per-model cost.

### 3.8 Бенчмарки competitors на LongMemEval

| System | Score | Model used |
|---|---|---|
| Vanilla full-context | 60.2% | gpt-4o |
| Mem0 | 49.0% | gpt-4o-mini |
| Mem0 with graph | ~50% | gpt-4o-mini |
| Zep / Graphiti | 71.2% | gpt-4o-mini |
| Letta (community) | ~83.2% | varies |
| TiMem | 76.88% | gpt-4o-mini |
| EverMemOS | 83.0% | varies |
| MemPalace | 96.6% | varies |

**Sonnet ниодним из них не используется**. Стандарт = gpt-4o-mini class. Это сильный signal что **Sonnet 4.5 для consolidation — overkill** относительно индустрии. Подтверждение нужно тестом.

---

## 4. Indirect Competitor Analysis

### 4.1 LangChain / LangGraph memory

- ConversationBufferMemory, ConversationSummaryMemory, VectorStoreRetrieverMemory — все ad-hoc, без auto-consolidation.
- No conflict resolution.
- LangGraph store API: KV-only, нет semantic merge.
- → не competitor для BrainAI на уровне фич; competitor на уровне DX (если developer хочет dead-simple).

### 4.2 LlamaIndex memory

- Generation 1: ChatMemoryBuffer (raw history).
- Generation 2: pluggable MemoryBlock (FactExtractionMemoryBlock, StaticMemoryBlock, VectorMemoryBlock) backed by SQLite.
- **Hard limits**: vector similarity only, no KG, no entity resolution.
- → similar story: no production-grade auto-consolidation.

### 4.3 Diffbot Knowledge Graph

- Industrial KG provider, automated entity resolution и conflict resolution на КГ-scale.
- Используют hybrid: rule-based для high-confidence merge, LLM для ambiguous.
- Не публикуют конкретные модели/cost. Их target — enterprise KG construction, не personal memory.

### 4.4 Neo4j fusion patterns

- "Match on key + merge properties" — стандартный Cypher pattern.
- Conflict resolution = developer-defined rules (latest wins / max-confidence wins / explicit fork).
- LLM-based fusion: Neo4j blogposts рекомендуют smaller LLM (~13B-class) + structured prompt.

### 4.5 ReasoningBank (Google Research)

- Recent (2025): "agents learning from experience" — memory of failed/successful actions, indexed by task signature.
- Не conflict-resolution focused, скорее retrieval-augmentation на основе past experience.
- Подтверждает: industry двигается к **task-level memory / skill mining** — это наш Phase 4 SkillMiner.

---

## 5. Model Landscape (April 2026)

Цены берутся из OpenRouter и официальных provider docs, проверены на 2026-04-26.

### 5.1 Sonnet alternatives для action classification

| Model | Input $/1M | Output $/1M | Per-classify cost (1500 in / 200 out) | Vs Sonnet | Notes |
|---|---|---|---|---|---|
| **Sonnet 4.5** (baseline) | $3.00 | $15.00 | **$0.0075** | 1× | Phase 3 spec choice. Long-form reasoning, hardest to beat on adversarial. |
| **Haiku 4.5** | $1.00 | $5.00 | **$0.0025** | 0.33× | B1 winner на extraction (F1=0.976). Reliable function-calling. **Лидер по cost-per-quality**. |
| **DeepSeek V3.2** | $0.27 | $0.41 | **$0.000485** | 0.065× (15× cheaper) | LongMemEval: AIME 93%, MMLU-Pro 85%. **Function-calling reliable но не такой стабильный как Anthropic**. У B-graph R2 был выбран как rerank winner. |
| **DeepSeek V3.2 Exp** | $0.27 | $0.41 | $0.000485 | 0.065× | То же что V3.2. |
| **DeepSeek V3.1** | $0.15 | $0.75 | $0.000375 | 0.05× | Старый V3, дешевле V3.2. |
| **Llama 3.3 70B Instruct** | $0.10 | $0.32 | $0.000214 | 0.029× (35× cheaper) | Function-calling требует explicit JSON schema в prompt — менее reliable чем native tool-calling. **+free tier с rate limit 200/day** для prototype. |
| **Llama 3.3 70B (free)** | $0 | $0 | $0 | free | 20 RPM, 200 RPD. Подходит для experiment, не для production. |
| **Llama 4 Scout / Maverick** | (free) | (free) | $0 | free | Аналогичный rate limit. Larger context. |
| **Qwen2.5 72B Instruct** | $0.12 | $0.39 | $0.000258 | 0.034× | Сильна на multilingual (важно для нас — русский!). Function-calling decent. |
| **Qwen3.6 Plus** | $0.325 | $1.95 | $0.000877 | 0.117× | Newer, более capable. |
| **GPT-4o-mini** | $0.15 | $0.60 | $0.000345 | 0.046× | Mem0 / Zep / A-MEM industry standard. Function-calling native. |
| **GPT-5-mini** (новый default mem0) | $0.20 | $1.25 | $0.000550 | 0.073× | Чуть дороже GPT-4o-mini, выше quality по дефолту. |
| **Gemini 2.5 Flash** | $0.30 | $2.50 | $0.000950 | 0.127× | Долгий context (1M). Reasonable function calling. |
| **Gemini 2.5 Flash Lite** | ~$0.10 | ~$0.40 | $0.000230 | 0.031× | Ультра-дешёвый Google option. |
| **GLiNER (open-weights NER)** | (self-hosted) | (self-hosted) | ~$0 при self-host | n/a | **Только для entity normalization, не для action classification.** Альтернатива Haiku в EntityNormalizer. |

### 5.2 Entity normalizer alternatives (currently Haiku 4.5)

| Model | Per-norm cost (~150 in / 30 out) | Vs Haiku |
|---|---|---|
| **Haiku 4.5** (baseline) | $0.0003 | 1× |
| DeepSeek V3.2 | $0.000053 | 0.18× |
| Llama 3.3 70B | $0.0000252 | 0.084× |
| Qwen2.5 72B | $0.0000297 | 0.099× |
| GPT-4o-mini | $0.0000405 | 0.135× |
| Gemini Flash Lite | ~$0.000027 | 0.09× |
| **GLiNER (self-host)** | ~$0 | 0× | requires deploying small model on infra |
| **Regex / token-rule based** | $0 | 0× | works for canonical_entity in 60-80% cases (B-graph baseline) |

### 5.3 Embedding alternatives (currently text-embedding-3-small)

Out of scope for B2 — embedding choice уже зафиксирован в Phase 2 и валидирован в B-graph. Не трогаем.

### 5.4 Production trade-offs

- **Sonnet 4.5 — единственный с нативным extended thinking** для сложных reasoning задач. Если 5-action классификация требует "пара parallel jobs vs UPDATE" reasoning — может быть преимущество. Но это пока недоказано.
- **Haiku 4.5 — reliability sweet spot**. Native tool-calling, JSON output, ZDR-compliant, B1 уже валидировал. Cost 3× дешевле Sonnet.
- **DeepSeek V3.2 — самый агрессивный cost play**. 15× дешевле. Главный риск — JSON reliability, особенно на multi-turn (но у нас single-turn).
- **Llama 3.3 70B — open-weights baseline**. Если он работает, это огромный win для self-host scenario. Free tier на OpenRouter — для эксперимента free.
- **Qwen2.5 72B — multilingual edge**. У нас 51% русского в production data — может быть преимущество.

---

## 6. Synthesis

### 6.1 Что говорят литература + конкуренты вместе

1. **4-action prompt — это индустриальный стандарт** (Mem0, нашe B1). 5-action со SKIP — наше extension, не литературное.
2. **GPT-4o-mini class — стандарт для memory ops** (Mem0, Zep, A-MEM, TiMem). **Sonnet НЕ используется** ни одним публичным memory framework. Это сильнейший сигнал что Sonnet 4.5 в Phase 3 — overkill.
3. **Function-calling / structured JSON** работает надёжно на: Anthropic (native), GPT (native), DeepSeek (single-turn OK, multi-turn shaky), Llama (manual schema, требует пост-обработки), Qwen (decent).
4. **Cosine 0.85 на text-embedding-3-small** — разумно для clustering (не для action classification — это уже B1 решил).
5. **LongMemEval scores не транслируются 1:1 на наш cluster-level task** — там single-fact retrieval, у нас batch-cluster classification. Но порядок сложности похож.
6. **Action distribution в реальной chat data — никто не публикует**. Это open question. По нашим интуициям из B1 датасета: REINFORCE 40% / NEW 40% / CONTRADICT 20%. Но в Phase 3 после B1 dedup'а REINFORCE будет резко меньше (потому что дубли merge'ятся в L2). Ожидаем:
   - **ADD: ~40-50%** (новые факты)
   - **REINFORCE: ~10-20%** (дубли которые ускользнули от B1)
   - **UPDATE: ~10-15%** (изменения)
   - **DELETE: ~3-5%** (явные негации)
   - **SKIP: ~20-30%** (low-quality / hedged)

   → распределение **сильно skewed**. SKIP и ADD занимают большую часть. Это значит что **простой rule-based pre-filter может покрывать ~30-50% решений бесплатно**.

### 6.2 Hypothesis seeds (детально в HYPOTHESES.md)

1. **Sonnet 4.5 → Haiku 4.5 (3× cheaper)**: высочайший ROI кандидат. B1 уже показал что Haiku справляется с похожей задачей.
2. **Sonnet 4.5 → DeepSeek V3.2 (15× cheaper)**: B-graph R2 уже выбрал DeepSeek для rerank. Может работать и здесь.
3. **5-action → 4-action (drop SKIP)**: SKIP можно закрыть rule-based (avg_confidence < 0.5 OR all hedged → skip без LLM). Это поднимет coverage метрик и снизит cost.
4. **5-action → 3-action (REINFORCE / UPDATE / ADD-or-SKIP-rules)**: ультра-aggressive simplification. Может потерять precision на DELETE.
5. **Cosine threshold 0.85 → 0.80 / 0.90**: больше / меньше кластеров → разный cost-quality balance.
6. **Entity normalizer Haiku → DeepSeek (5× cheaper)** или **GLiNER (10× cheaper при self-host)**: minor cost saving но non-trivial.
7. **Existing facts context: top-15 vs top-5 vs top-25**: меньше context → меньше input tokens → cheaper, но риск пропустить REINFORCE target.
8. **Rules block в prompt: with vs without**: spec'овский prompt имеет 7 правил (parallel jobs, temporal cues, hedging, ...). Может ли Haiku работать без явных rules?
9. **Action class распределение**: предполагаем skewed (ADD/SKIP большие). Если так — нужен **stratified test set** чтобы не попасть в minority-class blind spot.

### 6.3 Что НЕ делаем в B2

- Не трогаем embedding модель (зафиксировано Phase 2, B-graph).
- Не trogaem clustering algorithm (greedy single-pass — простой и работает).
- Не trogaem advisory lock / pipeline / SkillMiner (это infrastructure, не subject of B2).
- Не делаем RL-based action learning (Memory-R1 — Phase 5+).
- Не trogaem L2 retrieval (Phase 4).

### 6.4 Бюджетные ограничения для эксперимента

- **Cap: $10**, target $5.
- Dataset size: 80-150 cluster-level test cases (генерация ~$1-2 на Sonnet).
- Кол-во гипотез к тесту: 6-10.
- Avg cost per hypothesis: $0.30-0.50.

---

## Источники

### Основные papers
- [Mem0: Building Production-Ready AI Agents (arXiv:2504.19413)](https://arxiv.org/abs/2504.19413)
- [Zep: Temporal Knowledge Graph (arXiv:2501.13956)](https://arxiv.org/abs/2501.13956)
- [A-MEM: Agentic Memory (arXiv:2502.12110)](https://arxiv.org/abs/2502.12110)
- [MemGPT (arXiv:2310.08560)](https://arxiv.org/abs/2310.08560)
- [MemoryBank (arXiv:2305.10250)](https://arxiv.org/abs/2305.10250)
- [Memory-R1 (arXiv:2508.19828)](https://arxiv.org/abs/2508.19828)
- [Reflective Memory Management (ACL 2025)](https://aclanthology.org/2025.acl-long.413.pdf)
- [Entity Matching using LLMs (arXiv:2310.11244)](https://arxiv.org/pdf/2310.11244)
- [LLM-empowered KG construction survey (arXiv:2510.20345)](https://arxiv.org/html/2510.20345v1)

### Бенчмарки
- [LongMemEval Benchmark](https://github.com/xiaowu0162/LongMemEval)
- [Zep state-of-the-art post](https://blog.getzep.com/state-of-the-art-agent-memory/)
- [Best AI Agent Memory Frameworks 2026 — Atlan](https://atlan.com/know/best-ai-agent-memory-frameworks-2026/)

### Pricing / models
- [OpenRouter Sonnet 4.5](https://openrouter.ai/anthropic/claude-sonnet-4.5)
- [OpenRouter Haiku 4.5](https://openrouter.ai/anthropic/claude-haiku-4.5)
- [OpenRouter DeepSeek V3.2](https://openrouter.ai/deepseek/deepseek-v3.2)
- [OpenRouter Llama 3.3 70B](https://openrouter.ai/meta-llama/llama-3.3-70b-instruct)
- [OpenRouter Qwen2.5 72B](https://openrouter.ai/qwen/qwen-2.5-72b-instruct)
- [OpenRouter Gemini 2.5 Flash](https://openrouter.ai/google/gemini-2.5-flash)
- [OpenRouter Pricing (Apr 2026)](https://costgoat.com/pricing/openrouter)

### Industry blogs
- [Mem0 docs — Custom Update Memory Prompt](https://docs.mem0.ai/open-source/features/custom-update-memory-prompt)
- [Cognition — Devin Sonnet 4.5 lessons](https://cognition.ai/blog/devin-sonnet-4-5-lessons-and-challenges)
- [OpenAI — Memory and new controls for ChatGPT](https://openai.com/index/memory-and-new-controls-for-chatgpt/)
- [Letta docs — Memory management](https://docs.letta.com/advanced/memory-management/)
- [Mem0 GitHub — issue 4573 (97.8% junk audit)](https://github.com/mem0ai/mem0/issues/4573)

### Internal references
- `experiments/b1_reinforcement/REPORT.md` — B1 winner = Haiku 4.5 + 4-action prompt, F1=0.976
- `experiments/b_graph/REPORT_R2.md` — B-graph rerank winner = DeepSeek-V3, on par with Sonnet at 7× cost
- `docs/superpowers/specs/2026-04-26-brainai-v02-phase3-consolidator-design.md` — Phase 3 design (subject of validation)
