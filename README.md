# tk-rf-rag: questions in plain Russian → articles of the Labor Code

[![CI](https://github.com/artashes1992/tk-rf-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/artashes1992/tk-rf-rag/actions/workflows/ci.yml)

**Live demo: https://tk-rf-rag.vercel.app** · [API docs](https://tk-rf-rag.vercel.app/api/docs) · [По-русски](#по-русски)

Ask a work question the way people ask it ("Могут ли заставить работать ночью?") and get the
articles of the Russian Labor Code (Трудовой кодекс РФ) that answer it, with the paragraphs
that matter and the matched words marked. With an Anthropic API key, a Claude agent reads those
articles through tools and answers in plain language, and every quote in its answer is checked
against the text of the law.

![Search results for «Что положено при сокращении?»](docs/screenshot.png)

The public demo runs in **search mode**: no API key is set on the deployment, so it shows what
the retriever found and costs nothing to run. The Claude mode is the same code with
`ANTHROPIC_API_KEY` set (see [Claude mode](#claude-mode)).

## What is inside

- **Corpus**: the Labor Code in the edition of 25.05.2026, 540 articles (6 of them repealed, kept
  but not searched), parsed article by article with chapter, section and source link.
- **Retrieval**: BM25 over Snowball stems, article titles weighted ×3, lay words mapped to the
  terms of the Code, query rewrite rules, explicit article references ("ст. 81") first, best
  paragraphs per article, and server-side spans of the matched words for highlighting.
- **Claude agent**: a manual tool loop on the Messages API with five strict tools (search,
  open an article, three calculators), a JSON-schema answer, and a check of every citation.
- **Calculators** for the three formulas the Code spells out in numbers: compensation for late
  pay (art. 236), vacation pay (art. 139), overtime pay (art. 152).
- **Retrieval eval**: 128 questions with dev / test / holdout splits, run in CI with a threshold.
- **API + one-page UI** on FastAPI, deployed to Vercel as a single Python function.

```
question ──► rewrite rules ──► tokens + Snowball stems ──► BM25 over 534 articles
             (from dev misses)  + lay words → Code terms     (title ×3)
                                  at weight 0.5
         ──► articles named in the question go first ──► top articles + best paragraphs
                                                           + spans of the matched words
                                     │
             no API key ─────────────┴──► search results (the public demo)
             ANTHROPIC_API_KEY ──────────► Claude agent: search_labor_code, get_article,
                                           3 calculators ──► JSON answer with quotes
                                           ──► each quote checked against its article
```

## Retrieval quality

`python eval/run_retrieval_eval.py` needs no API key. A question counts as found at k if one of
its expected articles is in the top k. Each row adds one step to the row above it:

| Setup | dev hit@5 | test hit@5 | holdout hit@5 | all hit@1 | all hit@5 | all MRR@10 |
|---|---|---|---|---|---|---|
| BM25 on the article text | 0.48 | 0.45 | 0.77 | 0.38 | 0.57 | 0.47 |
| + article title weight ×3 | 0.55 | 0.48 | 0.77 | 0.39 | 0.60 | 0.48 |
| + lay words → terms of the Code | 0.67 | 0.64 | 0.89 | 0.49 | 0.73 | 0.58 |
| + rewrite rules from dev misses (final) | **0.93** | **0.64** | **0.89** | 0.56 | 0.82 | 0.67 |

How the splits were used:

- **dev** (42) and **test** (42) were written together, before the first run. The first run
  printed the misses of both once. After that, retrieval was tuned on dev misses only, and the
  runner now lists dev misses only.
- **holdout** (44) was written after the first run and before any tuning, committed with the
  first commit, and run once after tuning was done.

What the numbers say:

- The lay-word dictionary (written before the first run) helps on every split: hit@5 +0.12 on
  dev, +0.16 on test, +0.12 on holdout over the title-weighted baseline.
- The rewrite rules lift dev hit@5 from 0.67 to 0.93, but test and holdout hit@5 do not move.
  On unseen questions they add a little at the top (holdout hit@1 0.66 → 0.70, MRR@10
  0.73 → 0.77; test hit@1 0.38 → 0.40). Most of the dev gain is fitted to the dev wording.
- The holdout questions turned out easier for every setup, the baseline included (hit@5 0.77
  against 0.45 on test), so compare setups within a split, not splits with each other.
- A grid over BM25 k1 ∈ {0.9, 1.2, 1.5, 2.0} and b ∈ {0.3, 0.5, 0.75, 0.9} on dev gave no
  stable gain (hit@5 0.64–0.69), so k1 = 1.5 and b = 0.75 stay.
- CI runs the eval on every push and fails if hit@5 on all 128 questions drops below 0.80.

Examples of dev questions still outside the top 3: "Могут ли уволить за то, что пришел на
работу пьяным?" (art. 81, rank 8), "Сколько дней отпуска положено в году?" (art. 115, rank 7),
"Должен ли работник возмещать ущерб…" (art. 238/241, not in the top 10). These are questions
that share few words with the article that answers them.

## Design decisions

**BM25 and stemming, no embeddings.** The corpus is one law of 540 articles. A lexical index
loads and builds in under a second (0.45 s on a laptop), needs no model download or vector
store, and fits a free serverless function. Every result is explainable: the same query terms
that ranked an article are the ones marked on the page. The price is vocabulary mismatch, which
the eval above shows plainly: on test questions the final setup finds the right article in the
top 5 for 64% of them.

**Two layers for everyday wording.** `LAY_TERMS` (25 patterns such as «больничн…» →
«временная нетрудоспособность», «переработ…» → «сверхурочная работа») was written before the
first eval run and adds Code terms at weight 0.5, so they never outweigh the user's own words. `REWRITES` (14 regex rules) came later from dev
misses («за свой счет» → «без сохранения заработной платы», ages in digits → words as the Code
writes them). The eval keeps them apart, so their effect is measured separately.

**A hand-written tool loop on the Messages API**, not the SDK tool runner or Managed Agents.
The demo has to run without paid services on its own hosting, the loop keeps a full trace of
tool calls with a hard cap of 8 iterations, and it runs in tests against a fake client with no
network.

**Quotes are checked, not trusted.** The model returns its answer as JSON by schema
(`answer`, `answered_from_code`, `citations: [{article, quote}]`). Each quote must be found in
the text of the article it names; spacing, quote marks and ellipses are tolerated, a paraphrase
or a changed word order is not. The answer gets a warning when it names an article that does
not exist, an article no tool returned during the run, or quotes not found in the text.

**Calculators instead of model arithmetic.** The agent is told to call them, and each result
names its article, so the answer can cite it:

- art. 236: amount × key rate × 1/150 × days of delay. The key rate has no default, since it
  changes; the user enters it.
- art. 139: average daily earnings × vacation days; for a year worked in full, average daily
  earnings = earnings for 12 months / 12 / 29.3. For incomplete months the divisor follows
  p. 10 of the Regulation on average earnings (Government Decree No. 922 of 24.12.2007).
- art. 152 in the current edition: within 120 hours a year, the first two hours a day ×1.5 and
  the rest ×2; from the 121st hour of the year every hour ×2. Hours already worked this year
  decide where the 121st hour falls.

## Claude mode

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | not set | turns the agent on; without it `/api/ask` returns search results |
| `TK_RAG_MODEL` | `claude-opus-5-5` | model for the agent |
| `TK_RAG_EFFORT` | `medium` | `output_config.effort` |
| `TK_RAG_ASK_PER_HOUR` | `20` | questions per client per hour on `/api/ask` |

Request settings: five tools with `strict: true` and Pydantic validation of every input (a bad
call goes back to the model as a `tool_result` with `is_error`, so it can fix it); structured
output by JSON schema; prompt caching; the server-side fallback beta, so a policy decline is
retried on the default fallback model, and after a fallback only the new model's tool calls
run. `refusal` and `max_tokens` stop reasons end the loop with a clear message. If the API
call fails, `/api/ask` falls back to search results.

The agent is covered by offline tests with a fake client (the tool loop, citation checks, tool
errors, refusal, the iteration cap, fallbacks). This repo makes no claims about answer quality
with the live model; the eval above measures retrieval only.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | corpus size, edition, mode |
| POST | `/api/search` | `{"query": "...", "top_k": 5}` → articles, best paragraphs, highlight spans |
| GET | `/api/articles/{number}?q=...` | full article; with `q`, the words that question matches are marked |
| POST | `/api/ask` | `{"question": "..."}` → Claude answer with checked quotes, or search results |
| POST | `/api/calc/salary-delay` | art. 236 |
| POST | `/api/calc/vacation-pay` | art. 139 |
| POST | `/api/calc/overtime` | art. 152 |

```bash
curl -s https://tk-rf-rag.vercel.app/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Можно ли взять отпуск за свой счет?", "top_k": 3}'

curl -s https://tk-rf-rag.vercel.app/api/calc/overtime \
  -H "Content-Type: application/json" \
  -d '{"hourly_rate": 500, "overtime_hours_by_day": [2, 3.5], "overtime_hours_before": 119}'
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

uvicorn tk_rag.api:app --reload      # http://127.0.0.1:8000
python -m tk_rag "Сколько длится испытательный срок?" --search

pytest -q
python eval/run_retrieval_eval.py            # all splits; --split dev --misses to see dev misses
python scripts/fetch_labor_code.py --raw data/raw --out src/tk_rag/data/labor_code.jsonl
```

Deployment: Vercel finds `app` in `app.py` at the root and installs the dependencies from
`pyproject.toml`; `.vercelignore` keeps tests, eval and scripts out of the bundle.

One bug worth noting: a page opened with `?q=` sends `/api/health` and `/api/ask` at once, and
on a cold start both requests built the index in parallel through one shared Snowball stemmer,
which is not thread-safe, so one of them failed with a 500. The index is now built once under a
lock, the stemmer call is locked too, and a test hammers it from 8 threads.

## Data and limits

- Text of the Code: the consolidated edition on [consultant.ru](https://www.consultant.ru/document/cons_doc_LAW_34683/)
  of 25.05.2026; only the law text is kept, editorial notes are dropped. Official texts of laws
  are not subject to copyright in Russia (Civil Code, art. 1259 p. 6).
- This is a reference over the text of one law in one edition, not legal advice: by-laws, court
  practice, employment contracts and collective agreements are outside it.
- Lexical search misses questions that share few words with the law (see the examples above).
- The eval is small (128 questions), and the questions and expected articles were written with
  Claude Code and checked against the text of the Code. It is a regression test for this
  retriever, not an independent benchmark.
- The rate limit lives in memory of one instance and keys on the first `X-Forwarded-For`
  address, which Vercel sets itself; behind another proxy, check that header.

Built with [Claude Code](https://claude.com/claude-code): code, tests, eval questions and this
README. MIT license.

## По-русски

**Демо: https://tk-rf-rag.vercel.app**

Сервис ищет ответ на трудовой вопрос в Трудовом кодексе РФ (редакция от 25.05.2026, 540
статей). Вопрос можно задать обычными словами: «могут ли заставить работать ночью?», «что
положено при сокращении?». Сервис показывает статьи, нужные абзацы и подсвечивает совпавшие
слова. Если задан ключ Anthropic API, отвечает агент на Claude. Он ищет и читает статьи через
инструменты, а каждую цитату в его ответе программа сверяет с текстом закона. Публичное демо
работает без ключа, в режиме поиска.

- Поиск: BM25 по основам слов (Snowball). Заголовок статьи весит ×3. Бытовые слова переводятся
  в термины кодекса, номера статей из вопроса идут первыми.
- Калькуляторы: компенсация за задержку зарплаты (ст. 236), отпускные (ст. 139 и п. 10
  Положения № 922), сверхурочные (ст. 152 в новой редакции: со 121-го часа в году ×2).
- Оценка поиска: 128 вопросов, разделённых на dev, test и holdout, прогон в CI. Итоговый поиск
  находит нужную статью в топ-5 в 82% вопросов. Правила, написанные по промахам dev, подняли
  dev с 0,67 до 0,93, а на test и holdout hit@5 не изменился (0,64 и 0,89). Об этом честно
  сказано в таблице выше.
- Это справка по тексту закона, а не юридическая консультация.

Запуск: `pip install -e ".[dev]"`, затем `uvicorn tk_rag.api:app --reload`. Тесты: `pytest`.
Оценка: `python eval/run_retrieval_eval.py`.
