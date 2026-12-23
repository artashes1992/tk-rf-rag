# tk-rf-rag: questions in plain Russian → articles of the Labor Code

[![CI](https://github.com/artashes1992/tk-rf-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/artashes1992/tk-rf-rag/actions/workflows/ci.yml)

**Live: https://tk-rf-rag.vercel.app** · [API docs](https://tk-rf-rag.vercel.app/api/docs) · [MCP server](#mcp-server) · [По-русски](#по-русски)

Ask a work question the way people ask it ("Могут ли заставить работать ночью?") and get the
articles of the Russian Labor Code (Трудовой кодекс РФ) that answer it, with the paragraphs
that matter and the matched words marked. Search is hybrid: BM25 over word stems plus
multilingual embeddings of every paragraph, fused by rank. With an Anthropic API key, a Claude
agent reads those articles through tools and answers in plain language, and every quote in its
answer is checked against the text of the law. The same agent runs on a local model through
Ollama or any OpenAI-compatible server, and has its own answer eval: on 86 unseen questions
qwen3.5:9b quoted an expected article word for word in 78% of answers and never named an
article that is not in the Code. The same tools are served over MCP, so Claude Code or any
other MCP client can call them.

![Search results for «Что положено при сокращении?»](docs/screenshot.png)

The public site runs in **search mode** with BM25: no API key is set on the deployment, so it
shows what the retriever found and costs nothing to run, and the embedding model is not shipped
to the serverless function. The hybrid search runs from the [Docker image](#docker) or locally.
The Claude mode is the same code with `ANTHROPIC_API_KEY` set (see [Claude mode](#claude-mode)),
and the local model mode with `TK_RAG_LLM=openai` (see [Local model](#local-model)).

## What is inside

- **Corpus**: the Labor Code in the edition of 25.05.2026, 540 articles (6 of them repealed, kept
  but not searched), parsed article by article with chapter, section and source link.
- **Lexical search**: BM25 over Snowball stems, article titles weighted ×3, lay words mapped to
  the terms of the Code, query rewrite rules, explicit article references ("ст. 81") first, best
  paragraphs per article, and server-side spans of the matched words for highlighting.
- **Hybrid search**: the same BM25 plus `multilingual-e5-small` embeddings of 2815 paragraphs,
  fused with Reciprocal Rank Fusion; an article ranks by its closest paragraph. The model runs
  locally on ONNX Runtime at a pinned revision, with no PyTorch and no paid API, and the vectors
  are cached on disk.
- **Vector store**: Qdrant when `QDRANT_URL` is set, otherwise an exact search in NumPy; a test
  checks that both return the same results.
- **MCP server**: search, full articles and the three calculators as read-only tools with output
  schemas, over stdio (`tk-rag-mcp`) and Streamable HTTP at `/mcp`, live on the public site.
- **Claude agent**: a manual tool loop on the Messages API with five strict tools (search,
  open an article, three calculators), a JSON-schema answer, and a check of every citation.
- **Local model agent**: the same prompt, tools and checks over any OpenAI-compatible server
  (Ollama by default) with a stricter answer schema, and an answer eval on 86 unseen questions.
- **Calculators** for the three formulas the Code spells out in numbers: compensation for late
  pay (art. 236), vacation pay (art. 139), overtime pay (art. 152).
- **Retrieval eval**: 128 questions with dev / test / holdout splits; CI runs it for BM25 and for
  the hybrid, each with a threshold.
- **Docker**: an image with the model and the paragraph vectors built in that runs offline as a
  non-root user with a health check; Compose adds Qdrant. CI builds it and checks health, a
  search and an MCP call.
- **API + one-page UI** on FastAPI, deployed to Vercel as a single Python function.

```
question ──┬─► rewrite rules, lay words → Code terms ──► BM25 over 534 articles ─────┐
           │                                             (title ×3)                    ├─► RRF, k = 60
           └─► "query: " + multilingual-e5-small ──────► nearest of 2815 paragraph ────┘  (hybrid mode)
               (ONNX Runtime, 384 numbers)                vectors (Qdrant or NumPy);
                                                          an article ranks by its best paragraph
       ──► articles named in the question go first ──► top articles + best paragraphs
                                                        + spans of the matched words
                                    │
       no API key ──────────────────┼──► search results (the public site, BM25)
       ANTHROPIC_API_KEY ───────────┼──► Claude agent: search_labor_code, get_article,
                                    │    3 calculators ──► JSON answer with quotes
                                    │    ──► each quote checked against its article
       TK_RAG_LLM=openai ───────────┼──► the same agent on a local model (Ollama)
       MCP client (stdio or /mcp) ──┴──► the same five tools, without the agent
```

## Retrieval quality

`python eval/run_retrieval_eval.py` needs no API key and no model; `--hybrid` adds the two
embedding rows (the model, 470 MB, is downloaded once). A question counts as found at k if one
of its expected articles is in the top k. Each BM25 row adds one step to the row above it:

| Setup | dev hit@5 | test hit@5 | holdout hit@5 | all hit@1 | all hit@5 | all MRR@10 |
|---|---|---|---|---|---|---|
| BM25 on the article text | 0.48 | 0.45 | 0.77 | 0.38 | 0.57 | 0.47 |
| + article title weight ×3 | 0.55 | 0.48 | 0.77 | 0.39 | 0.60 | 0.48 |
| + lay words → terms of the Code | 0.67 | 0.64 | 0.89 | 0.49 | 0.73 | 0.58 |
| + rewrite rules from dev misses (BM25 final) | 0.93 | 0.64 | 0.89 | 0.56 | 0.82 | 0.67 |
| Embeddings alone (e5-small, one vector per paragraph) | 0.93 | 0.88 | **0.98** | **0.66** | **0.93** | 0.77 |
| **Hybrid: BM25 final + embeddings, RRF** | 0.93 | **0.90** | 0.93 | **0.66** | 0.92 | **0.78** |

On the 86 questions that were never used for tuning (test and holdout together):

| Setup | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---|---|---|---|
| BM25 final | 0.56 | 0.70 | 0.77 | 0.64 |
| Embeddings alone | **0.65** | **0.86** | **0.93** | **0.76** |
| Hybrid | 0.62 | 0.85 | 0.92 | 0.75 |

How the splits were used:

- **dev** (42) and **test** (42) were written together, before the first run. The first run
  printed the misses of both once. After that, BM25 was tuned on dev misses only, and the runner
  lists dev misses only.
- **holdout** (44) was written after the first run and before any tuning, committed with the
  first commit, and run once after the BM25 tuning was done.
- The embedding model, the chunks and the fusion were chosen on dev only (see
  [below](#choosing-the-model-and-the-chunks)). Test and holdout were then run once with that
  choice, and nothing was changed after it.

What the numbers say:

- Embeddings close most of the vocabulary gap. On test, hit@5 goes from 0.64 with the final BM25
  to 0.90 with the hybrid; on all 86 unseen questions, from 0.77 to 0.92, and hit@1 from 0.56
  to 0.62.
- On dev the hybrid was the best setup (hit@1 0.76 against 0.69 for embeddings alone and 0.57
  for BM25), so it became the default. On test and holdout it is not better than embeddings
  alone: 53 against 56 questions at hit@1 and 79 against 80 at hit@5, out of 86. Its dev lead
  came from the BM25 rewrite rules, which were fitted to the dev wording, as the BM25 rows show.
  The default stays as chosen: switching after reading the test results would be tuning on
  test, so the next change needs new questions.
- The rewrite rules lift BM25 dev hit@5 from 0.67 to 0.93, while test and holdout hit@5 do not
  move; on unseen questions they add a little at the top (holdout hit@1 0.66 → 0.70, test
  0.38 → 0.40). The lay-word dictionary, written before the first run, helps on every split:
  hit@5 +0.12 on dev, +0.16 on test, +0.12 on holdout over the title-weighted baseline.
- The holdout questions turned out easier for every setup, the baseline included (hit@5 0.77
  against 0.45 on test), so compare setups within a split, not splits with each other.
- A grid over BM25 k1 ∈ {0.9, 1.2, 1.5, 2.0} and b ∈ {0.3, 0.5, 0.75, 0.9} on dev gave no
  stable gain (hit@5 0.64–0.69), so k1 = 1.5 and b = 0.75 stay.
- CI runs the eval on every push and fails if hit@5 on all 128 questions drops below 0.80 for
  BM25 or below 0.90 for the hybrid.

Dev questions the hybrid still leaves outside the top 3: "Сколько денег платят при
сокращении?" (art. 178/180, rank 7), "Должен ли работник возмещать ущерб, который причинил
работодателю?" (art. 238/241, rank 9), "Куда обращаться, если работодатель нарушает трудовые
права?" (art. 352, not in the top 10).

### Choosing the model and the chunks

Dev questions only (42). Every chunk is the article heading plus text, and each hybrid fuses the
embeddings with the final BM25. First the chunk size, with `multilingual-e5-small`:

| Chunks | Count | Embeddings alone: hit@1 / hit@5 / MRR@10 | Hybrid: hit@1 / hit@5 / MRR@10 |
|---|---|---|---|
| **one paragraph each (chosen)** | 2815 | 0.69 / 0.93 / 0.78 | 0.76 / 0.93 / 0.85 |
| paragraphs merged up to 500 characters | 1912 | 0.71 / 0.95 / 0.79 | 0.76 / 0.93 / 0.85 |
| up to 1000 characters | 1170 | 0.55 / 0.90 / 0.70 | 0.74 / 0.95 / 0.83 |
| up to 1000 characters + one chunk with the title only | 1704 | 0.55 / 0.90 / 0.70 | 0.74 / 0.95 / 0.83 |
| up to 2000 characters | 732 | 0.55 / 0.95 / 0.69 | 0.71 / 0.95 / 0.82 |

Then the models, all on chunks of up to 1000 characters (embedding time: sentence-transformers
on a laptop CPU):

| Model | Parameters | Embeddings alone: hit@1 / hit@5 / MRR@10 | Hybrid: hit@1 / hit@5 / MRR@10 | 1170 chunks |
|---|---|---|---|---|
| cointegrated/rubert-tiny2 | 29M | 0.26 / 0.55 / 0.39 | 0.45 / 0.86 / 0.63 | 7 s |
| deepvk/USER-base | 124M | 0.43 / 0.79 / 0.60 | 0.67 / 0.90 / 0.78 | 240 s |
| **intfloat/multilingual-e5-small** | 118M | 0.55 / 0.90 / 0.70 | 0.74 / 0.95 / 0.83 | 63 s |
| intfloat/multilingual-e5-base | 278M | 0.57 / 0.90 / 0.73 | 0.74 / 0.95 / 0.84 | 211 s |
| intfloat/multilingual-e5-large | 560M | 0.76 / 0.95 / 0.84 | 0.74 / 0.95 / 0.85 | 653 s |
| BAAI/bge-m3 | 568M | 0.71 / 0.95 / 0.83 | 0.81 / 0.95 / 0.88 | 646 s |

- One vector per paragraph ties with 500-character chunks within one question. It was chosen
  because the same vectors then pick the paragraphs shown under each article.
- bge-m3 gave the best hybrid on dev: two more questions at hit@1 and one more at hit@5 than
  the chosen setup. It has five times the parameters (2.3 GB of weights against 470 MB) and
  embeds ten times slower. With 42 questions that gap is within noise, so the small model stays.

## Design decisions

**BM25 first, embeddings next to it.** The first version was lexical only. The corpus is one law
of 540 articles; a BM25 index builds in 0.43 s, needs no model or vector store, fits a free
serverless function, and every result is explainable. The eval showed the price, vocabulary
mismatch: on test the tuned BM25 found the right article in the top 5 for 64% of the questions.
Embeddings came as a second retriever, not a replacement: the public site keeps BM25, and the
Docker image runs the hybrid.

**Reciprocal Rank Fusion instead of a weighted sum of scores.** BM25 scores and cosine
similarities are on different scales. RRF adds 1 / (60 + rank) from each list, so it needs no
score normalization and has no weight to fit to 42 dev questions. k = 60 is the usual default
from the original paper and was not tuned. Each list is cut at 200 articles.

**One vector per paragraph.** Articles run from one line to several pages, and one vector per
article blurs the long ones. Each paragraph is embedded together with its article heading, an
article ranks by its closest paragraph, and the paragraphs shown under an article are picked by
RRF of two rankings: BM25 term weight and closeness to the question.

**A small model on ONNX Runtime.** `multilingual-e5-small` runs through ONNX Runtime and the
`tokenizers` library, without PyTorch; mean pooling and normalization are done in NumPy. On all
2815 paragraphs its vectors match sentence-transformers (cosine 1.000000, largest difference
1.6e-7). On a laptop CPU the first start embeds the paragraphs in 76 s. After that the vectors
load from the cache, keyed by the model revision and the text of every paragraph, and the hybrid
starts in 3 s. A hybrid search takes 21 ms (median over the dev questions; BM25 alone takes
6 ms), about 10 ms of it to embed the question.

**Qdrant is optional.** 2815 vectors of 384 numbers take 4.3 MB, and an exact NumPy search over
them takes about 1 ms, so NumPy is the default and needs no service. With `QDRANT_URL` the
vectors go to Qdrant (cosine distance, one collection per model and corpus text, filled on the
first start); Docker Compose runs it that way. A test runs Qdrant in local mode and checks that
it returns the same ids, scores and articles as NumPy, and the dev eval through a Qdrant server
gave the same numbers.

**The public site stays on BM25.** The hybrid would put the 470 MB model file and ONNX Runtime
into the function and add about 3 s to a cold start; BM25 starts in under half a second. The
hybrid ships as the Docker image instead.

**MCP from the same functions.** The MCP tools call the same search, article lookup and
calculators as the REST API and the agent. The HTTP transport is stateless with JSON responses,
so `/mcp` runs inside the same Vercel function and keeps no sessions. All tools are marked
read-only.

**Two layers for everyday wording.** `LAY_TERMS` (25 patterns such as «больничн…» →
«временная нетрудоспособность», «переработ…» → «сверхурочная работа») was written before the
first eval run and adds Code terms at weight 0.5, so they never outweigh the user's own words.
`REWRITES` (14 regex rules) came later from dev misses («за свой счет» → «без сохранения
заработной платы», ages in digits → words as the Code writes them). The eval keeps them apart,
so their effect is measured separately.

**A hand-written tool loop on the Messages API**, not the SDK tool runner or Managed Agents.
The public site runs without paid services on its own hosting, the loop keeps a full trace of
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

## MCP server

Five read-only tools with input limits and output schemas:

| Tool | Returns |
|---|---|
| `search_labor_code(query, top_k=5)` | articles with chapter, best paragraphs and source link |
| `get_article(number)` | the full article: "81", "ст. 81", "22.1" |
| `calc_salary_delay_compensation(amount, key_rate_percent, due_date, paid_date)` | art. 236 |
| `calc_vacation_pay(earnings_12m, vacation_days, full_months, partial_months)` | art. 139 |
| `calc_overtime_pay(hourly_rate, overtime_hours_by_day, overtime_hours_before=0)` | art. 152 |

```bash
# the public server (BM25 search)
claude mcp add --transport http tk-rf-rag https://tk-rf-rag.vercel.app/mcp

# local over stdio, after pip install -e . (BM25) or pip install -e ".[vector]" (hybrid)
claude mcp add tk-rf-rag -- tk-rag-mcp
claude mcp add tk-rf-rag -e TK_RAG_RETRIEVAL=hybrid -- tk-rag-mcp

# the MCP server alone over HTTP, at http://127.0.0.1:8001/mcp
tk-rag-mcp --http
```

Bad input comes back as a tool error the client's model can read and fix, not as a protocol
error. Tests call the tools in process and over HTTP.

## Docker

```bash
docker compose up --build        # http://127.0.0.1:8000: hybrid search, vectors in Qdrant, MCP at /mcp
```

The image installs the package with the `vector` extra, downloads the model at the pinned
revision and embeds the paragraphs at build time, then runs offline (`HF_HUB_OFFLINE=1`) as a
non-root user, with a health check on `/api/health`. Compose starts Qdrant next to it; set
`ANTHROPIC_API_KEY` in the environment for the Claude mode. On every push CI builds the image
and checks that `/api/health` reports the hybrid with Qdrant, that a search returns hybrid hits,
and that `/mcp` lists the tools.

| Variable | Default | Meaning |
|---|---|---|
| `TK_RAG_RETRIEVAL` | `bm25` (`hybrid` in the image) | `hybrid` adds the embeddings; needs the `vector` extra |
| `QDRANT_URL`, `QDRANT_API_KEY` | not set | keep the vectors in this Qdrant; without it, NumPy in memory |
| `TK_RAG_CACHE` | `~/.cache/tk-rag` | cached paragraph vectors |
| `TK_RAG_MODEL_DIR` | not set | a folder with `onnx/model.onnx` and `tokenizer.json` to use instead of the Hugging Face download |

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
errors, refusal, the iteration cap, fallbacks). No answer eval has been run with Claude, so this
repo makes no claims about Claude's answer quality; the answer eval in the next section is for
the local model.

## Local model

The same agent runs on a local model through any server with an OpenAI-compatible
`/v1/chat/completions` (Ollama, vLLM, llama.cpp server): no API key, and the question does not
leave the machine.

| Variable | Default | Meaning |
|---|---|---|
| `TK_RAG_LLM` | not set | `openai` turns the local agent on, ahead of `ANTHROPIC_API_KEY` |
| `OPENAI_BASE_URL` | `http://127.0.0.1:11434/v1` | the server, Ollama by default |
| `OPENAI_MODEL` | `qwen3.5:9b` | model name on the server |
| `OPENAI_API_KEY` | not set | sent as a Bearer token if the server needs one |
| `OPENAI_REASONING_EFFORT` | not set | `reasoning_effort` of the request; the eval ran with `none` |

It shares the system prompt, the five tools, the answer schema and every check with the Claude
agent. Two things differ. With a JSON response format, models served by Ollama stopped calling
tools and answered from memory, so the tool loop runs without a format, and the answer is asked
for in one more request, with the JSON schema and no tools. And the schema is stricter: on dev
questions the 9B model wrote explanations into the article field and left quotes empty, so the
article number has a pattern and a quote needs at least 20 characters, which Ollama enforces
while sampling. The HTTP call is plain `urllib`, with no SDK. If the server is down,
`/api/ask` falls back to search results. Offline tests with a fake server cover the loop, tool
errors, the checks, the limits and the fallback.

```bash
ollama pull qwen3.5:9b
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
TK_RAG_LLM=openai OPENAI_REASONING_EFFORT=none TK_RAG_RETRIEVAL=hybrid uvicorn tk_rag.api:app
TK_RAG_LLM=openai OPENAI_REASONING_EFFORT=none TK_RAG_RETRIEVAL=hybrid \
  python eval/run_agent_eval.py --split test --split holdout --out eval/agent-results-qwen9b.jsonl
```

### Answer quality with qwen3.5:9b

The answer eval runs the agent on the questions of the retrieval eval: qwen3.5:9b (Q4_K_M) on
Ollama 0.40.25, a laptop RTX 4060 with 8 GB, context 16384, `reasoning_effort=none`, hybrid
search. The answer schema and the mode were chosen on 10 dev questions; test and holdout
(86 questions) ran once with the final setup, and nothing was changed after their results.
Full report with every miss: [eval/agent-report-qwen9b.md](eval/agent-report-qwen9b.md);
every answer: [eval/agent-results-qwen9b.jsonl](eval/agent-results-qwen9b.jsonl).

| Test + holdout, 86 questions | |
|---|---|
| an expected article is quoted, and the quote is found word for word in it | 67 (78%) |
| an expected article is quoted or named | 78 (91%) |
| the answer passed every check, no warnings | 63 (73%) |
| quotes found word for word in their articles | 133 of 166 (80%) |
| quotes from articles that do not exist | 0 |
| articles named that are not in the Code | 0 |
| articles named in the answer but not opened | 8 |
| answered that the Code has no answer | 5 |
| time per question, median / p95 | 23.0 s / 33.2 s |
| tokens per question on average, input / output | 8576 / 570 |

The expected articles come from the retrieval eval, and sometimes another article answers the
question too, so the first line is a lower bound. Of the 19 misses, 10 quote the right article
but not word for word, and the citation check flags those quotes; 8 cite other articles; 1
names the right article with no quote.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | corpus size, edition, mode, retrieval, vector store |
| POST | `/api/search` | `{"query": "...", "top_k": 5}` → articles, best paragraphs, highlight spans |
| GET | `/api/articles/{number}?q=...` | full article; with `q`, the words that question matches are marked |
| POST | `/api/ask` | `{"question": "..."}` → answer of Claude or a local model with checked quotes, or search results |
| POST | `/api/calc/salary-delay` | art. 236 |
| POST | `/api/calc/vacation-pay` | art. 139 |
| POST | `/api/calc/overtime` | art. 152 |
| POST | `/mcp` | MCP over Streamable HTTP (stateless, JSON responses) |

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
pip install -e ".[dev]"              # BM25; ".[dev,vector]" adds the embeddings and the Qdrant client

uvicorn tk_rag.api:app --reload      # http://127.0.0.1:8000
TK_RAG_RETRIEVAL=hybrid uvicorn tk_rag.api:app
python -m tk_rag "Сколько длится испытательный срок?" --search
python -m tk_rag.hybrid "Могут ли заставить работать ночью?"   # builds or loads the vectors

pytest -q                            # TK_RAG_TEST_MODEL=1 also tests the real model
python eval/run_retrieval_eval.py    # all splits; --hybrid adds embeddings; --split dev --misses
python scripts/fetch_labor_code.py --raw data/raw --out src/tk_rag/data/labor_code.jsonl
```

Deployment: Vercel finds `app` in `app.py` at the root and installs the dependencies from
`pyproject.toml` without the `vector` extra; `.vercelignore` keeps tests, eval, scripts and the
Docker files out of the bundle.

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
- The hybrid still misses some questions (see the dev examples above), and the public site
  runs BM25, which misses more of the questions that share few words with the law.
- The eval is small (128 questions), and the questions and expected articles were written with
  Claude Code and checked against the text of the Code. It is a regression test for this
  retriever, not an independent benchmark; on 42 dev questions a gap of one or two questions is
  noise.
- The answer eval covers one local model on one machine and is scored automatically against the
  expected articles and the text of the Code; whether an answer is legally right beyond its
  citations is not scored.
- The rate limit lives in memory of one instance and keys on the first `X-Forwarded-For`
  address, which Vercel sets itself; behind another proxy, check that header.

Built with [Claude Code](https://claude.com/claude-code): code, tests, eval questions and this
README. MIT license.

## По-русски

**Сайт: https://tk-rf-rag.vercel.app** · MCP: `https://tk-rf-rag.vercel.app/mcp`

Сервис ищет ответ на трудовой вопрос в Трудовом кодексе РФ (редакция от 25.05.2026, 540
статей). Вопрос можно задать обычными словами: «могут ли заставить работать ночью?», «что
положено при сокращении?». Сервис показывает статьи, нужные абзацы и подсвечивает совпавшие
слова. Если задан ключ Anthropic API, отвечает агент на Claude. Он ищет и читает статьи через
инструменты, а каждую цитату в его ответе программа сверяет с текстом закона. Тот же агент
работает и на локальной модели через Ollama. Публичный сайт работает без ключа, в режиме
поиска BM25.

- Поиск двух видов. BM25 по основам слов (Snowball): заголовок статьи весит ×3, бытовые слова
  переводятся в термины кодекса, номера статей из вопроса идут первыми. Гибридный поиск: тот же
  BM25 плюс векторы всех 2815 абзацев (модель multilingual-e5-small), два списка сливаются
  методом RRF. Модель работает локально через ONNX Runtime, без PyTorch и платных API. Векторы
  хранятся в Qdrant или в памяти (NumPy).
- MCP-сервер: поиск, текст статьи и три калькулятора как инструменты MCP. Работает по stdio
  (`tk-rag-mcp`) и по HTTP на `/mcp`, в том числе на публичном сайте.
- Локальная модель: тот же агент с теми же инструментами и проверками работает через Ollama или
  любой сервер с OpenAI-совместимым API (`TK_RAG_LLM=openai`), без ключей, и вопрос не уходит с
  компьютера. Оценка ответов на 86 вопросах, которые не участвовали в настройке (qwen3.5:9b на
  ноутбучной RTX 4060): в 78% ответов модель процитировала ожидаемую статью, и цитата дословно
  нашлась в её тексте; процитировала или назвала ожидаемую статью — в 91%. Статей, которых нет
  в кодексе, модель не назвала ни разу. Медиана — 23 с на вопрос. Все промахи — в
  [отчёте](eval/agent-report-qwen9b.md).
- Docker: образ с моделью и векторами внутри и docker-compose с Qdrant. CI собирает образ и
  проверяет health, поиск и MCP.
- Калькуляторы: компенсация за задержку зарплаты (ст. 236), отпускные (ст. 139 и п. 10
  Положения № 922), сверхурочные (ст. 152 в новой редакции: со 121-го часа в году ×2).
- Оценка поиска: 128 вопросов, разделённых на dev, test и holdout, прогон в CI. Модель и
  нарезку на куски выбирали только по dev, test и holdout запустили один раз. На 86 вопросах,
  которые не участвовали в настройке, гибрид находит нужную статью в топ-5 в 92% случаев,
  BM25 — в 77% (на test 90% против 64%). Векторы без BM25 на этих вопросах не хуже гибрида
  (93%): перевес гибрида на dev дали правила BM25, подогнанные под dev. Это показано в
  таблицах выше.
- Это справка по тексту закона, а не юридическая консультация.

Запуск: `pip install -e ".[dev]"`, затем `uvicorn tk_rag.api:app --reload`. Гибрид:
`pip install -e ".[dev,vector]"` и `TK_RAG_RETRIEVAL=hybrid` или `docker compose up --build`.
Тесты: `pytest`. Оценка: `python eval/run_retrieval_eval.py --hybrid`. Локальная модель:
`ollama pull qwen3.5:9b`, затем `TK_RAG_LLM=openai OPENAI_REASONING_EFFORT=none uvicorn
tk_rag.api:app`; оценка ответов: `python eval/run_agent_eval.py --split test --split holdout`.
