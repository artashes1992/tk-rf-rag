"""HTTP API and the web page.

Without ANTHROPIC_API_KEY the service runs in search mode: it finds the
articles and shows the matching paragraphs, no text is generated. With a key,
/api/ask answers through the Claude agent and checks every quote.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import defaultdict, deque
from collections.abc import Collection
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import __version__, calculators
from .corpus import Corpus
from .retrieval import Hit, Retriever, term_spans
from .tools import DelayInput, OvertimeInput, VacationInput

log = logging.getLogger("tk_rag.api")
STATIC = Path(__file__).resolve().parent / "static"
ASK_PER_HOUR = int(os.environ.get("TK_RAG_ASK_PER_HOUR", "20"))

app = FastAPI(
    title="ТК РФ: поиск и ответы по Трудовому кодексу",
    version=__version__,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)


_build_lock = threading.Lock()


@lru_cache(maxsize=1)
def _build_retriever() -> Retriever:
    return Retriever(Corpus.load())


def get_retriever() -> Retriever:
    # The page sends its first requests in parallel; the index is built once.
    with _build_lock:
        return _build_retriever()


@lru_cache(maxsize=1)
def get_agent():
    from .agent import LaborCodeAgent

    return LaborCodeAgent(get_retriever())


def llm_enabled() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(5, ge=1, le=10)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


def hit_json(hit: Hit, terms: Collection[str]) -> dict:
    a = hit.article
    return {
        "number": a.number,
        "title": a.title,
        "chapter": a.chapter,
        "section": a.section,
        "passages": hit.passages,
        "highlights": [term_spans(p, terms) for p in hit.passages],
        "score": None if hit.matched_by == "reference" else hit.score,
        "matched_by": hit.matched_by,
        "url": a.url,
    }


class _RateLimiter:
    """Per-client sliding window for the paid endpoint. In memory, per instance."""

    def __init__(self, limit: int, window: float = 3600.0) -> None:
        self.limit, self.window = limit, window
        self.calls: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        calls = self.calls[key]
        while calls and now - calls[0] > self.window:
            calls.popleft()
        if len(calls) >= self.limit:
            return False
        calls.append(now)
        return True


ask_limiter = _RateLimiter(ASK_PER_HOUR)


def client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.get("/api/health")
def health() -> dict:
    corpus = get_retriever().corpus
    return {
        "status": "ok",
        "articles": len(corpus),
        "edition": corpus.edition,
        "mode": "claude" if llm_enabled() else "search",
        "version": __version__,
    }


@app.post("/api/search")
def search(body: SearchRequest) -> dict:
    retriever = get_retriever()
    terms = retriever.query_terms(body.query)
    hits = retriever.search(body.query, top_k=body.top_k)
    return {"query": body.query, "terms": sorted(terms), "results": [hit_json(h, terms) for h in hits]}


@app.get("/api/articles/{number}")
def article(number: str, q: str | None = Query(None, max_length=1000)) -> dict:
    """The full article. With q, the words found by that question are marked in highlights."""
    retriever = get_retriever()
    a = retriever.corpus.get(number)
    if a is None:
        raise HTTPException(404, f"Статьи {number} в ТК РФ нет")
    terms = retriever.query_terms(q) if q else ()
    return {
        "number": a.number,
        "title": a.title,
        "part": a.part,
        "section": a.section,
        "chapter": a.chapter,
        "paragraphs": a.paragraphs,
        "highlights": [term_spans(p, terms) for p in a.paragraphs],
        "repealed": a.repealed,
        "url": a.url,
    }


@app.post("/api/ask")
def ask(body: AskRequest, request: Request) -> dict:
    retriever = get_retriever()
    terms = retriever.query_terms(body.question)
    found = [hit_json(h, terms) for h in retriever.search(body.question, top_k=3)]
    if not llm_enabled():
        return {
            "mode": "search",
            "answer": None,
            "articles": found,
            "note": "Режим поиска: показаны найденные статьи и абзацы, без ответа языковой модели.",
        }
    if not ask_limiter.allow(client_key(request)):
        raise HTTPException(429, "Слишком много вопросов, попробуйте через час.")

    import anthropic

    try:
        result = get_agent().ask(body.question)
    except anthropic.APIError as exc:
        log.exception("Claude API error")
        return {
            "mode": "search",
            "answer": None,
            "articles": found,
            "note": f"Модель сейчас недоступна ({type(exc).__name__}), показаны найденные статьи.",
        }
    return {
        "mode": "claude",
        "answer": result.answer,
        "answered_from_code": result.answered_from_code,
        "citations": [asdict(c) for c in result.citations],
        "warnings": result.warnings,
        "tool_calls": result.tool_calls,
        "model": result.model,
        "stop_reason": result.stop_reason,
        "articles": found,
    }


@app.post("/api/calc/salary-delay")
def calc_salary_delay(body: DelayInput) -> dict:
    return _calc(
        calculators.salary_delay_compensation,
        body.amount,
        body.key_rate_percent,
        body.due_date,
        body.paid_date,
    )


@app.post("/api/calc/vacation-pay")
def calc_vacation_pay(body: VacationInput) -> dict:
    partial = [(m.calendar_days_in_month, m.days_worked) for m in body.partial_months]
    return _calc(calculators.vacation_pay, body.earnings_12m, body.vacation_days, body.full_months, partial)


@app.post("/api/calc/overtime")
def calc_overtime(body: OvertimeInput) -> dict:
    return _calc(
        calculators.overtime_pay, body.hourly_rate, body.overtime_hours_by_day, body.overtime_hours_before
    )


def _calc(fn, *args) -> dict:
    try:
        return fn(*args).to_dict()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html", media_type="text/html; charset=utf-8")
