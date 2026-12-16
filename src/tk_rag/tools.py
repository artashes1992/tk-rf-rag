"""Tools the model can call: search, read an article, three calculators.

Schemas are strict (every object sets additionalProperties: false), and every
input is validated again here with pydantic before it runs: a manual tool loop
must not trust parsed input.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from . import calculators
from .retrieval import Retriever

MAX_TOP_K = 8


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchInput(_Input):
    query: str
    top_k: int


class ArticleInput(_Input):
    number: str


class DelayInput(_Input):
    amount: float
    key_rate_percent: float
    due_date: date
    paid_date: date


class PartialMonth(_Input):
    calendar_days_in_month: int
    days_worked: int


class VacationInput(_Input):
    earnings_12m: float
    vacation_days: int
    full_months: int
    partial_months: list[PartialMonth]


class OvertimeInput(_Input):
    hourly_rate: float
    overtime_hours_by_day: list[float]
    overtime_hours_before: float = 0


def _obj(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_labor_code",
        "description": (
            "Полнотекстовый поиск по статьям Трудового кодекса РФ (BM25 со стеммингом). "
            "Возвращает номера, названия статей и самые подходящие абзацы. "
            "Ищи словами кодекса («расторжение трудового договора», «сверхурочная работа»), "
            "при слабом результате переформулируй. Номер статьи в запросе («ст. 81») "
            f"сразу ставит эту статью первой. top_k от 1 до {MAX_TOP_K}."
        ),
        "strict": True,
        "input_schema": _obj({"query": {"type": "string"}, "top_k": {"type": "integer"}}),
    },
    {
        "name": "get_article",
        "description": (
            "Полный текст статьи Трудового кодекса РФ по номеру, например «80» или «22.1». "
            "Абзацы пронумерованы, чтобы цитировать дословно."
        ),
        "strict": True,
        "input_schema": _obj({"number": {"type": "string"}}),
    },
    {
        "name": "calc_salary_delay_compensation",
        "description": (
            "Минимальная компенсация за задержку зарплаты по ст. 236: сумма × ключевая ставка × "
            "1/150 × дни задержки (со дня после срока выплаты по день выплаты включительно). "
            "Даты в формате YYYY-MM-DD. Ключевую ставку спроси у пользователя или возьми из вопроса: "
            "в кодексе её нет. Если ставка менялась в период задержки, вызови инструмент для "
            "каждого периода отдельно (due_date — день перед началом периода, paid_date — его "
            "последний день) и сложи результаты."
        ),
        "strict": True,
        "input_schema": _obj(
            {
                "amount": {"type": "number"},
                "key_rate_percent": {"type": "number"},
                "due_date": {"type": "string", "format": "date"},
                "paid_date": {"type": "string", "format": "date"},
            }
        ),
    },
    {
        "name": "calc_vacation_pay",
        "description": (
            "Отпускные: средний дневной заработок × дни отпуска. Полные месяцы — по ст. 139 "
            "(заработок / 12 / 29,3); неполные — по п. 10 Положения о среднем заработке "
            "(Постановление Правительства РФ № 922): 29,3 / дней в месяце × отработанные дни. "
            "earnings_12m — начисленная зарплата за 12 месяцев до отпуска без сумм за "
            "исключаемые периоды (больничный, прошлый отпуск); full_months — полностью "
            "отработанные месяцы; partial_months — неполные месяцы (дней в месяце, отработано "
            "календарных дней), пустой список, если таких нет."
        ),
        "strict": True,
        "input_schema": _obj(
            {
                "earnings_12m": {"type": "number"},
                "vacation_days": {"type": "integer"},
                "full_months": {"type": "integer"},
                "partial_months": {
                    "type": "array",
                    "items": _obj(
                        {
                            "calendar_days_in_month": {"type": "integer"},
                            "days_worked": {"type": "integer"},
                        }
                    ),
                },
            }
        ),
    },
    {
        "name": "calc_overtime_pay",
        "description": (
            "Минимальная оплата сверхурочной работы по ст. 152: в пределах 120 часов в год в "
            "каждый день первые 2 часа × 1,5, остальные × 2; начиная со 121-го часа в году каждый "
            "час × 2. hourly_rate — часовая ставка с компенсационными и стимулирующими выплатами; "
            "overtime_hours_by_day — сверхурочные часы по дням по порядку; overtime_hours_before — "
            "сверхурочные часы, отработанные в этом году до этих дней (0, если неизвестно)."
        ),
        "strict": True,
        "input_schema": _obj(
            {
                "hourly_rate": {"type": "number"},
                "overtime_hours_by_day": {"type": "array", "items": {"type": "number"}},
                "overtime_hours_before": {"type": "number"},
            }
        ),
    },
]

INPUT_MODELS: dict[str, type[_Input]] = {
    "search_labor_code": SearchInput,
    "get_article": ArticleInput,
    "calc_salary_delay_compensation": DelayInput,
    "calc_vacation_pay": VacationInput,
    "calc_overtime_pay": OvertimeInput,
}


class ToolError(Exception):
    """A tool call the model should fix: sent back as an is_error tool_result."""


def run_tool(name: str, raw_input: Any, retriever: Retriever) -> tuple[str, list[str]]:
    """Run one tool call. Returns the text for the model and the article numbers it grounds."""
    model = INPUT_MODELS.get(name)
    if model is None:
        raise ToolError(f"Неизвестный инструмент: {name}")
    try:
        args = model.model_validate(raw_input)
    except ValidationError as exc:
        raise ToolError(f"Неверные аргументы для {name}: {exc.errors(include_url=False)}") from exc

    try:
        if isinstance(args, SearchInput):
            hits = retriever.search(args.query, top_k=max(1, min(args.top_k, MAX_TOP_K)))
            if not hits:
                return "Ничего не найдено. Переформулируй запрос словами кодекса.", []
            payload = [
                {
                    "number": h.article.number,
                    "title": h.article.title,
                    "chapter": h.article.chapter,
                    "passages": h.passages,
                }
                for h in hits
            ]
            return json.dumps(payload, ensure_ascii=False), [h.article.number for h in hits]

        if isinstance(args, ArticleInput):
            article = retriever.corpus.get(args.number)
            if article is None:
                raise ToolError(f"Статьи {args.number} в кодексе нет. Проверь номер через поиск.")
            lines = [article.heading, f"{article.chapter}"]
            if article.repealed:
                lines.append("Статья утратила силу.")
            lines += [f"[{i}] {p}" for i, p in enumerate(article.paragraphs, 1)]
            return "\n".join(lines), [article.number]

        if isinstance(args, DelayInput):
            result = calculators.salary_delay_compensation(
                args.amount, args.key_rate_percent, args.due_date, args.paid_date
            )
        elif isinstance(args, VacationInput):
            result = calculators.vacation_pay(
                args.earnings_12m,
                args.vacation_days,
                args.full_months,
                [(m.calendar_days_in_month, m.days_worked) for m in args.partial_months],
            )
        else:
            assert isinstance(args, OvertimeInput)
            result = calculators.overtime_pay(
                args.hourly_rate, args.overtime_hours_by_day, args.overtime_hours_before
            )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    # A calculator implements its article's formula, so the answer may name that article.
    return json.dumps(result.to_dict(), ensure_ascii=False), [result.article]
