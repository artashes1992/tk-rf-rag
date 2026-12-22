"""MCP server: search the Labor Code, read its articles, run the three calculators.

Any MCP client can use these tools: Claude Code, Claude Desktop, Cursor or an agent framework.

    tk-rag-mcp                                    # stdio, for a client on this machine
    claude mcp add tk-rf-rag -- tk-rag-mcp
    claude mcp add --transport http tk-rf-rag https://tk-rf-rag.vercel.app/mcp

The web app serves the same tools over Streamable HTTP at /mcp (HTTPEndpoint below).
The search follows TK_RAG_RETRIEVAL, as everywhere else (see index.py).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import date
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from . import __version__, calculators
from .index import get_retriever
from .tools import TOOLS, PartialMonth

MCP_PATH = "/mcp"
INSTRUCTIONS = (
    "Трудовой кодекс РФ: поиск статей, полный текст статьи и калькуляторы по ст. 236, 139 и 152. "
    "Найди статьи через search_labor_code, открой нужные через get_article и отвечай по их тексту, "
    "называя номера статей. Суммы считай калькуляторами, а не в уме. "
    "Это справка по тексту закона, а не юридическая консультация."
)
# Every tool reads the text of a public law or computes a formula: nothing changes, nothing leaves.
READ_ONLY = ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
)
DESCRIPTIONS = {tool["name"]: tool["description"] for tool in TOOLS}

server = MCPServer(
    name="tk-rf-rag",
    title="Трудовой кодекс РФ",
    instructions=INSTRUCTIONS,
    website_url="https://tk-rf-rag.vercel.app",
    version=__version__,
    log_level=None,  # the web app imports this module and keeps its own logging setup
)


class SearchHit(BaseModel):
    number: str
    title: str
    chapter: str
    passages: list[str] = Field(description="Самые подходящие абзацы статьи")
    url: str


class ArticleText(BaseModel):
    number: str
    title: str
    section: str
    chapter: str
    repealed: bool
    paragraphs: list[str]
    url: str


class Calculation(BaseModel):
    article: str = Field(description="Статья ТК РФ, по которой посчитано")
    result: float = Field(description="Сумма в рублях")
    formula: str
    details: dict[str, Any]


@server.tool(annotations=READ_ONLY)
def search_labor_code(
    query: Annotated[str, Field(min_length=2, max_length=500, description="Вопрос или слова для поиска")],
    top_k: Annotated[int, Field(ge=1, le=10, description="Сколько статей вернуть")] = 5,
) -> list[SearchHit]:
    """Ищет статьи Трудового кодекса РФ по вопросу, заданному обычными словами или словами кодекса.

    Возвращает статьи с самыми подходящими абзацами. Номер статьи в запросе («ст. 81») ставит
    эту статью первой. При слабом результате переформулируй запрос словами кодекса.
    """
    return [
        SearchHit(
            number=hit.article.number,
            title=hit.article.title,
            chapter=hit.article.chapter,
            passages=hit.passages,
            url=hit.article.url,
        )
        for hit in get_retriever().search(query, top_k=top_k)
    ]


@server.tool(annotations=READ_ONLY, description=DESCRIPTIONS["get_article"])
def get_article(
    number: Annotated[str, Field(min_length=1, max_length=20, description="Номер статьи: «80», «22.1»")],
) -> ArticleText:
    article = get_retriever().corpus.get(number)
    if article is None:
        raise ToolError(f"Статьи {number} в ТК РФ нет. Найди нужный номер через search_labor_code.")
    return ArticleText(
        number=article.number,
        title=article.title,
        section=article.section,
        chapter=article.chapter,
        repealed=article.repealed,
        paragraphs=article.paragraphs,
        url=article.url,
    )


def _calc(fn: Callable[..., calculators.CalcResult], *args: Any) -> Calculation:
    try:
        return Calculation(**fn(*args).to_dict())
    except ValueError as exc:  # the calculators explain bad input in their messages
        raise ToolError(str(exc)) from exc


@server.tool(annotations=READ_ONLY, description=DESCRIPTIONS["calc_salary_delay_compensation"])
def calc_salary_delay_compensation(
    amount: float, key_rate_percent: float, due_date: date, paid_date: date
) -> Calculation:
    return _calc(calculators.salary_delay_compensation, amount, key_rate_percent, due_date, paid_date)


@server.tool(annotations=READ_ONLY, description=DESCRIPTIONS["calc_vacation_pay"])
def calc_vacation_pay(
    earnings_12m: float, vacation_days: int, full_months: int, partial_months: list[PartialMonth]
) -> Calculation:
    partial = [(m.calendar_days_in_month, m.days_worked) for m in partial_months]
    return _calc(calculators.vacation_pay, earnings_12m, vacation_days, full_months, partial)


@server.tool(annotations=READ_ONLY, description=DESCRIPTIONS["calc_overtime_pay"])
def calc_overtime_pay(
    hourly_rate: float, overtime_hours_by_day: list[float], overtime_hours_before: float = 0
) -> Calculation:
    return _calc(calculators.overtime_pay, hourly_rate, overtime_hours_by_day, overtime_hours_before)


# DNS rebinding protection guards local servers that can reach private data. These tools read a
# public law and compute formulas, and the public deployment must answer on its own host name.
HTTP_SECURITY = TransportSecuritySettings(enable_dns_rebinding_protection=False)


class HTTPEndpoint:
    """Streamable HTTP for the web app's /mcp route: stateless, plain JSON responses.

    The SDK's session manager runs inside a run() context that normally lives in the ASGI
    lifespan. A serverless host may never send lifespan events, so every request gets a fresh
    stateless manager. Stateless mode keeps nothing between requests, so nothing is lost.
    """

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        app = server.streamable_http_app(
            streamable_http_path=MCP_PATH,
            stateless_http=True,
            json_response=True,
            transport_security=HTTP_SECURITY,
        )
        async with app.router.lifespan_context(app):
            await app(scope, receive, send)


def main() -> None:
    parser = argparse.ArgumentParser(prog="tk-rag-mcp", description="MCP server for the Russian Labor Code")
    parser.add_argument("--http", action="store_true", help="serve Streamable HTTP instead of stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    if args.http:
        server.run("streamable-http", host=args.host, port=args.port, stateless_http=True, json_response=True)
    else:
        server.run()


if __name__ == "__main__":
    main()
