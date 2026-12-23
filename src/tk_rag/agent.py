"""Claude agent: a manual tool loop over the Labor Code with verified citations.

The loop is written by hand (not the SDK tool runner) to keep a full trace of
tool calls, cap the number of iterations and run in tests with a fake client.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

from .retrieval import ARTICLE_REF_RE, Retriever
from .text import normalize
from .tools import TOOLS, ToolError, run_tool

log = logging.getLogger("tk_rag.agent")

DEFAULT_MODEL = "claude-opus-5-5"
MAX_ITERATIONS = 8
FALLBACK_BETA = "server-side-fallback-2026-07-01"

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "answered_from_code": {"type": "boolean"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"article": {"type": "string"}, "quote": {"type": "string"}},
                "required": ["article", "quote"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answer", "answered_from_code", "citations"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """\
Ты отвечаешь на вопросы о трудовом праве по тексту Трудового кодекса РФ (редакция от {edition}). \
Текст кодекса доступен только через инструменты, поэтому опирайся на то, что они вернули, а не на память: \
кодекс часто меняется, и номер или формулировка из памяти могут быть устаревшими.

Как работать:
1. Найди нормы через search_labor_code. Бытовые слова переводи в термины кодекса \
(«уволили» — «расторжение трудового договора», «переработка» — «сверхурочная работа»). \
Если результат слабый, переформулируй запрос.
2. Прежде чем ссылаться на статью, открой её через get_article и прочитай целиком: \
исключения часто стоят в последних абзацах.
3. Для расчётов используй калькуляторы, а не считай сам. Если для расчёта не хватает данных \
(например, ключевой ставки ЦБ), скажи, каких именно.

Ответ:
- answer: по существу и простым языком, 3–8 предложений, со ссылками вида «ст. 80 ТК РФ». \
Где ответ зависит от деталей (трудовой договор, локальные акты, коллективный договор, судебная практика), \
так и скажи. Это справка по тексту закона, а не консультация юриста.
- citations: дословные фрагменты статей, на которых держится ответ (одно-два предложения \
на фрагмент, без пересказа). Каждый фрагмент проверяется по тексту статьи.
- answered_from_code: false, если в кодексе ответа нет или вопрос не о трудовом праве. \
Тогда прямо скажи об этом в answer и не придумывай норму.
"""

# An article number followed by another code or law ("ст. 1259 ГК РФ") is not from this corpus.
OTHER_LAW_RE = re.compile(
    r"\s*(?:(?:гк|коап|ук|нк|гпк|апк|жк|ск|фз)\b|федеральн|закон|конституц|постановлен|"
    r"гражданск|налогов|уголовн|семейн|жилищн|административн|бюджетн)",
    re.IGNORECASE,
)


@dataclass
class Citation:
    article: str
    quote: str
    status: str  # verified | quote_not_found | unknown_article
    title: str | None = None
    url: str | None = None


@dataclass
class AgentAnswer:
    answer: str
    answered_from_code: bool
    citations: list[Citation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = "end_turn"
    model: str | None = None
    usage: dict[str, int] = field(default_factory=dict)


def echo_blocks(content: list[Any]) -> list[Any]:
    """Content to send back as the assistant turn.

    After a server-side fallback the blocks before the last ``fallback`` block
    come from the model that declined: only its text and the fallback marker
    itself are echoed, its thinking and tool calls are dropped.
    """
    boundary = max((i for i, b in enumerate(content) if b.type == "fallback"), default=-1)
    return [b for i, b in enumerate(content) if i >= boundary or b.type in ("text", "fallback")]


def _quote_key(text: str) -> str:
    text = normalize(text)
    text = re.sub(r"[«»“”„\"']", '"', text)
    text = re.sub(r"[‐-―−-]", "-", text)
    return re.sub(r"\s+", " ", text).strip(' ."')


def quote_in_text(quote: str, text: str) -> bool:
    """True when every fragment of the quote (split at ellipses) occurs in the text in order."""
    haystack = _quote_key(text)
    fragments = [_quote_key(f) for f in re.split(r"\.\.\.|…", quote)]
    fragments = [f for f in fragments if f]
    if not fragments:
        return False
    position = 0
    for fragment in fragments:
        found = haystack.find(fragment, position)
        if found < 0:
            return False
        position = found + len(fragment)
    return True


def labor_code_refs(answer: str) -> list[str]:
    """Article numbers the answer cites from the Labor Code (other codes are skipped)."""
    refs = []
    for match in ARTICLE_REF_RE.finditer(answer):
        if not OTHER_LAW_RE.match(answer, match.end()):
            refs.append(match.group(1))
    return refs


class LaborCodeAgent:
    def __init__(
        self,
        retriever: Retriever,
        client: Any = None,
        model: str | None = None,
        effort: str | None = None,
        max_iterations: int = MAX_ITERATIONS,
    ) -> None:
        self.retriever = retriever
        self._client = client
        self.model = model or os.environ.get("TK_RAG_MODEL", DEFAULT_MODEL)
        self.effort = effort or os.environ.get("TK_RAG_EFFORT", "medium")
        self.max_iterations = max_iterations
        self.system = SYSTEM_PROMPT.format(edition=retriever.corpus.edition)

    @property
    def client(self) -> Any:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def _create(self, messages: list[dict[str, Any]]) -> Any:
        return self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=self.system,
            tools=TOOLS,
            messages=messages,
            output_config={
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
            },
            cache_control={"type": "ephemeral"},
            # On a policy decline the API retries on its default fallback model.
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )

    def ask(self, question: str) -> AgentAnswer:
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        grounded: set[str] = set()
        tool_calls: list[dict[str, Any]] = []
        usage: dict[str, int] = {}
        served_by = None

        for _ in range(self.max_iterations):
            response = self._create(messages)
            served_by = response.model
            _add_usage(usage, response.usage)

            if response.stop_reason == "refusal":
                category = getattr(getattr(response, "stop_details", None), "category", None)
                log.warning("refusal, category=%s", category)
                return AgentAnswer(
                    "Модель отказалась отвечать на этот вопрос.",
                    False,
                    tool_calls=tool_calls,
                    stop_reason="refusal",
                    model=served_by,
                    usage=usage,
                )
            if response.stop_reason == "max_tokens":
                return AgentAnswer(
                    "Ответ не поместился в лимит длины. Задайте вопрос уже.",
                    False,
                    tool_calls=tool_calls,
                    stop_reason="max_tokens",
                    model=served_by,
                    usage=usage,
                )

            content = echo_blocks(list(response.content))
            messages.append({"role": "assistant", "content": content})

            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason == "tool_use":
                results = []
                for block in (b for b in content if b.type == "tool_use"):
                    try:
                        output, articles = run_tool(block.name, block.input, self.retriever)
                        grounded.update(articles)
                        is_error = False
                    except ToolError as exc:
                        output, is_error = str(exc), True
                    tool_calls.append({"name": block.name, "input": block.input, "is_error": is_error})
                    log.info(
                        "tool %s %s error=%s",
                        block.name,
                        json.dumps(block.input, ensure_ascii=False),
                        is_error,
                    )
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": output,
                            "is_error": is_error,
                        }
                    )
                messages.append({"role": "user", "content": results})
                continue

            text = "".join(b.text for b in content if b.type == "text")
            result = self._finish(text, grounded)
            result.tool_calls, result.model, result.usage = tool_calls, served_by, usage
            result.stop_reason = response.stop_reason
            return result

        return AgentAnswer(
            "Не удалось закончить ответ за отведённое число шагов.",
            False,
            tool_calls=tool_calls,
            stop_reason="max_iterations",
            model=served_by,
            usage=usage,
        )

    def _finish(self, text: str, grounded: set[str]) -> AgentAnswer:
        return finish_answer(text, grounded, self.retriever.corpus)


def finish_answer(text: str, grounded: set[str], corpus: Any) -> AgentAnswer:
    """Parse the JSON answer and check it: every quote against the text of its article and every
    article named in the answer against the articles the model actually opened."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return AgentAnswer(text.strip(), False, warnings=["Ответ пришёл не в формате JSON."])
    if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
        return AgentAnswer(text.strip(), False, warnings=["Ответ пришёл не по схеме."])

    citations = []
    for item in data.get("citations") or []:
        if not str(item.get("quote", "")).strip():
            continue  # an empty quote claims nothing, so there is nothing to check
        article = corpus.get(item["article"])
        if article is None:
            citations.append(Citation(item["article"], item["quote"], "unknown_article"))
            continue
        status = "verified" if quote_in_text(item["quote"], article.text) else "quote_not_found"
        citations.append(Citation(article.number, item["quote"], status, article.title, article.url))

    warnings = []
    for number in dict.fromkeys(labor_code_refs(data["answer"])):
        article = corpus.get(number)
        if article is None:
            warnings.append(f"В ответе упомянута ст. {number}, такой статьи в ТК РФ нет.")
        elif article.number not in grounded:
            warnings.append(f"Ст. {number} упомянута в ответе, но модель не открывала её текст.")
    bad = [c for c in citations if c.status != "verified"]
    if bad:
        warnings.append(f"Цитат, не найденных в тексте статей: {len(bad)}.")
    return AgentAnswer(data["answer"], bool(data.get("answered_from_code")), citations, warnings)


def llm_mode() -> str | None:
    """Who answers: "local" (TK_RAG_LLM=openai), "claude" (ANTHROPIC_API_KEY) or None (search only)."""
    if os.environ.get("TK_RAG_LLM", "").strip().lower() == "openai":
        return "local"
    return "claude" if os.environ.get("ANTHROPIC_API_KEY") else None


def make_agent(retriever: Retriever) -> Any:
    """The agent for llm_mode(): the local model over an OpenAI-compatible API or Claude."""
    if llm_mode() == "local":
        from .local_agent import LocalModelAgent

        return LocalModelAgent(retriever)
    return LaborCodeAgent(retriever)


def _add_usage(total: dict[str, int], usage: Any) -> None:
    for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
        value = getattr(usage, key, None)
        if isinstance(value, int):
            total[key] = total.get(key, 0) + value
