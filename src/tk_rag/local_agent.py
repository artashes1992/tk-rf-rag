"""The same agent on a local model through an OpenAI-compatible API (Ollama, vLLM, llama.cpp server).

It shares the system prompt, the five tools, the answer schema and every check with the Claude
agent in agent.py. Two things differ because of local servers. With a JSON response format the
models served by Ollama stop calling tools and answer from memory, so the tool loop runs without a
format and the answer is asked for in one more request, with the JSON schema and without tools.
And the HTTP call is plain urllib, so any server with /v1/chat/completions works, no SDK needed.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from .agent import ANSWER_SCHEMA, MAX_ITERATIONS, SYSTEM_PROMPT, AgentAnswer, finish_answer
from .retrieval import Retriever
from .tools import TOOLS, ToolError, run_tool

log = logging.getLogger("tk_rag.local_agent")

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL = "qwen3.5:9b"

FINAL_PROMPT = (
    "Теперь дай итоговый ответ по схеме. В citations — только дословные фрагменты статей, "
    "которые ты открыл через get_article, в article — номер статьи."
)

OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["input_schema"],
            "strict": True,
        },
    }
    for tool in TOOLS
]

# The local schema is stricter than the Claude one: on dev questions a 9B model wrote explanations
# into the article field and left empty quotes. Ollama enforces pattern and minLength while sampling.
ARTICLE_NUMBER_PATTERN = r"^[0-9]{1,3}(\.[0-9]{1,2})?$"
MIN_QUOTE_LENGTH = 20
LOCAL_ANSWER_SCHEMA: dict[str, Any] = copy.deepcopy(ANSWER_SCHEMA)
_citation = LOCAL_ANSWER_SCHEMA["properties"]["citations"]["items"]["properties"]
_citation["article"]["pattern"] = ARTICLE_NUMBER_PATTERN
_citation["quote"]["minLength"] = MIN_QUOTE_LENGTH

RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {"name": "labor_code_answer", "schema": LOCAL_ANSWER_SCHEMA, "strict": True},
}

Post = Callable[[dict[str, Any]], dict[str, Any]]


class LLMError(RuntimeError):
    """The model server is unreachable or returned something unusable."""


class LocalModelAgent:
    def __init__(
        self,
        retriever: Retriever,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        max_iterations: int = MAX_ITERATIONS,
        max_tokens: int = 8000,
        timeout: float = 300.0,
        post: Post | None = None,
    ) -> None:
        self.retriever = retriever
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or None
        self.reasoning_effort = reasoning_effort or os.environ.get("OPENAI_REASONING_EFFORT") or None
        self.max_iterations = max_iterations
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._post = post or self._http_post
        self.system = SYSTEM_PROMPT.format(edition=retriever.corpus.edition)

    def _http_post(self, body: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", json.dumps(body).encode(), headers
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise LLMError(f"HTTP {exc.code}: {detail}") from exc
        except (OSError, ValueError) as exc:  # connection errors, timeouts, a body that is not JSON
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc

    def _chat(self, messages: list[dict[str, Any]], **extra: Any) -> tuple[dict[str, Any], str | None, dict]:
        body = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens, **extra}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        data = self._post(body)
        try:
            choice = data["choices"][0]
            return data, choice.get("finish_reason"), choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected response: {str(data)[:300]}") from exc

    def ask(self, question: str) -> AgentAnswer:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": question},
        ]
        grounded: set[str] = set()
        tool_calls: list[dict[str, Any]] = []
        usage: dict[str, int] = {}
        served_by = self.model

        def stopped(answer: str, reason: str) -> AgentAnswer:
            return AgentAnswer(
                answer, False, tool_calls=tool_calls, stop_reason=reason, model=served_by, usage=usage
            )

        for _ in range(self.max_iterations):
            data, finish, message = self._chat(messages, tools=OPENAI_TOOLS)
            served_by = data.get("model") or served_by
            _add_usage(usage, data.get("usage"))
            if finish == "length":
                return stopped("Ответ не поместился в лимит длины. Задайте вопрос уже.", "max_tokens")
            calls = message.get("tool_calls") or []
            if not calls:
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or "",
                    "tool_calls": [_echo_call(call) for call in calls],
                }
            )
            for call in calls:
                output = self._run_call(call, grounded, tool_calls)
                messages.append({"role": "tool", "tool_call_id": call.get("id") or "", "content": output})
        else:
            return stopped("Не удалось закончить ответ за отведённое число шагов.", "max_iterations")

        # The model has stopped calling tools; its text is the draft for the structured answer.
        draft = (message.get("content") or "").strip()
        if draft:
            messages.append({"role": "assistant", "content": draft})
        messages.append({"role": "user", "content": FINAL_PROMPT})
        data, finish, message = self._chat(messages, response_format=RESPONSE_FORMAT)
        _add_usage(usage, data.get("usage"))
        if finish == "length":
            return stopped("Ответ не поместился в лимит длины. Задайте вопрос уже.", "max_tokens")

        result = finish_answer(message.get("content") or "", grounded, self.retriever.corpus)
        result.tool_calls, result.model, result.usage = tool_calls, served_by, usage
        result.stop_reason = "end_turn"
        return result

    def _run_call(self, call: dict[str, Any], grounded: set[str], tool_calls: list[dict[str, Any]]) -> str:
        function = call.get("function") or {}
        name = function.get("name") or ""
        raw = function.get("arguments")
        args: Any = raw
        try:
            args = json.loads(raw) if isinstance(raw, str) else (raw or {})
            output, articles = run_tool(name, args, self.retriever)
            grounded.update(articles)
            is_error = False
        except json.JSONDecodeError:
            output, is_error = f"Ошибка: аргументы {name} не в формате JSON.", True
        except ToolError as exc:
            output, is_error = f"Ошибка: {exc}", True
        tool_calls.append({"name": name, "input": args, "is_error": is_error})
        log.info("tool %s %s error=%s", name, json.dumps(args, ensure_ascii=False), is_error)
        return output


def _echo_call(call: dict[str, Any]) -> dict[str, Any]:
    """A tool call as the assistant turn sends it back: only the fields of the request format."""
    function = call.get("function") or {}
    arguments = function.get("arguments")
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments or {}, ensure_ascii=False)
    return {
        "id": call.get("id") or "",
        "type": "function",
        "function": {"name": function.get("name") or "", "arguments": arguments},
    }


def _add_usage(total: dict[str, int], usage: Any) -> None:
    if not isinstance(usage, dict):
        return
    counts = {
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "cache_read_input_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
    }
    for key, value in counts.items():
        if isinstance(value, int):
            total[key] = total.get(key, 0) + value
