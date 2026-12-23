import json
import urllib.error

import pytest

from tk_rag import local_agent
from tk_rag.agent import ANSWER_SCHEMA, LaborCodeAgent, llm_mode, make_agent
from tk_rag.local_agent import (
    ARTICLE_NUMBER_PATTERN,
    FINAL_PROMPT,
    MIN_QUOTE_LENGTH,
    OPENAI_TOOLS,
    RESPONSE_FORMAT,
    LLMError,
    LocalModelAgent,
)

QUOTE_80 = "предупредив об этом работодателя в письменной форме не позднее чем за две недели"


def call(call_id, name, args=None, raw=None):
    arguments = raw if raw is not None else json.dumps(args, ensure_ascii=False)
    return {"id": call_id, "index": 0, "type": "function", "function": {"name": name, "arguments": arguments}}


def chat(content="", calls=None, finish=None, model="qwen3.5:9b"):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {
        "model": model,
        "choices": [
            {"index": 0, "finish_reason": finish or ("tool_calls" if calls else "stop"), "message": message}
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 50},
        },
    }


def answer(text, citations, answered=True):
    return chat(
        json.dumps(
            {"answer": text, "answered_from_code": answered, "citations": citations}, ensure_ascii=False
        )
    )


class FakePost:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, body):
        self.requests.append(json.loads(json.dumps(body)))  # the agent keeps appending to the same list
        return self.responses.pop(0)


def make_agent_with(retriever, responses, **kwargs):
    post = FakePost(responses)
    return LocalModelAgent(retriever, base_url="http://127.0.0.1:11434/v1/", post=post, **kwargs), post


def test_tool_loop_then_a_structured_answer(retriever):
    agent, post = make_agent_with(
        retriever,
        [
            chat(
                calls=[
                    call(
                        "c1", "search_labor_code", {"query": "уволиться по собственному желанию", "top_k": 3}
                    )
                ]
            ),
            chat(calls=[call("c2", "get_article", {"number": "80"})]),
            chat("Нужно предупредить работодателя письменно за две недели, ст. 80 ТК РФ."),
            answer(
                "Предупредить письменно за две недели (ст. 80 ТК РФ).", [{"article": "80", "quote": QUOTE_80}]
            ),
        ],
    )
    result = agent.ask("За сколько предупреждать об увольнении?")

    assert result.answered_from_code and result.warnings == []
    assert [c.status for c in result.citations] == ["verified"]
    assert [c["name"] for c in result.tool_calls] == ["search_labor_code", "get_article"]
    assert result.stop_reason == "end_turn" and result.model == "qwen3.5:9b"
    assert result.usage == {"input_tokens": 400, "output_tokens": 80, "cache_read_input_tokens": 200}

    first, last = post.requests[0], post.requests[-1]
    assert first["tools"] == OPENAI_TOOLS and "response_format" not in first
    assert "tools" not in last and last["response_format"] == RESPONSE_FORMAT
    roles = [m["role"] for m in last["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant", "user"]
    assert last["messages"][-1]["content"] == FINAL_PROMPT
    assert last["messages"][-2]["content"].startswith("Нужно предупредить")
    # Tool calls go back in the request format only, and each result points at its call.
    assert last["messages"][2]["tool_calls"][0] == {
        "id": "c1",
        "type": "function",
        "function": {
            "name": "search_labor_code",
            "arguments": post.requests[1]["messages"][2]["tool_calls"][0]["function"]["arguments"],
        },
    }
    assert last["messages"][3]["tool_call_id"] == "c1"
    assert any(hit["number"] == "80" for hit in json.loads(last["messages"][3]["content"]))


def test_tools_keep_their_strict_schemas():
    names = [t["function"]["name"] for t in OPENAI_TOOLS]
    assert names[:2] == ["search_labor_code", "get_article"] and len(names) == 5
    for tool in OPENAI_TOOLS:
        assert tool["type"] == "function" and tool["function"]["strict"] is True
        assert tool["function"]["parameters"]["additionalProperties"] is False


def test_tool_errors_go_back_to_the_model(retriever):
    agent, post = make_agent_with(
        retriever,
        [
            chat(
                calls=[
                    call("c1", "get_article", raw="{number: 80"),
                    call("c2", "get_article", {"number": "9999"}),
                ]
            ),
            chat(calls=[call("c3", "no_such_tool", {})]),
            chat("Не нашёл."),
            answer("В кодексе ответа нет.", [], answered=False),
        ],
    )
    result = agent.ask("Вопрос")

    assert [c["is_error"] for c in result.tool_calls] == [True, True, True]
    tool_messages = [m for m in post.requests[-1]["messages"] if m["role"] == "tool"]
    assert all(m["content"].startswith("Ошибка:") for m in tool_messages)
    assert "не в формате JSON" in tool_messages[0]["content"]
    assert "9999" in tool_messages[1]["content"]
    assert not result.answered_from_code


def test_quote_and_article_the_model_never_opened_are_flagged(retriever):
    agent, _ = make_agent_with(
        retriever,
        [chat("Две недели."), answer("Две недели (ст. 80 ТК РФ).", [{"article": "80", "quote": "за месяц"}])],
    )
    result = agent.ask("За сколько предупреждать?")

    assert [c.status for c in result.citations] == ["quote_not_found"]
    assert any("не открывала" in w for w in result.warnings)
    assert any("не найденных" in w for w in result.warnings)


def test_local_schema_pins_article_numbers_and_quotes():
    local = RESPONSE_FORMAT["json_schema"]["schema"]["properties"]["citations"]["items"]["properties"]
    assert local["article"]["pattern"] == ARTICLE_NUMBER_PATTERN
    assert local["quote"]["minLength"] == MIN_QUOTE_LENGTH
    claude = ANSWER_SCHEMA["properties"]["citations"]["items"]["properties"]
    assert claude == {"article": {"type": "string"}, "quote": {"type": "string"}}


def test_empty_quote_is_dropped_not_counted_as_bad(retriever):
    agent, _ = make_agent_with(
        retriever,
        [
            chat(calls=[call("c1", "get_article", {"number": "63"})]),
            chat("С 16 лет."),
            answer("С 16 лет (ст. 63 ТК РФ).", [{"article": "63", "quote": " "}]),
        ],
    )
    result = agent.ask("С какого возраста можно работать?")
    assert result.citations == [] and result.warnings == []


def test_off_schema_answer_is_reported(retriever):
    agent, _ = make_agent_with(retriever, [chat("Черновик."), chat('{"text": "нет поля answer"}')])
    result = agent.ask("Вопрос")
    assert not result.answered_from_code and result.warnings == ["Ответ пришёл не по схеме."]


def test_iteration_limit_stops_the_loop(retriever):
    loop = [chat(calls=[call(f"c{i}", "get_article", {"number": "80"})]) for i in range(3)]
    agent, post = make_agent_with(retriever, loop, max_iterations=3)
    result = agent.ask("Вопрос")
    assert result.stop_reason == "max_iterations" and len(post.requests) == 3


def test_length_limit_stops_with_a_message(retriever):
    agent, _ = make_agent_with(retriever, [chat("обрыв", finish="length")])
    result = agent.ask("Вопрос")
    assert result.stop_reason == "max_tokens" and not result.answered_from_code


def test_settings_come_from_the_environment(retriever, monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "llama3.3:70b")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "low")
    agent, post = make_agent_with(retriever, [chat("Ответ."), answer("Ответ.", [])])
    agent.ask("Вопрос")
    assert agent.base_url == "http://127.0.0.1:11434/v1"
    assert post.requests[0]["model"] == "llama3.3:70b"
    assert post.requests[0]["reasoning_effort"] == "low"
    assert post.requests[0]["max_tokens"] == 8000


def test_server_errors_become_llm_error(retriever, monkeypatch):
    def refuse(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(local_agent.urllib.request, "urlopen", refuse)
    with pytest.raises(LLMError, match="URLError"):
        LocalModelAgent(retriever).ask("Вопрос")

    agent, _ = make_agent_with(retriever, [{"error": "model not found"}])
    with pytest.raises(LLMError, match="Unexpected response"):
        agent.ask("Вопрос")


def test_llm_mode_picks_the_agent(retriever, monkeypatch):
    monkeypatch.delenv("TK_RAG_LLM", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert llm_mode() is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert llm_mode() == "claude" and isinstance(make_agent(retriever), LaborCodeAgent)
    monkeypatch.setenv("TK_RAG_LLM", "openai")
    assert llm_mode() == "local" and isinstance(make_agent(retriever), LocalModelAgent)
