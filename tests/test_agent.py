import json
from types import SimpleNamespace

import pytest
from conftest import FakeClient, final, response, text_block, tool_block

from tk_rag.agent import ANSWER_SCHEMA, LaborCodeAgent, echo_blocks, labor_code_refs, quote_in_text

QUOTE_80 = "предупредив об этом работодателя в письменной форме не позднее чем за две недели"


def make_agent(retriever, responses, **kwargs):
    client = FakeClient(responses)
    return LaborCodeAgent(retriever, client=client, **kwargs), client.messages


def test_tool_loop_returns_verified_citation(retriever):
    agent, api = make_agent(
        retriever,
        [
            response(
                "tool_use",
                tool_block(
                    "t1", "search_labor_code", {"query": "уволиться по собственному желанию", "top_k": 3}
                ),
            ),
            response("tool_use", tool_block("t2", "get_article", {"number": "80"})),
            final(
                "Нужно предупредить работодателя письменно за две недели (ст. 80 ТК РФ).",
                [{"article": "80", "quote": QUOTE_80}],
            ),
        ],
    )
    result = agent.ask("За сколько предупреждать об увольнении?")

    assert result.answered_from_code
    assert [c.status for c in result.citations] == ["verified"]
    assert result.citations[0].title.startswith("Расторжение трудового договора по инициативе работника")
    assert result.warnings == []
    assert [c["name"] for c in result.tool_calls] == ["search_labor_code", "get_article"]
    assert result.usage["input_tokens"] == 300

    # The tool results went back in one user message, after the assistant turn.
    second = api.requests[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    tool_result = second[2]["content"][0]
    assert tool_result["tool_use_id"] == "t1" and tool_result["is_error"] is False
    assert any(hit["number"] == "80" for hit in json.loads(tool_result["content"]))


def test_request_settings(retriever):
    agent, api = make_agent(retriever, [final("Ответ.", [])])
    agent.ask("Вопрос")
    request = api.requests[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["output_config"]["effort"] == "medium"
    assert request["output_config"]["format"] == {"type": "json_schema", "schema": ANSWER_SCHEMA}
    assert request["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in request["betas"]
    assert request["cache_control"] == {"type": "ephemeral"}
    assert "thinking" not in request  # Opus 5.5 always thinks; depth is set by effort
    assert all(tool["strict"] for tool in request["tools"])


def test_made_up_quote_and_article_are_flagged(retriever):
    agent, _ = make_agent(
        retriever,
        [
            response("tool_use", tool_block("t1", "get_article", {"number": "80"})),
            final(
                "Можно уйти за три дня (ст. 80 ТК РФ, ст. 999 ТК РФ).",
                [
                    {"article": "80", "quote": "работник вправе уйти за три дня"},
                    {"article": "999", "quote": "что угодно"},
                ],
            ),
        ],
    )
    result = agent.ask("Можно уйти за три дня?")
    assert [c.status for c in result.citations] == ["quote_not_found", "unknown_article"]
    assert any("999" in w for w in result.warnings)
    assert any("не найденных" in w for w in result.warnings)


def test_article_named_but_never_opened_is_flagged(retriever):
    agent, _ = make_agent(retriever, [final("Это прогул, ст. 81 ТК РФ.", [])])
    result = agent.ask("Что будет за прогул?")
    assert result.warnings == ["Ст. 81 упомянута в ответе, но модель не открывала её текст."]


def test_tool_errors_go_back_to_the_model(retriever):
    agent, api = make_agent(
        retriever,
        [
            response(
                "tool_use",
                tool_block("t1", "get_article", {"number": "9999"}),
                tool_block("t2", "search_labor_code", {"query": "отпуск"}),  # top_k missing
            ),
            final("Не нашёл.", [], answered=False),
        ],
    )
    result = agent.ask("Статья 9999?")
    results = api.requests[1]["messages"][2]["content"]
    assert [r["is_error"] for r in results] == [True, True]
    assert "9999" in results[0]["content"]
    assert "top_k" in results[1]["content"]
    assert [c["is_error"] for c in result.tool_calls] == [True, True]


def test_refusal_returns_message_without_reading_content(retriever):
    refusal = response("refusal")
    refusal.stop_details = SimpleNamespace(category=None)
    agent, _ = make_agent(retriever, [refusal])
    result = agent.ask("...")
    assert result.stop_reason == "refusal"
    assert not result.answered_from_code


def test_iteration_limit_stops_the_loop(retriever):
    looping = [response("tool_use", tool_block(f"t{i}", "get_article", {"number": "80"})) for i in range(3)]
    agent, api = make_agent(retriever, looping, max_iterations=3)
    result = agent.ask("...")
    assert result.stop_reason == "max_iterations"
    assert len(api.requests) == 3


def test_after_fallback_only_the_new_models_tool_calls_run(retriever):
    declined_thinking = SimpleNamespace(type="thinking", thinking="...")
    declined_call = tool_block("old", "get_article", {"number": "1"})
    marker = SimpleNamespace(type="fallback")
    new_call = tool_block("new", "get_article", {"number": "80"})
    agent, api = make_agent(
        retriever,
        [
            response("tool_use", declined_thinking, declined_call, marker, text_block("Смотрю."), new_call),
            final("Ответ.", []),
        ],
    )
    agent.ask("...")
    echoed = api.requests[1]["messages"][1]["content"]
    assert [b.type for b in echoed] == ["fallback", "text", "tool_use"]
    results = api.requests[1]["messages"][2]["content"]
    assert [r["tool_use_id"] for r in results] == ["new"]


def test_echo_blocks_without_fallback_keeps_everything():
    blocks = [SimpleNamespace(type="thinking"), SimpleNamespace(type="text")]
    assert echo_blocks(blocks) == blocks


@pytest.mark.parametrize(
    "quote",
    [
        QUOTE_80,
        "Работник имеет право расторгнуть трудовой договор ... не позднее чем за две недели",
        "«предупредив об этом работодателя в письменной форме»",
        "  Работник   имеет право расторгнуть трудовой договор.  ",
    ],
)
def test_quote_matching_tolerates_spacing_quotes_and_ellipses(corpus, quote):
    assert quote_in_text(quote, corpus.get("80").text)


def test_quote_matching_rejects_paraphrase_and_wrong_order(corpus):
    text = corpus.get("80").text
    assert not quote_in_text("работник может уволиться за две недели", text)
    assert not quote_in_text("Течение указанного срока ... Работник имеет право расторгнуть", text)
    assert not quote_in_text(" ... ", text)


def test_refs_to_other_codes_are_not_checked():
    text = "См. ст. 80 ТК РФ и ст. 1259 ГК РФ, ст. 5.27 КоАП РФ, статью 15 Федерального закона, ст. 81."
    assert labor_code_refs(text) == ["80", "81"]
    # Abbreviations must be whole words: "указаны" is not УК, "сказано" is not СК.
    assert labor_code_refs("В ст. 81 указаны основания, в ст. 80 сказано про срок.") == ["81", "80"]
