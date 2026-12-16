import json

import pytest

from tk_rag.tools import INPUT_MODELS, MAX_TOP_K, TOOLS, ToolError, run_tool


def walk_objects(schema):
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            yield schema
        for value in schema.values():
            yield from walk_objects(value)
    elif isinstance(schema, list):
        for value in schema:
            yield from walk_objects(value)


@pytest.mark.parametrize("tool", TOOLS, ids=lambda t: t["name"])
def test_schema_is_strict_and_matches_validator(tool):
    assert tool["strict"] is True
    for obj in walk_objects(tool["input_schema"]):
        assert obj["additionalProperties"] is False
        assert sorted(obj["required"]) == sorted(obj["properties"])
    fields = INPUT_MODELS[tool["name"]].model_fields
    assert sorted(fields) == sorted(tool["input_schema"]["properties"])


def test_search_clamps_top_k(retriever):
    output, articles = run_tool("search_labor_code", {"query": "отпуск", "top_k": 100}, retriever)
    assert len(json.loads(output)) == len(articles) <= MAX_TOP_K


def test_get_article_numbers_paragraphs(retriever):
    output, articles = run_tool("get_article", {"number": "ст. 80"}, retriever)
    assert articles == ["80"]
    assert output.splitlines()[0].startswith("Статья 80.")
    assert "[1] Работник имеет право" in output


def test_calculator_tool_grounds_its_article(retriever):
    output, articles = run_tool(
        "calc_overtime_pay", {"hourly_rate": 400, "overtime_hours_by_day": [2]}, retriever
    )
    assert json.loads(output)["result"] == 1200.0
    assert articles == ["152"]


def test_bad_calculator_input_is_a_tool_error(retriever):
    with pytest.raises(ToolError):
        run_tool("calc_overtime_pay", {"hourly_rate": -1, "overtime_hours_by_day": [2]}, retriever)
    with pytest.raises(ToolError):
        run_tool(
            "calc_overtime_pay", {"hourly_rate": 400, "overtime_hours_by_day": [2], "extra": 1}, retriever
        )
    with pytest.raises(ToolError):
        run_tool("delete_everything", {}, retriever)
