"""The MCP server: tools, structured results and errors, in process and over HTTP."""

import pytest
from fastapi.testclient import TestClient
from mcp import Client

from tk_rag import api
from tk_rag.mcp_server import MCP_PATH, server

TOOL_NAMES = {
    "search_labor_code",
    "get_article",
    "calc_salary_delay_compensation",
    "calc_vacation_pay",
    "calc_overtime_pay",
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_tools_are_listed_read_only_with_output_schemas():
    async with Client(server) as client:
        tools = (await client.list_tools()).tools
    assert {t.name for t in tools} == TOOL_NAMES
    assert all(t.annotations.read_only_hint and not t.annotations.destructive_hint for t in tools)
    assert all(t.output_schema for t in tools)


@pytest.mark.anyio
async def test_search_returns_structured_hits():
    async with Client(server) as client:
        result = await client.call_tool("search_labor_code", {"query": "Сколько длится испытательный срок?"})
    assert not result.is_error
    hits = result.structured_content["result"]
    assert len(hits) == 5
    assert "70" in [h["number"] for h in hits]
    assert all(h["passages"] and h["url"].startswith("https://") for h in hits)


@pytest.mark.anyio
async def test_errors_come_back_as_tool_errors():
    async with Client(server) as client:
        missing = await client.call_tool("get_article", {"number": "999"})
        too_short = await client.call_tool("search_labor_code", {"query": "a"})
        bad_input = await client.call_tool(
            "calc_overtime_pay", {"hourly_rate": -1, "overtime_hours_by_day": [2]}
        )
    assert missing.is_error and "999" in missing.content[0].text
    assert too_short.is_error
    assert bad_input.is_error


@pytest.mark.anyio
async def test_calculator_names_its_article():
    async with Client(server) as client:
        result = await client.call_tool(
            "calc_overtime_pay", {"hourly_rate": 500, "overtime_hours_by_day": [3]}
        )
    assert not result.is_error
    # Art. 152: the first two hours at 1.5x, the rest at 2x: 2 * 750 + 1 * 1000.
    assert result.structured_content["article"] == "152"
    assert result.structured_content["result"] == 2500


def test_web_app_serves_mcp_over_http():
    client = TestClient(api.app)
    headers = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-06-18"}

    listed = client.post(MCP_PATH, headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert listed.status_code == 200
    assert {t["name"] for t in listed.json()["result"]["tools"]} == TOOL_NAMES

    call = {"name": "get_article", "arguments": {"number": "80"}}
    read = client.post(
        MCP_PATH, headers=headers, json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": call}
    )
    assert read.status_code == 200
    assert read.json()["result"]["structuredContent"]["number"] == "80"
    assert client.get("/api/health").json()["mcp"] == MCP_PATH
