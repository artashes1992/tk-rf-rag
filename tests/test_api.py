import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from tk_rag import api
from tk_rag.agent import AgentAnswer, Citation
from tk_rag.local_agent import LLMError


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("TK_RAG_LLM", raising=False)
    monkeypatch.setattr(api, "ask_limiter", api._RateLimiter(100))
    return TestClient(api.app)


class FakeAgent:
    def __init__(self, error: Exception | None = None):
        self.error = error

    def ask(self, question):
        if self.error:
            raise self.error
        return AgentAnswer(
            "Ответ (ст. 80 ТК РФ).",
            True,
            [Citation("80", "не позднее чем за две недели", "verified", "Расторжение…", "https://example")],
        )


def test_health_reports_search_mode_without_key(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["mode"] == "search"
    assert body["articles"] > 500


def test_search_puts_named_article_first(client):
    results = client.post("/api/search", json={"query": "что сказано в ст. 81", "top_k": 3}).json()["results"]
    assert results[0]["number"] == "81" and results[0]["matched_by"] == "reference"
    assert len(results) == 3


def test_highlights_follow_the_terms_the_search_used(client):
    # "ночью" is rewritten to the Code's "в ночное время", so that is what gets marked.
    body = client.post("/api/search", json={"query": "Могут ли заставить работать ночью?", "top_k": 3}).json()
    marked = set()
    for result in body["results"]:
        assert len(result["highlights"]) == len(result["passages"])
        for passage, spans in zip(result["passages"], result["highlights"], strict=True):
            marked.update(passage[start:end].lower() for start, end in spans)
    assert "ночное" in marked
    article = client.get("/api/articles/96", params={"q": "работа ночью"}).json()
    assert any(article["highlights"]) and len(article["highlights"]) == len(article["paragraphs"])
    assert not any(client.get("/api/articles/96").json()["highlights"])


def test_search_validates_input(client):
    assert client.post("/api/search", json={"query": "x"}).status_code == 422
    assert client.post("/api/search", json={"query": "отпуск", "top_k": 50}).status_code == 422


def test_article_endpoint(client):
    body = client.get("/api/articles/22.1").json()
    assert body["number"] == "22.1" and body["paragraphs"]
    assert client.get("/api/articles/9999").status_code == 404


def test_ask_without_key_shows_found_articles(client):
    body = client.post("/api/ask", json={"question": "Сколько дней длится ежегодный отпуск?"}).json()
    assert body["mode"] == "search" and body["answer"] is None
    assert body["articles"]


def test_ask_with_key_uses_agent(client, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(api, "get_agent", lambda: FakeAgent())
    body = client.post("/api/ask", json={"question": "За сколько предупреждать?"}).json()
    assert body["mode"] == "claude"
    assert body["citations"][0]["status"] == "verified"


def test_ask_falls_back_to_search_when_api_fails(client, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    error = anthropic.APIConnectionError(
        request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    )
    monkeypatch.setattr(api, "get_agent", lambda: FakeAgent(error))
    body = client.post("/api/ask", json={"question": "За сколько предупреждать?"}).json()
    assert body["mode"] == "search" and body["articles"]
    assert "APIConnectionError" in body["note"]


def test_ask_with_local_model_uses_agent(client, monkeypatch):
    monkeypatch.setenv("TK_RAG_LLM", "openai")
    monkeypatch.setattr(api, "get_agent", lambda: FakeAgent())
    assert client.get("/api/health").json()["mode"] == "local"
    body = client.post("/api/ask", json={"question": "За сколько предупреждать?"}).json()
    assert body["mode"] == "local"
    assert body["citations"][0]["status"] == "verified"


def test_ask_falls_back_to_search_when_local_server_is_down(client, monkeypatch):
    monkeypatch.setenv("TK_RAG_LLM", "openai")
    monkeypatch.setattr(api, "get_agent", lambda: FakeAgent(LLMError("URLError: connection refused")))
    body = client.post("/api/ask", json={"question": "За сколько предупреждать?"}).json()
    assert body["mode"] == "search" and body["articles"]
    assert "LLMError" in body["note"]


def test_ask_is_rate_limited_per_client(client, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(api, "get_agent", lambda: FakeAgent())
    monkeypatch.setattr(api, "ask_limiter", api._RateLimiter(1))
    headers = {"x-forwarded-for": "203.0.113.7"}
    assert client.post("/api/ask", json={"question": "Вопрос один"}, headers=headers).status_code == 200
    assert client.post("/api/ask", json={"question": "Вопрос два"}, headers=headers).status_code == 429
    other = {"x-forwarded-for": "198.51.100.1"}
    assert client.post("/api/ask", json={"question": "Вопрос три"}, headers=other).status_code == 200


def test_calculator_endpoints(client):
    delay = {"amount": 50000, "key_rate_percent": 21, "due_date": "2026-03-10", "paid_date": "2026-03-25"}
    assert client.post("/api/calc/salary-delay", json=delay).json()["result"] == 1050.0
    vacation = {"earnings_12m": 600000, "vacation_days": 28, "full_months": 12, "partial_months": []}
    assert client.post("/api/calc/vacation-pay", json=vacation).json()["result"] == 47781.57
    overtime = {"hourly_rate": 500, "overtime_hours_by_day": [3, 1]}
    assert client.post("/api/calc/overtime", json=overtime).json()["result"] == 3250.0
    bad = {**delay, "paid_date": "2026-03-01"}
    assert client.post("/api/calc/salary-delay", json=bad).status_code == 422


def test_index_page(client):
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
