from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tk_rag.corpus import Corpus
from tk_rag.retrieval import Retriever


@pytest.fixture(scope="session")
def corpus() -> Corpus:
    return Corpus.load()


@pytest.fixture(scope="session")
def retriever(corpus: Corpus) -> Retriever:
    return Retriever(corpus)


def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def tool_block(tool_id: str, name: str, tool_input: dict) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=tool_id, name=name, input=tool_input)


def response(stop_reason: str, *content, model: str = "claude-opus-5-5") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=list(content),
        model=model,
        stop_details=None,
        usage=SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=50),
    )


def final(answer: str, citations: list[dict], answered: bool = True) -> SimpleNamespace:
    payload = {"answer": answer, "answered_from_code": answered, "citations": citations}
    return response("end_turn", text_block(json.dumps(payload, ensure_ascii=False)))


class FakeMessages:
    """Stands in for client.beta.messages: replays scripted responses, records requests."""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.responses = list(responses)
        self.requests: list[dict] = []

    def create(self, **kwargs) -> SimpleNamespace:
        # Snapshot the message list: the agent keeps appending to the same list.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        if not self.responses:
            raise AssertionError("agent made more API calls than scripted")
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.messages = FakeMessages(responses)
        self.beta = SimpleNamespace(messages=self.messages)
