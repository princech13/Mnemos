"""
Tests for /query and /query/stream output (pipeline is mocked)
"""
import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from src.rag_app import server

CITATION = {"id": 1, "source": "a.md", "chunk_index": 2, "score": 0.9, "text": "chunk text", "cited": True}


@pytest.fixture
def pipeline(monkeypatch):
    mock = MagicMock()
    mock.query.return_value = {
        "query": "q",
        "response": "Answer [1].",
        "num_sources": 1,
        "sources": ["/data/a.md"],
        "citations": [CITATION],
        "removed_citations": [],
        "guardrail_events": [{"stage": "input", "action": "redacted", "reason": "pii", "detail": "EMAIL"}],
    }
    monkeypatch.setattr(server, "rag_pipeline", mock)
    return mock


@pytest.fixture
def client(pipeline):
    return TestClient(server.app)


def stream_events(client):
    response = client.post("/query/stream", json={"question": "q"})
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_query_returns_citations_and_guardrail_events(client):
    body = client.post("/query", json={"question": "q"}).json()
    assert body["citations"][0]["source"] == "a.md"
    assert body["citations"][0]["cited"] is True
    assert body["guardrail_events"][0]["reason"] == "pii"


def test_stream_final_event_includes_citations_and_checked_answer(client, pipeline):
    pipeline.prepare.return_value = {"prompt": "prompt", "early_response": None}
    pipeline.generate_stream.return_value = iter(["Answer ", "[1] and [7]."])
    pipeline.finalize.return_value = {
        "response": "Answer [1] and [1].", "sources": ["/data/a.md"], "citations": [CITATION],
        "removed_citations": [7], "guardrail_events": [],
    }

    events = stream_events(client)

    assert "".join(e["content"] for e in events if "content" in e) == "Answer [1] and [7]."
    pipeline.finalize.assert_called_once_with(pipeline.prepare.return_value, "Answer [1] and [7].")
    final = events[-1]
    assert final["done"] is True
    assert final["removed_citations"] == [7]
    assert final["clean_answer"] == "Answer [1] and [1]."
    assert final["citations"][0]["id"] == 1


def test_stream_skips_llm_when_guardrails_return_early_response(client, pipeline):
    pipeline.prepare.return_value = {"prompt": "", "early_response": "I can't help with that request."}
    pipeline.finalize.return_value = {
        "response": "I can't help with that request.", "sources": [], "citations": [],
        "removed_citations": [], "guardrail_events": [{"stage": "input", "action": "blocked"}],
    }

    events = stream_events(client)

    pipeline.generate_stream.assert_not_called()
    assert events[0] == {"content": "I can't help with that request."}
    assert events[-1]["guardrail_events"][0]["action"] == "blocked"
