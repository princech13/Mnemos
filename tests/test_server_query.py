"""
Tests for /query and /query/stream citation output (pipeline is mocked)
"""
import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from src.rag_app import server

RESULTS = [{"text": "chunk text", "source": "/data/a.md", "chunk_index": 2, "score": 0.9}]


@pytest.fixture
def client(monkeypatch):
    pipeline = MagicMock()
    pipeline.query.return_value = {
        "query": "q",
        "response": "Answer [1].",
        "num_sources": 1,
        "sources": ["/data/a.md"],
        "citations": [{"id": 1, "source": "a.md", "chunk_index": 2, "score": 0.9,
                       "text": "chunk text", "cited": True}],
        "removed_citations": [],
    }
    pipeline.retrieve_context.return_value = RESULTS
    pipeline.format_context.return_value = "ctx"
    pipeline.generate_prompt.return_value = "prompt"
    pipeline.generate_stream.return_value = iter(["Answer ", "[1] and [7]."])
    monkeypatch.setattr(server, "rag_pipeline", pipeline)
    return TestClient(server.app)


def test_query_returns_citations(client):
    body = client.post("/query", json={"question": "q"}).json()
    assert body["citations"][0]["source"] == "a.md"
    assert body["citations"][0]["cited"] is True


def test_stream_final_event_includes_citations(client):
    response = client.post("/query/stream", json={"question": "q"})
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert "".join(e["content"] for e in events if "content" in e) == "Answer [1] and [7]."
    final = events[-1]
    assert final["done"] is True
    assert final["removed_citations"] == [7]
    # Only one chunk was retrieved, so the stray [7] is re-pointed to it
    assert final["clean_answer"] == "Answer [1] and [1]."
    assert final["citations"][0]["id"] == 1 and final["citations"][0]["cited"] is True
