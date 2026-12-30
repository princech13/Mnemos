"""
Tests for the semantic cache, fallback, token budgets and their pipeline wiring
(no Milvus or Ollama required)
"""
import json
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.rag_app import config, server
from src.rag_app.core import gateway as gw
from src.rag_app.core import observability
from src.rag_app.core.gateway import LLMGateway, SemanticCache, TokenBudget
from src.rag_app.core.rag_pipeline import SYSTEM_PROMPT, RAGPipeline

FP = frozenset({"a"})


def vec(*values):
    return np.array(values, dtype=float)


def sample(name, **labels):
    return observability.REGISTRY.get_sample_value(name, labels) or 0.0


# ---------------------------------------------------------------------------
# SemanticCache
# ---------------------------------------------------------------------------
def test_cache_hits_on_similar_embedding_and_same_context():
    cache = SemanticCache(threshold=0.95)
    cache.put(vec(1, 0), FP, "answer", tokens=100)
    hit = cache.get(vec(0.99, 0.05), FP)
    assert hit["response"] == "answer" and hit["tokens"] == 100


def test_cache_misses_below_threshold():
    cache = SemanticCache(threshold=0.95)
    cache.put(vec(1, 0), FP, "answer", 1)
    assert cache.get(vec(0.8, 0.6), FP) is None


def test_cache_never_serves_an_answer_for_different_context():
    cache = SemanticCache()
    cache.put(vec(1, 0), FP, "answer", 1)
    assert cache.get(vec(1, 0), frozenset({"b"})) is None


def test_cache_entries_expire():
    cache = SemanticCache(ttl_seconds=0)
    cache.put(vec(1, 0), FP, "answer", 1)
    assert cache.get(vec(1, 0), FP) is None
    assert len(cache) == 0


def test_cache_evicts_least_recently_used():
    cache = SemanticCache(max_entries=2)
    cache.put(vec(1, 0, 0), FP, "first", 1)
    cache.put(vec(0, 1, 0), FP, "second", 1)
    cache.get(vec(1, 0, 0), FP)  # touch "first"
    cache.put(vec(0, 0, 1), FP, "third", 1)
    assert cache.get(vec(0, 1, 0), FP) is None
    assert cache.get(vec(1, 0, 0), FP)["response"] == "first"


def test_cache_ignores_zero_embeddings():
    cache = SemanticCache()
    cache.put(vec(0, 0), FP, "answer", 1)
    assert len(cache) == 0
    assert cache.get(vec(0, 0), FP) is None


# ---------------------------------------------------------------------------
# TokenBudget
# ---------------------------------------------------------------------------
def test_budget_is_exhausted_at_the_limit_and_zero_means_unlimited():
    budget = TokenBudget(100)
    budget.add(99)
    assert not budget.exhausted()
    budget.add(1)
    assert budget.exhausted()
    unlimited = TokenBudget(0)
    unlimited.add(10**9)
    assert not unlimited.exhausted()


def test_budget_resets_on_a_new_day(monkeypatch):
    budget = TokenBudget(100)
    budget.add(100)
    monkeypatch.setattr(TokenBudget, "_today", staticmethod(lambda: "2999-01-01"))
    assert budget.used == 0 and not budget.exhausted()


# ---------------------------------------------------------------------------
# LLMGateway
# ---------------------------------------------------------------------------
def reply(text="ok", prompt=10, completion=5):
    return {"message": {"content": text}, "prompt_eval_count": prompt, "eval_count": completion}


def make_gateway(client, fallbacks=("backup",)):
    return LLMGateway(client, "primary", list(fallbacks), TokenBudget(0))


def test_primary_model_is_used_when_healthy():
    client = MagicMock()
    client.chat.return_value = reply("hi")
    gateway, trace = make_gateway(client), observability.Trace()
    assert gateway.chat([], {}, trace) == "hi"
    assert client.chat.call_count == 1 and client.chat.call_args.kwargs["model"] == "primary"
    assert trace.attrs == {"model": "primary", "fallback": False}


def test_falls_back_when_the_primary_fails():
    client = MagicMock()
    client.chat.side_effect = [RuntimeError("model not found"), reply("from backup", 7, 3)]
    gateway, trace = make_gateway(client), observability.Trace()
    errors_before = sample("rag_llm_errors_total", model="primary")
    fallbacks_before = sample("rag_llm_fallbacks_total", from_model="primary", to_model="backup")

    assert gateway.chat([], {}, trace) == "from backup"

    assert [c.kwargs["model"] for c in client.chat.call_args_list] == ["primary", "backup"]
    assert trace.attrs == {"model": "backup", "fallback": True}
    assert (trace.prompt_tokens, trace.completion_tokens) == (7, 3)
    assert gateway.budget.used == 10
    assert sample("rag_llm_errors_total", model="primary") == errors_before + 1
    assert sample("rag_llm_fallbacks_total", from_model="primary", to_model="backup") == fallbacks_before + 1


def test_raises_the_last_error_when_every_model_fails():
    client = MagicMock()
    client.chat.side_effect = [RuntimeError("first"), RuntimeError("second")]
    with pytest.raises(RuntimeError, match="second"):
        make_gateway(client).chat([], {}, observability.Trace())


def test_stream_falls_back_before_the_first_fragment():
    client = MagicMock()
    client.chat.side_effect = [
        RuntimeError("connection refused"),
        iter([{"message": {"content": "a"}}, {"message": {"content": "b"}, "prompt_eval_count": 4, "eval_count": 2}]),
    ]
    trace = observability.Trace()
    assert list(make_gateway(client).chat_stream([], {}, trace)) == ["a", "b"]
    assert trace.attrs["fallback"] is True and trace.prompt_tokens == 4


def test_stream_does_not_switch_models_after_output_started():
    def broken_stream():
        yield {"message": {"content": "partial"}}
        raise RuntimeError("connection lost")

    client = MagicMock()
    client.chat.return_value = broken_stream()
    stream = make_gateway(client).chat_stream([], {}, observability.Trace())
    assert next(stream) == "partial"
    with pytest.raises(RuntimeError, match="connection lost"):
        next(stream)
    assert client.chat.call_count == 1


def test_fallback_list_ignores_the_primary_model():
    assert LLMGateway(MagicMock(), "primary", ["primary", "backup"]).models == ["primary", "backup"]


# ---------------------------------------------------------------------------
# Pipeline wiring
# ---------------------------------------------------------------------------
@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.setattr(config, "RERANK_ENABLED", False)
    embedding_manager = MagicMock()
    embedding_manager.generate_embedding.return_value = vec(1, 0, 0, 0)
    milvus_manager = MagicMock()
    milvus_manager.search.return_value = [
        {"text": "chunk one", "source": "a.md", "chunk_index": 0, "score": 0.8},
        {"text": "chunk two", "source": "b.md", "chunk_index": 0, "score": 0.7},
    ]
    rag = RAGPipeline(embedding_manager, milvus_manager)
    rag.client = MagicMock()
    rag.client.chat.return_value = reply("Answer [1].", 100, 20)
    return rag


@pytest.fixture
def cached(pipeline, monkeypatch):
    pipeline.cache = SemanticCache(threshold=0.95)
    return pipeline


def test_second_identical_question_is_served_from_the_cache(cached):
    first = cached.query("What is chunk overlap?")
    hits_before = sample("rag_cache_requests_total", result="hit")
    saved_before = sample("rag_cache_tokens_saved_total")

    second = cached.query("What is chunk overlap?")

    assert cached.client.chat.call_count == 1
    assert second["response"] == first["response"] == "Answer [1]."
    assert second["citations"][0]["source"] == "a.md"  # citations are rebuilt from fresh retrieval
    assert sample("rag_cache_requests_total", result="hit") == hits_before + 1
    assert sample("rag_cache_tokens_saved_total") == saved_before + 120


def test_changed_context_is_a_cache_miss(cached):
    cached.query("What is chunk overlap?")
    cached.milvus_manager.search.return_value = [
        {"text": "different chunk", "source": "c.md", "chunk_index": 0, "score": 0.8}]
    cached.query("What is chunk overlap?")
    assert cached.client.chat.call_count == 2


def test_fallback_answers_are_not_cached(cached):
    cached.gateway.fallback_models = ["backup"]
    cached.client.chat.side_effect = [RuntimeError("down"), reply("backup answer [1]."), reply("primary [1].")]
    assert cached.query("q one")["response"] == "backup answer [1]."
    assert len(cached.cache) == 0
    assert cached.query("q one")["response"] == "primary [1]."


def test_blocked_leaky_answers_are_not_cached(cached):
    cached.client.chat.return_value = reply(SYSTEM_PROMPT)
    assert cached.query("What is chunk overlap?")["response"] == "I can't help with that request."
    assert len(cached.cache) == 0


def test_exhausted_budget_refuses_new_generations(pipeline, monkeypatch):
    pipeline.budget.daily_limit = 50
    pipeline.budget.add(50)
    result = pipeline.query("What is chunk overlap?")
    assert result["response"] == gw.BUDGET_ANSWER
    assert result["guardrail_events"][-1]["reason"] == "daily_token_budget"
    pipeline.client.chat.assert_not_called()


def test_cache_hits_are_still_served_when_the_budget_is_exhausted(cached):
    cached.query("What is chunk overlap?")
    cached.budget.daily_limit = 1
    cached.budget.add(1_000)
    assert cached.query("What is chunk overlap?")["response"] == "Answer [1]."
    assert cached.client.chat.call_count == 1


def test_generation_adds_tokens_to_the_budget(pipeline):
    pipeline.query("What is chunk overlap?")
    assert pipeline.budget.used == 120


def test_context_budget_drops_lowest_ranked_chunks(pipeline, monkeypatch):
    monkeypatch.setattr(config, "GATEWAY_MAX_CONTEXT_TOKENS", 3)  # each chunk is about 2 tokens
    result = pipeline.query("What is chunk overlap?")
    assert result["num_sources"] == 1
    event = [e for e in result["guardrail_events"] if e["reason"] == "context_budget"][0]
    assert event["detail"] == "dropped 1 of 2 chunks"


def test_context_budget_always_keeps_the_top_chunk(pipeline, monkeypatch):
    monkeypatch.setattr(config, "GATEWAY_MAX_CONTEXT_TOKENS", 1)
    assert pipeline.query("What is chunk overlap?")["num_sources"] == 1


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------
def test_query_returns_429_when_the_daily_budget_is_used_up(monkeypatch):
    mock = MagicMock()
    mock.query.return_value = {"response": gw.BUDGET_ANSWER, "guardrail_events": [
        {"stage": "budget", "action": "blocked", "reason": "daily_token_budget", "detail": ""}]}
    monkeypatch.setattr(server, "rag_pipeline", mock)
    response = TestClient(server.app).post("/query", json={"question": "q"})
    assert response.status_code == 429


def test_stream_serves_cached_answers_without_calling_the_llm(monkeypatch):
    mock = MagicMock()
    mock.prepare.return_value = {"prompt": "p", "early_response": None, "cached_response": "cached answer"}
    mock.finalize.return_value = {"sources": [], "citations": [], "removed_citations": [],
                                  "guardrail_events": [], "response": "cached answer"}
    monkeypatch.setattr(server, "rag_pipeline", mock)
    body = TestClient(server.app).post("/query/stream", json={"question": "q"}).text
    events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
    assert events[0] == {"content": "cached answer"}
    mock.generate_stream.assert_not_called()
