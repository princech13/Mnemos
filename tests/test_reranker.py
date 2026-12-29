"""
Unit tests for Reranker (the cross-encoder model is replaced by a stub)
"""
import numpy as np
import pytest

from src.rag_app.core.reranker import Reranker


class StubCrossEncoder:
    """Returns logits keyed by passage text"""

    def __init__(self, logits):
        self.logits = logits

    def predict(self, pairs, activation_fn=None):
        return np.array([self.logits[text] for _, text in pairs])


def make_reranker(logits):
    reranker = Reranker.__new__(Reranker)
    reranker.model = StubCrossEncoder(logits)
    return reranker


CANDIDATES = [{"text": "a"}, {"text": "b"}, {"text": "c"}]


def test_rerank_sorts_by_relevance_and_adds_normalized_score():
    reranker = make_reranker({"a": -4.0, "b": 3.0, "c": 0.0})
    results = reranker.rerank("q", CANDIDATES, top_k=3)
    assert [r["text"] for r in results] == ["b", "c", "a"]
    assert results[1]["rerank_score"] == pytest.approx(0.5)
    assert all(0 <= r["rerank_score"] <= 1 for r in results)


def test_rerank_trims_to_top_k_and_applies_min_score():
    reranker = make_reranker({"a": -4.0, "b": 3.0, "c": 0.0})
    assert [r["text"] for r in reranker.rerank("q", CANDIDATES, top_k=1)] == ["b"]
    assert [r["text"] for r in reranker.rerank("q", CANDIDATES, top_k=3, min_score=0.4)] == ["b", "c"]


def test_rerank_empty_input():
    assert make_reranker({}).rerank("q", [], top_k=3) == []
