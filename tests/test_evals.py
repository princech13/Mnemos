"""
Unit tests for the evaluation harness (no Milvus or Ollama required).
"""
import math
from pathlib import Path

import pytest

from evals.judge import parse_judge_output
from evals.metrics import hit_at_k, ndcg_at_k, recall_at_k, reciprocal_rank
from evals.run_eval import check_gates, evaluate_generation, evaluate_retrieval, load_dataset


def test_hit_at_k_respects_cutoff():
    retrieved = ["a.md", "b.md", "c.md"]
    assert hit_at_k(retrieved, ["c.md"], 3) == 1.0
    assert hit_at_k(retrieved, ["c.md"], 2) == 0.0


def test_recall_at_k_counts_unique_expected_sources():
    assert recall_at_k(["a.md", "a.md", "b.md"], ["a.md", "b.md", "c.md"], 3) == pytest.approx(2 / 3)
    assert recall_at_k(["a.md"], [], 3) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "y", "a"], ["a"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x"], ["a"]) == 0.0


def test_ndcg_perfect_and_degraded():
    assert ndcg_at_k(["a", "x"], ["a"], 2) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a"], ["a"], 2) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k(["x", "y"], ["a"], 2) == 0.0
    # Duplicate chunks of one source are not rewarded twice
    assert ndcg_at_k(["a", "a", "a"], ["a"], 3) == pytest.approx(1.0)


def test_parse_judge_output():
    assert parse_judge_output('Sure: {"faithfulness": 5, "correctness": 4, "reasoning": "ok"}') == {
        "faithfulness": 5, "correctness": 4, "reasoning": "ok"
    }
    assert parse_judge_output("no json here") is None
    assert parse_judge_output('{"faithfulness": 9, "correctness": 4}') is None
    assert parse_judge_output('{"faithfulness": 5}') is None


CASES = [
    {"id": "q1", "question": "one", "reference": "r", "expected_sources": ["a.md"], "answerable": True},
    {"id": "q2", "question": "two", "reference": "r", "expected_sources": ["b.md"], "answerable": True},
    {"id": "u1", "question": "none", "reference": "", "expected_sources": [], "answerable": False},
]


def fake_retrieve(question):
    return {
        "one": [{"source": "/x/a.md", "score": 0.8}],
        "two": [{"source": "/x/c.md", "score": 0.6}, {"source": "/x/b.md", "score": 0.5}],
        "none": [{"source": "/x/a.md", "score": 0.35}],
    }[question]


def test_evaluate_retrieval_aggregates():
    summary = evaluate_retrieval(CASES, fake_retrieve, k=3)["summary"]
    assert summary["num_answerable"] == 2
    assert summary["hit_rate@3"] == 1.0
    assert summary["mrr@3"] == pytest.approx((1.0 + 0.5) / 2)
    assert summary["false_retrieval_rate"] == 1.0


def test_check_gates():
    summary = {"hit_rate@3": 0.8, "mrr@3": 0.6}
    assert check_gates(summary, 3, 0.7, 0.5) == []
    assert len(check_gates(summary, 3, 0.9, 0.7)) == 2


def test_evaluate_generation_scores_abstention_separately():
    rows = evaluate_retrieval(CASES, fake_retrieve, k=3)["rows"]

    class StubJudge:
        def score(self, question, reference, context, answer):
            if question == "two":
                return None
            return {"faithfulness": 5, "correctness": 4 if question == "one" else 2, "reasoning": ""}

    answers = {"one": "Yes [1].", "two": "Maybe [5].", "none": "I don't know based on the provided documents."}
    summary = evaluate_generation(CASES, rows, lambda q: (answers[q], "ctx", 2), StubJudge())
    assert summary["num_judge_failures"] == 1
    assert summary["correctness_answerable"] == 4
    assert summary["correct_abstention"] == 2
    # q1 cites a valid chunk; q2 was not judged so it is excluded
    assert summary["citation_ok_answerable"] == 1.0
    assert summary["citation_ok_unanswerable"] == 1.0


def test_citation_ok_flags_invalid_and_missing_citations():
    cases = [
        {"id": "a", "question": "a", "reference": "r", "expected_sources": ["a.md"], "answerable": True},
        {"id": "b", "question": "b", "reference": "r", "expected_sources": ["a.md"], "answerable": True},
        {"id": "u", "question": "u", "reference": "", "expected_sources": [], "answerable": False},
    ]
    rows = [{"answerable": c["answerable"]} for c in cases]

    class AlwaysJudge:
        def score(self, *args):
            return {"faithfulness": 5, "correctness": 5, "reasoning": ""}

    answers = {"a": "Uses a missing chunk [9].", "b": "No citation at all.", "u": "Made up [1]."}
    summary = evaluate_generation(cases, rows, lambda q: (answers[q], "ctx", 3), AlwaysJudge())
    assert summary["citation_ok_answerable"] == 0.0
    assert summary["citation_ok_unanswerable"] == 0.0
    assert summary["invalid_citation_rate"] == pytest.approx(1 / 3)
    assert rows[0]["removed_citations"] == [9]
    assert "[9]" not in rows[0]["answer"] and "[9]" in rows[0]["raw_answer"]


def test_partially_invalid_citations_are_repaired_and_count_as_ok():
    cases = [{"id": "a", "question": "a", "reference": "r", "expected_sources": ["a.md"], "answerable": True}]
    rows = [{"answerable": True}]

    class AlwaysJudge:
        def score(self, *args):
            return {"faithfulness": 5, "correctness": 5, "reasoning": ""}

    summary = evaluate_generation(cases, rows, lambda q: ("Yes [1, 9].", "ctx", 2), AlwaysJudge())
    assert rows[0]["answer"] == "Yes [1]."
    assert summary["citation_ok_answerable"] == 1.0
    assert summary["invalid_citation_rate"] == 1.0


def test_dataset_is_consistent_with_corpus():
    evals_dir = Path(__file__).resolve().parent.parent / "evals"
    cases = load_dataset(evals_dir / "dataset.jsonl")
    corpus_files = {p.name for p in (evals_dir / "corpus").iterdir()}
    assert len(cases) >= 50
    assert sum(not c["answerable"] for c in cases) >= 10
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        assert set(case["expected_sources"]) <= corpus_files
        assert case["answerable"] == bool(case["expected_sources"])
