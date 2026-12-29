"""
Retrieval metrics (pure functions, no LLM or vector DB required).

Relevance is judged at the document level: a retrieved chunk is relevant if its
source filename is in the set of expected sources for the question.
"""
import math
from typing import Dict, List, Sequence


def _relevance(retrieved: Sequence[str], expected: Sequence[str], k: int) -> List[int]:
    """Binary relevance of the top-k retrieved sources"""
    expected_set = set(expected)
    return [1 if source in expected_set else 0 for source in retrieved[:k]]


def hit_at_k(retrieved: Sequence[str], expected: Sequence[str], k: int) -> float:
    """1.0 if any expected source appears in the top-k, else 0.0"""
    return 1.0 if any(_relevance(retrieved, expected, k)) else 0.0


def recall_at_k(retrieved: Sequence[str], expected: Sequence[str], k: int) -> float:
    """Fraction of expected sources found in the top-k"""
    if not expected:
        return 0.0
    expected_set = set(expected)
    found = expected_set.intersection(retrieved[:k])
    return len(found) / len(expected_set)


def reciprocal_rank(retrieved: Sequence[str], expected: Sequence[str]) -> float:
    """1 / rank of the first relevant result (0.0 if none)"""
    expected_set = set(expected)
    for rank, source in enumerate(retrieved, start=1):
        if source in expected_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], expected: Sequence[str], k: int) -> float:
    """
    Binary-relevance nDCG@k. The ideal ranking places one relevant chunk per
    expected source first, so duplicates of the same source are not over-rewarded.
    """
    expected_set = set(expected)
    seen = set()
    rel = []
    for source in retrieved[:k]:
        is_new_hit = source in expected_set and source not in seen
        rel.append(1 if is_new_hit else 0)
        seen.add(source)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    ideal_hits = min(len(set(expected)), k)
    idcg = sum(1 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def retrieval_metrics(retrieved: Sequence[str], expected: Sequence[str], k: int) -> Dict[str, float]:
    """All retrieval metrics for a single question"""
    return {
        "hit": hit_at_k(retrieved, expected, k),
        "recall": recall_at_k(retrieved, expected, k),
        "mrr": reciprocal_rank(retrieved[:k], expected),
        "ndcg": ndcg_at_k(retrieved, expected, k),
    }


def mean(values: Sequence[float]) -> float:
    """Mean of values (0.0 for an empty sequence)"""
    return sum(values) / len(values) if values else 0.0
