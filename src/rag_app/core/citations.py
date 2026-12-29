"""
Citation helpers: build chunk-level citations and parse [n] markers from answers
"""
import os
import re
from typing import Dict, List, Optional

# Matches [1], [2] and also [1, 2] style markers
_CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

SNIPPET_LENGTH = 300


def extract_citation_ids(answer: str) -> List[int]:
    """Return the sorted unique citation numbers referenced in an answer"""
    ids = set()
    for group in _CITATION_PATTERN.findall(answer):
        ids.update(int(part) for part in group.split(","))
    return sorted(ids)


def invalid_citation_ids(answer: str, num_chunks: int) -> List[int]:
    """Citation numbers in the answer that do not match a retrieved chunk"""
    return [i for i in extract_citation_ids(answer) if i < 1 or i > num_chunks]


def build_citations(results: List[Dict], answer: Optional[str] = None) -> List[Dict]:
    """
    Build chunk-level citations for retrieved results.

    Args:
        results: Retrieved chunks (numbered 1..n in the order given, matching
            the [n] labels shown to the model)
        answer: Generated answer, used to flag which chunks were actually cited

    Returns:
        List of dicts: id, source (filename), chunk_index, score, text snippet, cited
    """
    cited = set(extract_citation_ids(answer)) if answer else set()
    citations = []
    for i, r in enumerate(results, start=1):
        citation = {
            "id": i,
            "source": os.path.basename(r["source"]),
            "chunk_index": r["chunk_index"],
            "score": round(r["score"], 4),
            "text": r["text"][:SNIPPET_LENGTH],
            "cited": i in cited,
        }
        if "rerank_score" in r:
            citation["rerank_score"] = round(r["rerank_score"], 4)
        citations.append(citation)
    return citations
