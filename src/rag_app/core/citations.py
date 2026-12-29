"""
Citation helpers: build chunk-level citations and parse [n] markers from answers
"""
import os
import re
from typing import Dict, List, Optional, Tuple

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


def strip_invalid_citations(answer: str, num_chunks: int) -> Tuple[str, List[int]]:
    """
    Remove citation markers that do not match a retrieved chunk.

    Valid numbers inside a group are kept ("[1, 4]" with 2 chunks becomes "[1]");
    a group with no valid numbers is removed and the surrounding spacing tidied.

    Special case: when exactly one chunk was shown, any citation can only refer to
    it, so invalid markers are re-pointed to [1] instead of being removed.

    Args:
        answer: Generated answer
        num_chunks: Number of chunks shown to the model (valid ids are 1..num_chunks)

    Returns:
        (cleaned answer, sorted list of removed ids)
    """
    removed = invalid_citation_ids(answer, num_chunks)
    if not removed:
        return answer, []

    def replace(match: re.Match) -> str:
        ids = [int(part) for part in match.group(1).split(",")]
        valid = [i for i in ids if 1 <= i <= num_chunks]
        if not valid and num_chunks == 1:
            return "[1]"
        return f"[{', '.join(str(i) for i in valid)}]" if valid else ""

    cleaned = _CITATION_PATTERN.sub(replace, answer)
    if num_chunks == 1:
        cleaned = re.sub(r"(\[1\])(?:\s*\[1\])+", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    return cleaned.strip(), removed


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
