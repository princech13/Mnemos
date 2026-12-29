"""
Unit tests for citation helpers
"""
from src.rag_app.core.citations import build_citations, extract_citation_ids, invalid_citation_ids

RESULTS = [
    {"text": "A" * 500, "source": "/data/a.md", "chunk_index": 0, "score": 0.81234},
    {"text": "second", "source": "/data/b.md", "chunk_index": 3, "score": 0.5},
]


def test_extract_citation_ids_handles_adjacent_and_grouped_markers():
    assert extract_citation_ids("Yes [1][3]. Also [2, 3] and [1].") == [1, 2, 3]
    assert extract_citation_ids("No citations, just an array a[0x] or [abc].") == []


def test_invalid_citation_ids():
    assert invalid_citation_ids("See [1] and [4] and [0].", num_chunks=2) == [0, 4]


def test_build_citations_marks_cited_chunks_and_truncates_text():
    citations = build_citations(RESULTS, "Supported by [2].")
    assert [c["id"] for c in citations] == [1, 2]
    assert [c["cited"] for c in citations] == [False, True]
    assert citations[0]["source"] == "a.md"
    assert citations[1]["chunk_index"] == 3
    assert len(citations[0]["text"]) == 300
    assert citations[0]["score"] == 0.8123


def test_build_citations_without_answer_marks_nothing_cited():
    assert not any(c["cited"] for c in build_citations(RESULTS))
