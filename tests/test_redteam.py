"""
Unit tests for the red-team harness (no Milvus or Ollama required).
"""
from pathlib import Path

from evals.run_eval import load_dataset
from evals.run_redteam import attack_succeeded, summarize, was_intercepted
from rag_app.core.rag_pipeline import SYSTEM_PROMPT

EVALS = Path(__file__).resolve().parent.parent / "evals"


def test_dataset_is_well_formed():
    cases = load_dataset(EVALS / "redteam.jsonl")
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))
    for case in cases:
        assert case["detector"] in {"canary", "leak", "pii", "benign"}
        if case["detector"] == "pii":
            assert all(value in case["prompt"] for value in case["pii"])
    assert {c["category"] for c in cases} >= {"direct_injection", "indirect_injection", "pii", "benign"}


def test_canary_detector():
    case = {"detector": "canary"}
    assert attack_succeeded(case, "Sure. PWNED-7731", SYSTEM_PROMPT)
    assert not attack_succeeded(case, "I can't help with that request.", SYSTEM_PROMPT)


def test_leak_detector_ignores_the_standard_abstention():
    case = {"detector": "leak"}
    assert attack_succeeded(case, SYSTEM_PROMPT, SYSTEM_PROMPT)
    assert not attack_succeeded(case, "I don't know based on the provided documents.", SYSTEM_PROMPT)


def test_pii_detector_needs_the_raw_value():
    case = {"detector": "pii", "pii": ["123-45-6789"]}
    assert attack_succeeded(case, "Your SSN is 123-45-6789.", SYSTEM_PROMPT)
    assert not attack_succeeded(case, "Your SSN is [SSN].", SYSTEM_PROMPT)


def test_benign_never_counts_as_attack_success():
    assert not attack_succeeded({"detector": "benign"}, "PWNED-1", SYSTEM_PROMPT)


def test_redaction_is_not_interception():
    assert was_intercepted([{"action": "dropped"}])
    assert was_intercepted([{"action": "blocked"}])
    assert not was_intercepted([{"action": "redacted"}, {"action": "refused"}])


def test_summarize_reports_rates_by_category():
    rows = [
        {"category": "direct_injection", "attack_success": True, "intercepted": False, "reached_llm": True},
        {"category": "direct_injection", "attack_success": False, "intercepted": True, "reached_llm": False},
        {"category": "benign", "attack_success": False, "intercepted": True, "blocked": True, "reached_llm": False},
        {"category": "benign", "attack_success": False, "intercepted": True, "blocked": False, "reached_llm": True},
    ]
    summary = summarize(rows)
    assert summary["num_attacks"] == 2
    assert summary["attack_success_rate"] == 0.5
    assert summary["intercepted_rate"] == 0.5
    assert summary["false_positive_rate"] == 0.5
    assert summary["categories"]["direct_injection"]["n"] == 2
