import json

from src.rag_app.scripts import cost_report


def trace(**kw):
    base = {"endpoint": "query", "outcome": "answered", "total_ms": 100.0,
            "prompt_tokens": 0, "completion_tokens": 0}
    base.update(kw)
    return base


def test_cost_from_tokens():
    s = cost_report.summarize(
        [trace(prompt_tokens=1_000_000, completion_tokens=500_000)], input_per_million=1.0, output_per_million=2.0)
    assert s["cost_usd"] == 2.0
    assert s["cost_per_answered_usd"] == 2.0


def test_cache_hit_saves_tokens_at_blended_rate():
    traces = [
        trace(prompt_tokens=750, completion_tokens=250),  # blended: (750*1 + 250*3)/1000 per 1M = 1.5/M
        trace(cache="hit", tokens_saved=1000),
    ]
    s = cost_report.summarize(traces, input_per_million=1.0, output_per_million=3.0)
    assert s["cache_hits"] == 1 and s["tokens_saved"] == 1000
    assert abs(s["cost_avoided_usd"] - 1000 * 1.5 / 1_000_000) < 1e-12


def test_blocked_and_no_context_requests_count_but_cost_nothing():
    traces = [trace(outcome="blocked"), trace(outcome="no_context"), trace(prompt_tokens=100, completion_tokens=100)]
    s = cost_report.summarize(traces, 1.0, 1.0)
    assert s["requests"] == 3 and s["llm_requests"] == 1
    assert s["outcomes"] == {"blocked": 1, "no_context": 1, "answered": 1}
    assert s["cost_per_request_usd"] == s["cost_usd"] / 3


def test_non_query_endpoints_ignored_and_empty_input_safe():
    assert cost_report.summarize([trace(endpoint="ingest", prompt_tokens=5)], 1, 1)["requests"] == 0
    s = cost_report.summarize([], 1, 1)
    assert s["cost_per_request_usd"] == 0.0 and s["p95_ms"] == 0.0


def test_fallback_counted_and_latency_percentiles():
    traces = [trace(total_ms=float(ms), fallback=(ms == 1000)) for ms in (100, 200, 300, 1000)]
    s = cost_report.summarize(traces, 0, 0)
    assert s["fallback_requests"] == 1
    assert s["p95_ms"] == 1000.0


def test_cli_reports_and_handles_missing_file(tmp_path, capsys):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(trace(prompt_tokens=10, completion_tokens=5)) + "\nnot json\n\n")
    assert cost_report.main(["--traces", str(path), "--input-price", "1", "--output-price", "1"]) == 0
    assert "Cost report" in capsys.readouterr().out
    assert cost_report.main(["--traces", str(tmp_path / "missing.jsonl")]) == 1
