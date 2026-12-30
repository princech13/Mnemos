"""
Cost report from the request trace log.

Local Ollama models are free to call, so the prices come from config.toml [cost] (or the
command line) and answer "what would this traffic cost on a hosted model?".

Usage: python -m src.rag_app.scripts.cost_report [--traces logs/traces.jsonl]
                                                 [--input-price 0.2] [--output-price 0.2]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

from .. import config


def load_traces(path: str) -> List[Dict]:
    """Read a JSONL trace log; skips blank and malformed lines"""
    traces = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                traces.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return traces


def _percentile(sorted_values: List[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, round(q * (len(sorted_values) - 1)))
    return sorted_values[index]


def summarize(traces: Iterable[Dict], input_per_million: float, output_per_million: float) -> Dict:
    """Aggregate tokens, estimated cost and cache savings over query traces"""
    traces = [t for t in traces if t.get("endpoint", "query").startswith("query")]
    outcomes = Counter(t.get("outcome", "answered") for t in traces)
    prompt = sum(t.get("prompt_tokens", 0) for t in traces)
    completion = sum(t.get("completion_tokens", 0) for t in traces)
    cost = (prompt * input_per_million + completion * output_per_million) / 1_000_000

    tokens_saved = sum(t.get("tokens_saved", 0) for t in traces if t.get("cache") == "hit")
    if prompt + completion:
        blended_per_token = cost / (prompt + completion)
    else:
        blended_per_token = (input_per_million + output_per_million) / 2 / 1_000_000
    cost_avoided = tokens_saved * blended_per_token

    answered = outcomes.get("answered", 0)
    latencies = sorted(t["total_ms"] for t in traces if "total_ms" in t)
    return {
        "requests": len(traces),
        "outcomes": dict(outcomes),
        "llm_requests": sum(1 for t in traces if t.get("prompt_tokens", 0) + t.get("completion_tokens", 0) > 0),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cost_usd": cost,
        "cost_per_request_usd": cost / len(traces) if traces else 0.0,
        "cost_per_answered_usd": cost / answered if answered else 0.0,
        "cache_hits": sum(1 for t in traces if t.get("cache") == "hit"),
        "tokens_saved": tokens_saved,
        "cost_avoided_usd": cost_avoided,
        "fallback_requests": sum(1 for t in traces if t.get("fallback")),
        "p50_ms": _percentile(latencies, 0.50),
        "p95_ms": _percentile(latencies, 0.95),
        "input_per_million": input_per_million,
        "output_per_million": output_per_million,
    }


def format_report(s: Dict) -> str:
    """Markdown report"""
    outcomes = ", ".join(f"{k} {v}" for k, v in sorted(s["outcomes"].items())) or "none"
    return "\n".join([
        "# Cost report",
        "",
        f"Prices (placeholders, USD per 1M tokens): input {s['input_per_million']}, output {s['output_per_million']}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Requests | {s['requests']} ({outcomes}) |",
        f"| Requests that called the LLM | {s['llm_requests']} |",
        f"| Prompt / completion tokens | {s['prompt_tokens']} / {s['completion_tokens']} |",
        f"| Estimated cost | ${s['cost_usd']:.4f} |",
        f"| Cost per request | ${s['cost_per_request_usd']:.6f} |",
        f"| Cost per answered request | ${s['cost_per_answered_usd']:.6f} |",
        f"| Cache hits | {s['cache_hits']} |",
        f"| Tokens saved by cache | {s['tokens_saved']} |",
        f"| Estimated cost avoided by cache | ${s['cost_avoided_usd']:.4f} |",
        f"| Requests served by a fallback model | {s['fallback_requests']} |",
        f"| Latency p50 / p95 | {s['p50_ms']:.0f} ms / {s['p95_ms']:.0f} ms |",
        "",
        "Token counts are the ones Ollama reported. Cost avoided prices the saved tokens at the blended rate of the tokens actually spent.",
    ])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Estimate query cost from the trace log")
    parser.add_argument("--traces", default=config.OBSERVABILITY_TRACE_FILE or "logs/traces.jsonl")
    parser.add_argument("--input-price", type=float, default=config.COST_INPUT_PER_MILLION,
                        help="USD per 1M prompt tokens")
    parser.add_argument("--output-price", type=float, default=config.COST_OUTPUT_PER_MILLION,
                        help="USD per 1M completion tokens")
    args = parser.parse_args(argv)

    if not Path(args.traces).exists():
        print(f"No trace file at {args.traces}. Send some queries first.", file=sys.stderr)
        return 1
    print(format_report(summarize(load_traces(args.traces), args.input_price, args.output_price)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
