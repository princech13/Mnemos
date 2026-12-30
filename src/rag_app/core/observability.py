"""
Observability: one Trace per request, exported as Prometheus metrics and a JSONL log.

A trace records stage latencies, token counts, guardrail events and the outcome.
Recording never raises: a broken trace file must not break a user request.
"""
import json
import logging
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

from .. import config

logger = logging.getLogger(__name__)

OUTCOMES = ("answered", "blocked", "no_context", "error")
QUERY_LOG_CHARS = 200

REGISTRY = CollectorRegistry()
_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)

REQUESTS = Counter("rag_requests_total", "RAG requests by endpoint and outcome",
                   ["endpoint", "outcome"], registry=REGISTRY)
REQUEST_SECONDS = Histogram("rag_request_seconds", "End-to-end request latency",
                            ["endpoint"], buckets=_LATENCY_BUCKETS, registry=REGISTRY)
STAGE_SECONDS = Histogram("rag_stage_seconds", "Latency per pipeline stage",
                          ["stage"], buckets=_LATENCY_BUCKETS, registry=REGISTRY)
LLM_TOKENS = Counter("rag_llm_tokens_total", "Tokens processed by the LLM (as reported by Ollama)",
                     ["type"], registry=REGISTRY)
GUARDRAIL_EVENTS = Counter("rag_guardrail_events_total", "Guardrail events",
                           ["stage", "action", "reason"], registry=REGISTRY)
CACHE_REQUESTS = Counter("rag_cache_requests_total", "Semantic cache lookups",
                         ["result"], registry=REGISTRY)
CACHE_TOKENS_SAVED = Counter("rag_cache_tokens_saved_total",
                             "LLM tokens not spent because an answer came from the cache", registry=REGISTRY)
LLM_ERRORS = Counter("rag_llm_errors_total", "Failed LLM calls", ["model"], registry=REGISTRY)
LLM_FALLBACKS = Counter("rag_llm_fallbacks_total", "Answers produced by a fallback model",
                        ["from_model", "to_model"], registry=REGISTRY)

_file_lock = threading.Lock()


class Trace:
    """Timings, token counts and metadata for a single request"""

    def __init__(self, endpoint: str = "query"):
        self.id = uuid.uuid4().hex[:12]
        self.endpoint = endpoint
        self.started_at = datetime.now(timezone.utc)
        self._start = time.perf_counter()
        self.stages: Dict[str, float] = {}  # seconds
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.attrs: Dict = {}

    @contextmanager
    def span(self, name: str):
        """Time a block; repeated spans with the same name add up"""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + time.perf_counter() - start

    def set(self, **attrs) -> None:
        self.attrs.update(attrs)

    def add_tokens(self, prompt: Optional[int], completion: Optional[int]) -> None:
        """Add token counts; ignores values the backend did not report"""
        if isinstance(prompt, int):
            self.prompt_tokens += prompt
        if isinstance(completion, int):
            self.completion_tokens += completion

    def to_dict(self) -> Dict:
        return {
            "trace_id": self.id,
            "timestamp": self.started_at.isoformat(),
            "endpoint": self.endpoint,
            "outcome": self.attrs.get("outcome", "answered"),
            "total_ms": round((time.perf_counter() - self._start) * 1000, 1),
            "stages_ms": {name: round(sec * 1000, 1) for name, sec in self.stages.items()},
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            **{k: v for k, v in self.attrs.items() if k != "outcome"},
        }


def outcome_for(events: List[Dict], early_response: bool) -> str:
    """Classify a finished request from its guardrail events"""
    if any(e["action"] == "blocked" for e in events):
        return "blocked"
    if early_response:
        return "no_context"
    return "answered"


def record(trace: Trace) -> Dict:
    """Update metrics and append the trace to the JSONL log; returns the trace dict"""
    data = trace.to_dict()
    try:
        REQUESTS.labels(trace.endpoint, data["outcome"]).inc()
        REQUEST_SECONDS.labels(trace.endpoint).observe(data["total_ms"] / 1000)
        for stage, seconds in trace.stages.items():
            STAGE_SECONDS.labels(stage).observe(seconds)
        LLM_TOKENS.labels("prompt").inc(trace.prompt_tokens)
        LLM_TOKENS.labels("completion").inc(trace.completion_tokens)
        for event in data.get("guardrail_events", []):
            GUARDRAIL_EVENTS.labels(event["stage"], event["action"], event["reason"]).inc()
        if data.get("cache") in ("hit", "miss"):
            CACHE_REQUESTS.labels(data["cache"]).inc()
        CACHE_TOKENS_SAVED.inc(data.get("tokens_saved", 0))

        if config.OBSERVABILITY_TRACE_FILE:
            path = Path(config.OBSERVABILITY_TRACE_FILE)
            with _file_lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(data) + "\n")
    except Exception:
        logger.exception("Failed to record trace")
    return data


def render_metrics() -> bytes:
    """Prometheus text exposition of all metrics"""
    return generate_latest(REGISTRY)


METRICS_CONTENT_TYPE = CONTENT_TYPE_LATEST
