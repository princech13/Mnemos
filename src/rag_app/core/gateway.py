"""
LLM gateway: semantic cache, model fallback and token budgets.

- SemanticCache: reuses an earlier answer when the new question's embedding is
  close to a cached one AND the retrieved context is identical, so an answer is
  never served for context it was not generated from.
- LLMGateway: tries the primary model, then each fallback model in order.
- TokenBudget: counts the tokens Ollama reports and refuses new generations once
  the daily limit is reached.

All state is in memory and resets when the server restarts.
"""
import hashlib
import logging
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Dict, FrozenSet, Iterator, List, Optional, Sequence

import numpy as np

from . import observability
from .observability import Trace

logger = logging.getLogger(__name__)

BUDGET_ANSWER = "The daily token budget has been used up. Please try again later."


def context_fingerprint(results: List[Dict]) -> FrozenSet[str]:
    """Order-insensitive identity of the retrieved context (by chunk text)"""
    return frozenset(hashlib.sha1(r["text"].encode("utf-8")).hexdigest()[:16] for r in results)


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token); only used for the context budget"""
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Semantic cache
# ---------------------------------------------------------------------------
class SemanticCache:
    """In-memory LRU cache of LLM answers keyed by query embedding and context"""

    def __init__(self, threshold: float = 0.95, ttl_seconds: float = 3600, max_entries: int = 256):
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._entries: "OrderedDict[int, Dict]" = OrderedDict()
        self._next_id = 0
        self._lock = threading.Lock()

    @staticmethod
    def _unit(embedding: np.ndarray) -> Optional[np.ndarray]:
        norm = np.linalg.norm(embedding)
        return embedding / norm if norm > 0 else None

    def get(self, embedding: np.ndarray, fingerprint: FrozenSet[str]) -> Optional[Dict]:
        """Best fresh entry with similarity >= threshold and the same context, else None"""
        query = self._unit(embedding)
        if query is None:
            return None
        now = time.time()
        best_id, best_score = None, self.threshold
        with self._lock:
            for entry_id, entry in list(self._entries.items()):
                if now - entry["created"] > self.ttl_seconds:
                    del self._entries[entry_id]
                    continue
                if entry["fingerprint"] != fingerprint:
                    continue
                score = float(np.dot(query, entry["embedding"]))
                if score >= best_score:
                    best_id, best_score = entry_id, score
            if best_id is None:
                return None
            self._entries.move_to_end(best_id)
            return {**self._entries[best_id], "score": best_score}

    def put(self, embedding: np.ndarray, fingerprint: FrozenSet[str], response: str, tokens: int) -> None:
        query = self._unit(embedding)
        if query is None:
            return
        with self._lock:
            self._entries[self._next_id] = {"embedding": query, "fingerprint": fingerprint,
                                            "response": response, "tokens": tokens, "created": time.time()}
            self._next_id += 1
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------------------
# Token budget
# ---------------------------------------------------------------------------
class TokenBudget:
    """Daily (UTC) token counter. A limit of 0 means unlimited."""

    def __init__(self, daily_limit: int = 0):
        self.daily_limit = daily_limit
        self._day = self._today()
        self._used = 0
        self._lock = threading.Lock()

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _roll(self) -> None:
        today = self._today()
        if today != self._day:
            self._day, self._used = today, 0

    @property
    def used(self) -> int:
        with self._lock:
            self._roll()
            return self._used

    def add(self, tokens: int) -> None:
        with self._lock:
            self._roll()
            self._used += tokens

    def exhausted(self) -> bool:
        return self.daily_limit > 0 and self.used >= self.daily_limit


# ---------------------------------------------------------------------------
# Gateway
# ---------------------------------------------------------------------------
class LLMGateway:
    """Calls Ollama with fallback models and token accounting"""

    def __init__(self, client, model: str, fallback_models: Sequence[str] = (),
                 budget: Optional[TokenBudget] = None):
        self.client = client
        self.model = model
        self.fallback_models = list(fallback_models)
        self.budget = budget or TokenBudget()

    @property
    def models(self) -> List[str]:
        return [self.model, *[m for m in self.fallback_models if m != self.model]]

    def _count_tokens(self, response, trace: Trace) -> None:
        prompt, completion = response.get("prompt_eval_count"), response.get("eval_count")
        trace.add_tokens(prompt, completion)
        self.budget.add(sum(n for n in (prompt, completion) if isinstance(n, int)))

    def _failed(self, model: str, error: Exception) -> None:
        observability.LLM_ERRORS.labels(model).inc()
        logger.warning(f"LLM call to {model} failed: {type(error).__name__}: {error}")

    def _succeeded(self, model: str, attempt: int, trace: Trace) -> None:
        trace.set(model=model, fallback=attempt > 0)
        if attempt > 0:
            observability.LLM_FALLBACKS.labels(self.model, model).inc()
            logger.warning(f"Answered with fallback model {model} (primary: {self.model})")

    def chat(self, messages: List[Dict], options: Dict, trace: Trace) -> str:
        """Return the answer text; raises the last error if every model fails"""
        last_error = None
        for attempt, model in enumerate(self.models):
            try:
                with trace.span("generate"):
                    response = self.client.chat(model=model, messages=messages, options=options)
            except Exception as e:
                self._failed(model, e)
                last_error = e
                continue
            self._count_tokens(response, trace)
            self._succeeded(model, attempt, trace)
            return response["message"]["content"]
        raise last_error

    def chat_stream(self, messages: List[Dict], options: Dict, trace: Trace) -> Iterator[str]:
        """
        Yield answer fragments. A failure before the first fragment falls back to the
        next model; a failure after output has started is raised (it cannot be unsent).
        """
        last_error = None
        for attempt, model in enumerate(self.models):
            started = False
            try:
                with trace.span("generate"):
                    stream = self.client.chat(model=model, messages=messages, options=options, stream=True)
                    for chunk in stream:
                        if "message" in chunk and "content" in chunk["message"]:
                            started = True
                            yield chunk["message"]["content"]
                        # Ollama reports token counts on the final chunk
                        self._count_tokens(chunk, trace)
            except Exception as e:
                self._failed(model, e)
                if started:
                    raise
                last_error = e
                continue
            self._succeeded(model, attempt, trace)
            return
        raise last_error
