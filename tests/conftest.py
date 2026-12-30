import pytest

from src.rag_app import config


@pytest.fixture(autouse=True)
def isolated_defaults(monkeypatch):
    """Keep tests off the repo's trace log and independent of cache, fallback and budget settings"""
    monkeypatch.setattr(config, "OBSERVABILITY_TRACE_FILE", "")
    monkeypatch.setattr(config, "CACHE_ENABLED", False)
    monkeypatch.setattr(config, "GATEWAY_FALLBACK_MODELS", [])
    monkeypatch.setattr(config, "GATEWAY_DAILY_TOKEN_BUDGET", 0)
    monkeypatch.setattr(config, "GATEWAY_MAX_CONTEXT_TOKENS", 0)
