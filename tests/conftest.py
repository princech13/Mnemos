import pytest

from src.rag_app import config


@pytest.fixture(autouse=True)
def no_trace_file(monkeypatch):
    """Keep tests from writing traces into the repo"""
    monkeypatch.setattr(config, "OBSERVABILITY_TRACE_FILE", "")
