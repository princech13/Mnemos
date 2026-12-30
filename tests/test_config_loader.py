from src.rag_app.config_loader import Config

TOML = """
[milvus]
host = "localhost"
port = 19530

[cache]
enabled = true
similarity_threshold = 0.95

[gateway]
fallback_models = ["granite4"]
"""


def load(tmp_path, monkeypatch, **env):
    path = tmp_path / "config.toml"
    path.write_text(TOML)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return Config(str(path))


def test_no_overrides_keeps_file_values(tmp_path, monkeypatch):
    cfg = load(tmp_path, monkeypatch)
    assert cfg.milvus == {"host": "localhost", "port": 19530}


def test_env_overrides_are_typed_like_the_original(tmp_path, monkeypatch):
    cfg = load(tmp_path, monkeypatch, RAG__MILVUS__HOST="milvus", RAG__MILVUS__PORT="19531",
               RAG__CACHE__ENABLED="false", RAG__CACHE__SIMILARITY_THRESHOLD="0.9",
               RAG__GATEWAY__FALLBACK_MODELS='["a", "b"]')
    assert cfg.milvus == {"host": "milvus", "port": 19531}
    assert cfg.get("cache.enabled") is False
    assert cfg.get("cache.similarity_threshold") == 0.9
    assert cfg.get("gateway.fallback_models") == ["a", "b"]


def test_unknown_keys_and_malformed_names_are_ignored(tmp_path, monkeypatch):
    cfg = load(tmp_path, monkeypatch, RAG__MILVUS__NOPE="x", RAG__NOPE__HOST="x", RAG__MILVUS="x")
    assert cfg.milvus == {"host": "localhost", "port": 19530}


def test_server_main_passes_app_object_without_reload(monkeypatch):
    """A string import path would need `src` on sys.path, which a clean clone does not have"""
    import uvicorn
    from src.rag_app import server

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda target, **kw: calls.append((target, kw)))
    monkeypatch.setitem(server.config.server, "reload", False)
    server.main()
    assert calls[0][0] is server.app
