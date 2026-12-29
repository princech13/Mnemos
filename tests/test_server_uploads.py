"""
Tests for upload/delete filename handling (path traversal protection)
"""
import io

import pytest
from fastapi.testclient import TestClient

from src.rag_app import server


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setitem(server.config.paths, "upload_dir", str(tmp_path / "uploads"))
    (tmp_path / "uploads").mkdir()
    return TestClient(server.app)  # no context manager: startup (Milvus/Ollama) is not run


def test_upload_strips_directory_components(client, tmp_path):
    response = client.post(
        "/documents/upload",
        files={"file": ("../../evil.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert response.status_code == 200
    assert response.json()["filename"] == "evil.txt"
    assert (tmp_path / "uploads" / "evil.txt").exists()
    assert not (tmp_path.parent / "evil.txt").exists()


def test_upload_rejects_unsupported_extension(client):
    response = client.post(
        "/documents/upload",
        files={"file": ("notes.exe", io.BytesIO(b"x"), "application/octet-stream")},
    )
    assert response.status_code == 400


def test_delete_cannot_escape_upload_dir(client, tmp_path):
    outside = tmp_path / "secret.txt"
    outside.write_text("keep me")
    response = client.delete("/documents/..%2Fsecret.txt")
    assert response.status_code == 404
    assert outside.exists()
