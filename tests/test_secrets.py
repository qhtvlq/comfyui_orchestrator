import json

import pytest

from orchestrator import secrets


def test_missing_key_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(secrets, "SECRETS_PATH", tmp_path / ".secrets.json")
    assert secrets.get_api_key() == ""


def test_save_and_read_key(tmp_path, monkeypatch):
    path = tmp_path / ".secrets.json"
    monkeypatch.setattr(secrets, "SECRETS_PATH", path)

    secrets.set_api_key("test-secret-123")

    assert secrets.get_api_key() == "test-secret-123"
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "api_key": "test-secret-123"
    }


def test_replace_key(tmp_path, monkeypatch):
    monkeypatch.setattr(secrets, "SECRETS_PATH", tmp_path / ".secrets.json")

    secrets.set_api_key("old-key")
    secrets.set_api_key("new-key")

    assert secrets.get_api_key() == "new-key"


def test_delete_key(tmp_path, monkeypatch):
    path = tmp_path / ".secrets.json"
    monkeypatch.setattr(secrets, "SECRETS_PATH", path)

    secrets.set_api_key("test-key")
    secrets.delete_api_key()

    assert not path.exists()
    assert secrets.get_api_key() == ""


def test_empty_key_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(secrets, "SECRETS_PATH", tmp_path / ".secrets.json")

    with pytest.raises(ValueError):
        secrets.set_api_key("   ")


def test_corrupt_file_raises_error(tmp_path, monkeypatch):
    path = tmp_path / ".secrets.json"
    monkeypatch.setattr(secrets, "SECRETS_PATH", path)
    path.write_text("{broken", encoding="utf-8")

    with pytest.raises(RuntimeError):
        secrets.get_api_key()
