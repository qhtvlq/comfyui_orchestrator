import json
import pytest

from orchestrator import secrets


def test_missing_file_returns_empty_dict(monkeypatch, tmp_path):
    monkeypatch.setattr(secrets, "SECRETS_PATH", tmp_path / ".secrets.json")

    assert secrets.load() == {}
    assert secrets.get_api_key() == ""


def test_set_and_get_api_key(monkeypatch, tmp_path):
    path = tmp_path / ".secrets.json"
    monkeypatch.setattr(secrets, "SECRETS_PATH", path)

    secrets.set_api_key("  test-key-123  ")

    assert secrets.get_api_key() == "test-key-123"
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "api_key": "test-key-123"
    }


def test_replace_api_key(monkeypatch, tmp_path):
    monkeypatch.setattr(secrets, "SECRETS_PATH", tmp_path / ".secrets.json")

    secrets.set_api_key("old-key")
    secrets.set_api_key("new-key")

    assert secrets.get_api_key() == "new-key"


def test_delete_api_key_preserves_other_values(monkeypatch, tmp_path):
    path = tmp_path / ".secrets.json"
    monkeypatch.setattr(secrets, "SECRETS_PATH", path)

    secrets.save({
        "api_key": "test-key",
        "other_secret": "keep-me",
    })

    secrets.delete_api_key()

    assert secrets.load() == {"other_secret": "keep-me"}
    assert path.exists()


def test_delete_last_key_removes_file(monkeypatch, tmp_path):
    path = tmp_path / ".secrets.json"
    monkeypatch.setattr(secrets, "SECRETS_PATH", path)

    secrets.set_api_key("test-key")
    secrets.delete_api_key()

    assert not path.exists()
    assert secrets.get_api_key() == ""


def test_empty_api_key_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(secrets, "SECRETS_PATH", tmp_path / ".secrets.json")

    with pytest.raises(ValueError):
        secrets.set_api_key("")

    with pytest.raises(ValueError):
        secrets.set_api_key("   ")


def test_invalid_json_raises_secrets_error(monkeypatch, tmp_path):
    path = tmp_path / ".secrets.json"
    path.write_text("{invalid json", encoding="utf-8")
    monkeypatch.setattr(secrets, "SECRETS_PATH", path)

    with pytest.raises(secrets.SecretsError):
        secrets.load()


def test_non_object_json_raises_secrets_error(monkeypatch, tmp_path):
    path = tmp_path / ".secrets.json"
    path.write_text('["not", "an", "object"]', encoding="utf-8")
    monkeypatch.setattr(secrets, "SECRETS_PATH", path)

    with pytest.raises(secrets.SecretsError):
        secrets.load()


def test_non_string_api_key_raises_secrets_error(monkeypatch, tmp_path):
    path = tmp_path / ".secrets.json"
    path.write_text('{"api_key": 123}', encoding="utf-8")
    monkeypatch.setattr(secrets, "SECRETS_PATH", path)

    with pytest.raises(secrets.SecretsError):
        secrets.get_api_key()
