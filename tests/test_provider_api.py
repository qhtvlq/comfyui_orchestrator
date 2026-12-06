from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from orchestrator import secrets, server


def make_client(tmp_path, monkeypatch, *, host="127.0.0.1:8777", ip="127.0.0.1"):
    monkeypatch.setattr(secrets, "SECRETS_PATH", tmp_path / ".secrets.json")
    monkeypatch.setenv("ORCH_PROJECTS", str(tmp_path / "projects"))

    api = server.create_app()
    api.state.orch.store.root = Path(tmp_path / "projects")

    return TestClient(
        api,
        base_url=f"http://{host}",
        client=(ip, 50000),
    )


def test_secrets_status_does_not_expose_api_key(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch)

    assert c.get("/api/secrets/status").json() == {"configured": False}

    r = c.put("/api/secrets/api-key", json={"api_key": "secret-test-key"})
    assert r.status_code == 200

    status = c.get("/api/secrets/status")
    assert status.status_code == 200
    assert status.json() == {"configured": True}
    assert "secret-test-key" not in status.text


def test_set_and_replace_api_key(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch)

    first = c.put("/api/secrets/api-key", json={"api_key": "first-key"})
    assert first.status_code == 200
    assert first.json() == {"ok": True}
    assert secrets.get_api_key() == "first-key"

    second = c.put("/api/secrets/api-key", json={"api_key": "second-key"})
    assert second.status_code == 200
    assert second.json() == {"ok": True}
    assert secrets.get_api_key() == "second-key"

    assert "second-key" not in second.text


def test_delete_api_key(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch)
    secrets.set_api_key("delete-me")

    r = c.delete("/api/secrets/api-key")

    assert r.status_code == 200
    assert r.json() == {"ok": True}
    assert secrets.get_api_key() == ""
    assert c.get("/api/secrets/status").json() == {"configured": False}


@pytest.mark.parametrize("value", ["", "   ", None])
def test_empty_api_key_is_rejected(tmp_path, monkeypatch, value):
    c = make_client(tmp_path, monkeypatch)

    r = c.put("/api/secrets/api-key", json={"api_key": value})

    assert r.status_code == 400
    assert secrets.get_api_key() == ""


def test_local_request_without_origin_is_allowed(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch)

    r = c.put("/api/secrets/api-key", json={"api_key": "local-key"})

    assert r.status_code == 200


def test_matching_origin_is_allowed(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch)

    r = c.put(
        "/api/secrets/api-key",
        json={"api_key": "same-origin-key"},
        headers={"Origin": "http://127.0.0.1:8777"},
    )

    assert r.status_code == 200


def test_mismatching_origin_is_rejected(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch)

    r = c.put(
        "/api/secrets/api-key",
        json={"api_key": "must-not-save"},
        headers={"Origin": "http://evil.example"},
    )

    assert r.status_code == 403
    assert secrets.get_api_key() == ""


def test_non_loopback_client_is_rejected(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch, ip="192.0.2.10")

    r = c.put("/api/secrets/api-key", json={"api_key": "must-not-save"})

    assert r.status_code == 403
    assert secrets.get_api_key() == ""


def test_non_loopback_host_is_rejected(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch, host="example.com:8777")

    r = c.put("/api/secrets/api-key", json={"api_key": "must-not-save"})

    assert r.status_code == 403
    assert secrets.get_api_key() == ""


def test_delete_api_key_rejects_mismatching_origin(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch)
    secrets.set_api_key("keep-this-key")

    r = c.delete(
        "/api/secrets/api-key",
        headers={"Origin": "http://evil.example"},
    )

    assert r.status_code == 403
    assert secrets.get_api_key() == "keep-this-key"


def test_mismatching_origin_port_is_rejected(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch)

    r = c.put(
        "/api/secrets/api-key",
        json={"api_key": "must-not-save"},
        headers={"Origin": "http://127.0.0.1:8778"},
    )

    assert r.status_code == 403
    assert secrets.get_api_key() == ""


def test_mismatching_origin_scheme_is_rejected(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch)

    r = c.put(
        "/api/secrets/api-key",
        json={"api_key": "must-not-save"},
        headers={"Origin": "https://127.0.0.1:8777"},
    )

    assert r.status_code == 403
    assert secrets.get_api_key() == ""


def test_localhost_host_is_allowed(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch, host="localhost:8777")

    r = c.put("/api/secrets/api-key", json={"api_key": "localhost-key"})

    assert r.status_code == 200
    assert secrets.get_api_key() == "localhost-key"


def test_null_origin_is_rejected(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch)

    r = c.put(
        "/api/secrets/api-key",
        json={"api_key": "must-not-save"},
        headers={"Origin": "null"},
    )

    assert r.status_code == 403
    assert secrets.get_api_key() == ""


def test_origin_with_path_is_rejected(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch)

    r = c.put(
        "/api/secrets/api-key",
        json={"api_key": "must-not-save"},
        headers={"Origin": "http://127.0.0.1:8777/evil"},
    )

    assert r.status_code == 403
    assert secrets.get_api_key() == ""


def test_host_with_path_is_rejected(tmp_path, monkeypatch):
    c = make_client(tmp_path, monkeypatch)

    r = c.put(
        "/api/secrets/api-key",
        json={"api_key": "must-not-save"},
        headers={"Host": "127.0.0.1:8777/evil"},
    )

    assert r.status_code == 403
    assert secrets.get_api_key() == ""


def test_ipv6_loopback_host_is_allowed(tmp_path, monkeypatch):
    c = make_client(
        tmp_path,
        monkeypatch,
        host="[::1]:8777",
    )

    r = c.put(
        "/api/secrets/api-key",
        json={"api_key": "ipv6-local-key"},
    )

    assert r.status_code == 200
    assert secrets.get_api_key() == "ipv6-local-key"
