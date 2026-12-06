"""Local storage for provider credentials, kept separate from public app config."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SECRETS_PATH = ROOT / ".secrets.json"


class SecretsError(Exception):
    """Raised when local credential storage cannot be read or written."""


def load() -> dict[str, Any]:
    """Load stored secrets. A missing file means no credentials are configured."""
    if not SECRETS_PATH.exists():
        return {}

    try:
        data = json.loads(SECRETS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise SecretsError(f"cannot read secrets file: {e}") from e

    if not isinstance(data, dict):
        raise SecretsError("secrets file must contain a JSON object")

    return data


def save(data: dict[str, Any]) -> None:
    """Persist secrets locally."""
    if not isinstance(data, dict):
        raise TypeError("secrets data must be a dictionary")

    try:
        SECRETS_PATH.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as e:
        raise SecretsError(f"cannot write secrets file: {e}") from e


def get_api_key() -> str:
    """Return the configured provider API key, or an empty string."""
    value = load().get("api_key", "")
    if not isinstance(value, str):
        raise SecretsError("stored api_key must be a string")
    return value


def set_api_key(value: str) -> None:
    """Set or replace the provider API key."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("API key must be a non-empty string")

    data = load()
    data["api_key"] = value.strip()
    save(data)


def delete_api_key() -> None:
    """Delete the provider API key without disturbing other stored settings."""
    data = load()
    data.pop("api_key", None)

    if data:
        save(data)
    elif SECRETS_PATH.exists():
        try:
            SECRETS_PATH.unlink()
        except OSError as e:
            raise SecretsError(f"cannot delete secrets file: {e}") from e
