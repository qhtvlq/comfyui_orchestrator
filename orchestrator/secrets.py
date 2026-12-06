"""Local API credentials stored outside config.json and source control."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .config import ROOT

SECRETS_PATH = ROOT / ".secrets.json"


def get_api_key() -> str:
    """Return the configured API key, or an empty string when not configured."""
    if not SECRETS_PATH.exists():
        return ""

    try:
        data = json.loads(SECRETS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read secrets file: {exc}") from exc

    if not isinstance(data, dict):
        raise RuntimeError("Invalid secrets file: expected a JSON object")

    value = data.get("api_key", "")
    if not isinstance(value, str):
        raise RuntimeError("Invalid secrets file: api_key must be a string")

    return value


def set_api_key(value: str) -> None:
    """Atomically save or replace the API key."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("API key must be a non-empty string")

    SECRETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=".secrets-",
        suffix=".tmp",
        dir=SECRETS_PATH.parent,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"api_key": value}, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_name, SECRETS_PATH)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def delete_api_key() -> None:
    """Remove the local API key file."""
    try:
        SECRETS_PATH.unlink()
    except FileNotFoundError:
        pass
