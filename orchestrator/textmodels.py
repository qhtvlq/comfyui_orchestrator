"""Registry of text models the app can call in for a role (writing pipeline spec): a config file, not hard-coded names.

Each record: id, role, ollama_model, endpoint, context_tokens, run_ctx, max_output_tokens, max_chunk_tokens, prompt_format, strengths, license_note.
`context_tokens` is read from the model's own metadata when the file says null; `max_chunk_tokens` (the biggest piece of work to hand the model)
defaults to half the window the app loads it with, leaving room for the bible excerpt, instructions and the reply."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

FILE = Path(__file__).resolve().parent.parent / "text_models.json"


def load() -> dict[str, dict]:
    try:
        return {m["id"]: m for m in json.loads(FILE.read_text())["models"]}
    except Exception:
        return {}


def save(models: dict[str, dict]) -> None:
    FILE.write_text(json.dumps({"models": list(models.values())}, indent=2))


async def resolve(app: "App", mid: str) -> dict:
    """The record with its real model name, installed flag and context numbers filled in."""
    rec = dict(load().get(mid) or {})
    if not rec:
        raise KeyError(f"no text model '{mid}' in text_models.json")
    rec["model"] = app.cfg.planner_model if rec["ollama_model"] == "@planner" else rec["ollama_model"]
    tags = {m.get("name") or m.get("model") for m in await app.ollama.tags()}
    rec["installed"] = rec["model"] in tags
    ctx = rec.get("context_tokens")
    if not ctx:
        try:
            info = (await app.ollama.show(rec["model"])).get("model_info", {})
            ctx = next((v for k, v in info.items() if k.endswith(".context_length")), None)
        except Exception:
            ctx = None
    rec["context_tokens"] = ctx
    run = rec.get("run_ctx") or (app.cfg.planner_ctx if rec["ollama_model"] == "@planner" else 32768)
    rec["run_ctx"] = min(run, ctx) if ctx else run
    rec["max_chunk_tokens"] = rec.get("max_chunk_tokens") or max(1500, rec["run_ctx"] // 2)
    return rec
