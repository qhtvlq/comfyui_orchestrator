"""The voice library (audio and assembly spec: Voices and speech).

Each voice is a saved record every project reuses, so a character sounds the same in every scene. A voice is created by DESCRIBING it (the app generates
candidates and the user picks one) or by SUPPLYING a reference clip (only audio the user has the right to use); either way the chosen clip becomes a saved
clone prompt, and every line of that voice is spoken through it. Each new voice gets a sample line the user approves before it is used in a project.

  voices/<voice_id>.json          the record (below)           voices/<voice_id>_ref.wav        the reference clip
  voices/<voice_id>.prompt.pt     the saved clone prompt       voices/<voice_id>_sample.wav     the sample line

  {"voice_id": "mara_v2", "character": "mara", "tts_model": "...", "reference_audio": "voices/mara_v2_ref.wav", "description": "low, dry, tired; speaks slowly",
   "settings": {"speed": 1.0, "seed": 18422}, "approved": true, ...}
"""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from . import listener, tts

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

ROOT = Path(__file__).resolve().parent.parent / "voices"
TTS_MODEL = "Qwen3-TTS-12Hz-1.7B (VoiceDesign -> Base clone)"
SAMPLE_DEFAULT = "The light was different then, and so were we. Do you remember how it felt?"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or "voice"


def _p(vid: str, suffix: str) -> Path:
    return ROOT / f"{vid}{suffix}"


def list_voices() -> list[dict]:
    ROOT.mkdir(exist_ok=True)
    out = []
    for f in sorted(ROOT.glob("*.json")):
        try:
            out.append(json.loads(f.read_text()))
        except Exception:
            pass
    return out


def get(vid: str) -> dict:
    f = _p(vid, ".json")
    if not f.exists():
        raise KeyError(vid)
    return json.loads(f.read_text())


def save(rec: dict) -> dict:
    ROOT.mkdir(exist_ok=True)
    _p(rec["voice_id"], ".json").write_text(json.dumps(rec, indent=2))
    return rec


def new_id(name: str) -> str:
    base, i = slug(name), 1
    while _p(f"{base}_v{i}", ".json").exists():
        i += 1
    return f"{base}_v{i}"


def prompt_file(vid: str) -> Path:
    return _p(vid, ".prompt.pt")


def rel(f: Path) -> str:
    return str(f.relative_to(ROOT.parent))


async def _gpu(app: "App") -> None:
    await app.vram.to_comfy()                       # the TTS worker needs the GPU: Ollama's models are unloaded first


async def candidates(app: "App", description: str, sample_text: str = SAMPLE_DEFAULT, n: int = 3, language: str = "english") -> list[dict]:
    """Generate `n` candidate voices from a description (same sample line, different seeds) for the user to listen to and choose from."""
    await _gpu(app)
    batch = uuid.uuid4().hex[:6]
    d = ROOT / "candidates" / batch
    d.mkdir(parents=True, exist_ok=True)
    out = []
    try:
        for i in range(n):
            seed = int(time.time() * 1000) % 100000 + i * 7919
            r = await tts.design(sample_text, description, d / f"c{i + 1}.wav", language=language, seed=seed)
            out.append({"id": f"{batch}:{i + 1}", "file": rel(d / f"c{i + 1}.wav"), "seed": seed, "seconds": r["seconds"], "description": description, "sample_text": sample_text})
    finally:
        await tts.shutdown()
    return out


async def create(app: "App", name: str, character: str, ref: Path, ref_text: str | None, description: str, source: str, sample_text: str = SAMPLE_DEFAULT,
                 seed: int | None = None, rights_confirmed: bool = False, language: str = "english") -> dict:
    """Make a voice from a chosen clip (a candidate, or one the user supplied): transcribe it if its text is not known, build the clone prompt, speak the sample line."""
    if source == "reference" and not rights_confirmed:
        raise ValueError("confirm that you have the right to use this reference audio")
    vid = new_id(name or character)
    ROOT.mkdir(exist_ok=True)
    ref_dst = _p(vid, "_ref.wav")
    shutil.copy(ref, ref_dst)
    await _gpu(app)
    try:
        if not (ref_text or "").strip():                # a reference clip works far better with its own transcript
            r = await asyncio.get_running_loop().run_in_executor(None, lambda: listener.transcribe(ref_dst, "speech"))
            ref_text = " ".join(l["text"] for l in r["lines"]).strip()
            listener.unload()
        await tts.make_prompt(ref_dst, ref_text, prompt_file(vid))
        seed = int(seed if seed is not None else time.time()) % 1000000
        await tts.speak(prompt_file(vid), sample_text, _p(vid, "_sample.wav"), language=language, seed=seed)
    finally:
        await tts.shutdown()
    rec = {"voice_id": vid, "name": name or character, "character": slug(character), "tts_model": TTS_MODEL, "reference_audio": rel(ref_dst), "ref_text": ref_text, "description": description,
           "settings": {"speed": 1.0, "seed": seed, "language": language}, "prompt": rel(prompt_file(vid)), "sample_audio": rel(_p(vid, "_sample.wav")), "sample_text": sample_text, "source": source,
           "license_note": ("reference audio supplied by the user, who confirmed the right to use it" if source == "reference" else "generated by the app from a description"), "approved": False, "created": time.time()}
    return save(rec)


async def resample(app: "App", vid: str, text: str, seed: int | None = None) -> dict:
    """Speak a new sample line in this voice (e.g. a line from the actual script) for the user to approve."""
    rec = get(vid)
    await _gpu(app)
    try:
        await tts.speak(prompt_file(vid), text, _p(vid, "_sample.wav"), language=rec["settings"].get("language", "english"), seed=int(seed if seed is not None else time.time()) % 1000000)
    finally:
        await tts.shutdown()
    rec.update(sample_text=text, approved=False)
    return save(rec)


def approve(vid: str, approved: bool = True) -> dict:
    rec = get(vid)
    rec["approved"] = bool(approved)
    return save(rec)


def update(vid: str, **fields) -> dict:
    rec = get(vid)
    for k in ("name", "description"):
        if k in fields and fields[k] is not None:
            rec[k] = str(fields[k])
    if fields.get("speed") is not None:
        rec["settings"]["speed"] = max(0.7, min(1.3, float(fields["speed"])))
    return save(rec)


def delete(vid: str) -> None:
    for suffix in (".json", "_ref.wav", ".prompt.pt", "_sample.wav"):
        _p(vid, suffix).unlink(missing_ok=True)
