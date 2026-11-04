"""Qwen3-TTS (1.7B) client. The models run in a worker process under ComfyUI's own Python (tts_worker.py) because the Vantage-Nodes inference library needs ComfyUI's
transformers version. Killing the worker is how the GPU is handed back to the language models.

Three models: VoiceDesign (a voice from a text description), Base (voice cloning from a reference clip) and CustomVoice (preset speakers). Consistency across a long film
comes from design -> clone: a designed or supplied reference clip becomes a saved clone prompt, and EVERY line is spoken through that prompt."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

PY = Path.home() / "ComfyUI" / "venv" / "bin" / "python3"
WORKER = Path(__file__).resolve().parent / "tts_worker.py"
SITE = Path(__file__).resolve().parent.parent / "tts_site"      # transformers 4.57.3 + huggingface_hub 0.36 + tokenizers 0.22 (the versions the TTS library was written for), private to the worker
MODELS = Path.home() / "ComfyUI" / "models" / "qwen-tts"
VANTAGE = Path.home() / "ComfyUI" / "custom_nodes" / "Vantage-Nodes"
KINDS = {"design": "Qwen3-TTS-12Hz-1.7B-VoiceDesign", "clone": "Qwen3-TTS-12Hz-1.7B-Base", "custom": "Qwen3-TTS-12Hz-1.7B-CustomVoice"}


def available() -> dict[str, bool]:
    return {k: (MODELS / v).is_dir() and any((MODELS / v).iterdir()) for k, v in KINDS.items()} | {"library": VANTAGE.is_dir(), "python": PY.exists(), "site": SITE.is_dir()}


class Worker:
    def __init__(self):
        self.proc: asyncio.subprocess.Process | None = None
        self.lock = asyncio.Lock()

    async def start(self):
        if self.proc and self.proc.returncode is None:
            return
        if not PY.exists():
            raise RuntimeError(f"ComfyUI's Python not found at {PY}")
        log = open("/tmp/tts_worker.log", "ab")
        env = {**os.environ, "PYTHONPATH": str(SITE) + os.pathsep + os.environ.get("PYTHONPATH", "")}
        self.proc = await asyncio.create_subprocess_exec(str(PY), str(WORKER), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log, limit=2 ** 24, env=env)

    pause = None                             # PauseControl (pause.py), set by the app

    async def call(self, op: str, **kw) -> dict:
        import contextlib
        async with (self.pause.step("atomic") if self.pause else contextlib.nullcontext()), self.lock:
            await self.start()
            self.proc.stdin.write((json.dumps({"op": op, **kw}) + "\n").encode())
            await self.proc.stdin.drain()
            while True:
                line = await self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("the TTS worker exited (see /tmp/tts_worker.log)")
                if line.startswith(b"@@"):
                    r = json.loads(line[2:])
                    if not r.pop("ok"):
                        raise RuntimeError(r.get("error", "TTS worker error"))
                    return r

    async def close(self):
        """Kill the worker: this is what frees its VRAM for the language models."""
        p, self.proc = self.proc, None
        if p and p.returncode is None:
            p.kill()
            await p.wait()


_w = Worker()


async def shutdown() -> None:
    await _w.close()


async def design(text: str, instruct: str, out: Path, language: str = "english", seed: int = 0, **kw) -> dict:
    """A voice from a description: speaks `text` in a voice matching `instruct`. -> {path, sr, seconds}"""
    return await _w.call("design", text=text, instruct=instruct, out=str(out), language=language, seed=seed, **kw)


async def make_prompt(ref: Path, ref_text: str | None, out: Path) -> dict:
    """Clone prompt from a reference clip (with its transcript: far better than x-vector only), saved to `out`. Reusable for every line of that voice."""
    return await _w.call("make_prompt", ref=str(ref), ref_text=ref_text or "", out=str(out))


async def speak(prompt: Path, text: str, out: Path, language: str = "english", seed: int = 0, **kw) -> dict:
    return await _w.call("speak", prompt=str(prompt), text=text, out=str(out), language=language, seed=seed, **kw)
