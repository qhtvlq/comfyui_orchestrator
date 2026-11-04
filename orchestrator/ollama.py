"""Thin async Ollama client with explicit control over what is resident in VRAM."""
from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator

import httpx


class OllamaError(Exception):
    pass


class Ollama:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.pause = None                    # PauseControl (pause.py): no model is loaded or asked anything while the app is paused

    def _client(self, timeout=None) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.url, timeout=httpx.Timeout(timeout, connect=5.0))

    def _step(self):
        import contextlib
        return self.pause.step() if self.pause else contextlib.nullcontext()

    async def alive(self) -> bool:
        try:
            async with self._client(3) as c:
                return (await c.get("/api/version")).status_code == 200
        except Exception:
            return False

    async def tags(self) -> list[dict]:
        async with self._client(10) as c:
            r = await c.get("/api/tags")
            r.raise_for_status()
            return r.json().get("models", [])

    async def ps(self) -> list[dict]:
        try:
            async with self._client(5) as c:
                r = await c.get("/api/ps")
                r.raise_for_status()
                return r.json().get("models", [])
        except Exception:
            return []

    async def show(self, model: str) -> dict:
        async with self._client(10) as c:
            r = await c.post("/api/show", json={"model": model})
            r.raise_for_status()
            return r.json()

    async def has_vision(self, model: str) -> bool:
        if not hasattr(self, "_caps"):
            self._caps: dict[str, list] = {}
        if model not in self._caps:
            try:
                self._caps[model] = (await self.show(model)).get("capabilities", [])
            except Exception:
                return True  # unknown -> optimistic; a real failure surfaces from the chat call itself
        return "vision" in self._caps[model]

    # ------------------------------------------------------------------ residency
    async def load(self, model: str, num_ctx: int, keep_alive: str = "30m") -> None:
        """Force-load a model (empty generate request) with the context size we will use later."""
        async with self._step(), self._client(600) as c:
            r = await c.post("/api/generate", json={"model": model, "keep_alive": keep_alive, "options": {"num_ctx": num_ctx}})
            if r.status_code != 200:
                raise OllamaError(f"load {model}: {r.status_code} {r.text[:300]}")

    async def unload(self, model: str) -> None:
        async with self._client(60) as c:
            await c.post("/api/generate", json={"model": model, "keep_alive": 0})

    async def unload_all(self, except_models: tuple[str, ...] = (), wait: float = 30.0) -> list[str]:
        gone = []
        for m in await self.ps():
            name = m.get("name") or m.get("model")
            if name in except_models:
                continue
            await self.unload(name)
            gone.append(name)
        # unloading is asynchronous on the server side; wait until /api/ps agrees
        loop = asyncio.get_event_loop()
        end = loop.time() + wait
        while loop.time() < end:
            left = [(m.get("name") or m.get("model")) for m in await self.ps()]
            if not [x for x in left if x not in except_models]:
                break
            await asyncio.sleep(0.5)
        return gone

    # ------------------------------------------------------------------ chat
    def _payload(self, model, messages, tools, think, options, keep_alive, fmt, stream):
        p: dict[str, Any] = {"model": model, "messages": messages, "stream": stream}
        if tools:
            p["tools"] = tools
        if think is not None:
            p["think"] = think
        if options:
            p["options"] = options
        if keep_alive is not None:
            p["keep_alive"] = keep_alive
        if fmt is not None:
            p["format"] = fmt
        return p

    async def chat_stream(self, model: str, messages: list[dict], *, tools=None, think=None, options=None,
                          keep_alive=None, fmt=None) -> AsyncIterator[dict]:
        payload = self._payload(model, messages, tools, think, options, keep_alive, fmt, True)
        async with self._step(), self._client(None) as c:
            async with c.stream("POST", "/api/chat", json=payload) as r:
                if r.status_code != 200:
                    body = (await r.aread()).decode(errors="replace")
                    raise OllamaError(f"chat {r.status_code}: {body[:500]}")
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if "error" in obj:
                        raise OllamaError(obj["error"])
                    yield obj

    async def chat(self, model: str, messages: list[dict], *, tools=None, think=None, options=None,
                   keep_alive=None, fmt=None) -> dict:
        """Non-streaming convenience: returns the final assistant message dict."""
        payload = self._payload(model, messages, tools, think, options, keep_alive, fmt, False)
        async with self._step(), self._client(None) as c:
            r = await c.post("/api/chat", json=payload)
            if r.status_code != 200:
                raise OllamaError(f"chat {r.status_code}: {r.text[:500]}")
            return r.json()["message"]
