"""Async ComfyUI client: upload inputs, queue API-format prompts, follow progress, fetch outputs, free VRAM."""
from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any, Callable

import httpx

try:
    import websockets
except Exception:  # websockets is optional; we fall back to polling /history
    websockets = None


class ComfyError(Exception):
    def __init__(self, msg: str, details: Any = None):
        super().__init__(msg)
        self.details = details


class Comfy:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.client_id = uuid.uuid4().hex
        self._object_info: dict | None = None
        self.pause = None                    # PauseControl (pause.py): nothing new is sent to ComfyUI while the app is paused

    def _client(self, timeout=30) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.url, timeout=httpx.Timeout(timeout, connect=5.0))

    async def alive(self) -> bool:
        try:
            async with self._client(3) as c:
                return (await c.get("/system_stats")).status_code == 200
        except Exception:
            return False

    async def object_info(self, refresh=False) -> dict:
        if self._object_info is None or refresh:
            async with self._client(120) as c:
                r = await c.get("/object_info")
                r.raise_for_status()
                self._object_info = r.json()
        return self._object_info

    async def system_stats(self) -> dict:
        async with self._client(5) as c:
            return (await c.get("/system_stats")).json()

    async def queue_info(self) -> dict:
        async with self._client(5) as c:
            return (await c.get("/queue")).json()

    # ------------------------------------------------------------------ inputs
    async def upload(self, path: Path, subfolder: str = "orchestrator") -> str:
        """Upload any input file (image/audio/video). Returns the name to put in LoadImage/LoadAudio."""
        async with self._client(300) as c:
            with open(path, "rb") as f:
                r = await c.post("/upload/image", data={"subfolder": subfolder, "overwrite": "true", "type": "input"},
                                 files={"image": (path.name, f)})
            if r.status_code != 200:
                raise ComfyError(f"upload failed: {r.status_code} {r.text[:200]}")
            j = r.json()
            return f"{j['subfolder']}/{j['name']}" if j.get("subfolder") else j["name"]

    # ------------------------------------------------------------------ execution
    async def relieve_memory(self, min_free_gb: float = 8.0, every_s: float = 15.0) -> bool:
        """ComfyUI keeps offloaded model weights (and pinned buffers) in system RAM. Over a long batch that grew to 54 GB of a 62 GB machine and the kernel killed it (2026-10-11 01:44), which
        lost the whole run. When free RAM is low, ask it to drop its cached models first. Checked at most every `every_s` seconds. True when it asked."""
        now_ = asyncio.get_event_loop().time()
        if now_ - getattr(self, "_ram_checked", -1e9) < every_s:
            return False
        self._ram_checked = now_
        try:
            async with self._client(5) as c:
                s = (await c.get("/system_stats")).json()["system"]
            if s.get("ram_free", 1e18) / 1e9 >= min_free_gb:
                return False
            await self.free(True, True)
            await asyncio.sleep(4)
            return True
        except Exception:  # noqa: BLE001 - a guard must never stop a render
            return False

    async def queue(self, prompt: dict) -> str:
        if self.pause:
            await self.pause.gate()
        await self.relieve_memory()
        async with self._client(60) as c:
            r = await c.post("/prompt", json={"prompt": prompt, "client_id": self.client_id})
            if r.status_code != 200:
                try:
                    j = r.json()
                except Exception:
                    j = {"raw": r.text[:500]}
                raise ComfyError(self._explain_validation(j), j)
            return r.json()["prompt_id"]

    @staticmethod
    def _explain_validation(j: dict) -> str:
        msg = (j.get("error") or {}).get("message") or "prompt rejected"
        bits = []
        for nid, ne in (j.get("node_errors") or {}).items():
            for e in ne.get("errors", []):
                bits.append(f"node {nid} ({ne.get('class_type')}): {e.get('message')} {e.get('details', '')}".strip())
        return msg + (" — " + "; ".join(bits[:6]) if bits else "")

    async def wait(self, prompt_id: str, on_progress: Callable[[dict], None] | None = None, timeout: float = 3600) -> dict:
        """Block until the prompt finishes; returns its history entry. Raises ComfyError on failure."""
        state = {"value": 0, "max": 0, "node": None}
        stop = asyncio.Event()

        async def ws_listener():
            if websockets is None:
                return
            ws_url = self.url.replace("http", "ws", 1) + f"/ws?clientId={self.client_id}"
            try:
                async with websockets.connect(ws_url, max_size=None) as ws:
                    while not stop.is_set():
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=1.0)
                        except asyncio.TimeoutError:
                            continue
                        if isinstance(msg, bytes):
                            continue
                        m = json.loads(msg)
                        d = m.get("data", {})
                        if d.get("prompt_id") not in (None, prompt_id):
                            continue
                        if m["type"] == "progress":
                            state.update(value=d["value"], max=d["max"], node=d.get("node"))
                        elif m["type"] == "executing":
                            state["node"] = d.get("node")
                        if on_progress and m["type"] in ("progress", "executing", "execution_start"):
                            on_progress(dict(state, type=m["type"]))
            except Exception:
                pass  # polling below is authoritative

        task = asyncio.create_task(ws_listener())
        loop = asyncio.get_event_loop()
        end = loop.time() + timeout
        try:
            while loop.time() < end:
                async with self._client(15) as c:
                    r = await c.get(f"/history/{prompt_id}")
                    h = r.json().get(prompt_id) if r.status_code == 200 else None
                if h:
                    st = h.get("status", {})
                    if st.get("status_str") == "error":
                        err = next((m[1] for m in st.get("messages", []) if m[0] == "execution_error"), {})
                        raise ComfyError(f"execution error in node {err.get('node_id')} ({err.get('node_type')}): "
                                         f"{err.get('exception_message', 'unknown')}".strip(), err)
                    if st.get("completed") or h.get("outputs"):
                        return h
                await asyncio.sleep(1.0)
            raise ComfyError("timed out waiting for ComfyUI")
        except asyncio.CancelledError:
            await self.interrupt()
            raise
        finally:
            stop.set()
            task.cancel()

    async def interrupt(self):
        try:
            async with self._client(5) as c:
                await c.post("/interrupt")
        except Exception:
            pass

    async def download(self, item: dict, dest: Path) -> Path:
        params = {"filename": item["filename"], "subfolder": item.get("subfolder", ""), "type": item.get("type", "output")}
        dest.parent.mkdir(parents=True, exist_ok=True)
        async with self._client(600) as c:
            async with c.stream("GET", "/view", params=params) as r:
                if r.status_code != 200:
                    raise ComfyError(f"download failed {r.status_code} for {item}")
                with open(dest, "wb") as f:
                    async for chunk in r.aiter_bytes():
                        f.write(chunk)
        return dest

    @staticmethod
    def pick_output(history: dict, node_id: str | None) -> dict:
        """First file produced by the designated output node (or any output node)."""
        outs = history.get("outputs", {})
        nodes = [node_id] if node_id and node_id in outs else list(outs)
        for n in nodes:
            for key, val in outs[n].items():
                if isinstance(val, list) and val and isinstance(val[0], dict) and "filename" in val[0]:
                    return val[0]
        raise ComfyError("workflow finished but produced no output file")

    # ------------------------------------------------------------------ memory
    async def free(self, unload_models=True, free_memory=True):
        async with self._client(10) as c:
            await c.post("/free", json={"unload_models": unload_models, "free_memory": free_memory})
