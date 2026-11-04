"""GPU memory choreography between Ollama (planner / runner) and ComfyUI.

Phases:
  planner : only the big multimodal model is resident          (chat, planning, reviewing)
  comfy   : ComfyUI owns the GPU; optionally a small runner model sits beside it (rendering)
  idle    : nothing of ours is resident
"""
from __future__ import annotations

import asyncio
import shutil
from typing import Callable

from .comfy import Comfy
from .config import Config
from .ollama import Ollama


async def gpu_usage() -> dict | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        p = await asyncio.create_subprocess_exec(
            "nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, _ = await asyncio.wait_for(p.communicate(), 5)
        name, used, total = [x.strip() for x in out.decode().strip().splitlines()[0].split(",")]
        return {"name": name, "used_mb": int(used), "total_mb": int(total)}
    except Exception:
        return None


async def comfy_gpu_mb() -> int | None:
    """GPU memory held by ComfyUI's own process (None when it cannot be told). Measuring it directly matters: "total used minus what Ollama reports" counts Ollama's own working memory as ComfyUI's."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        p = await asyncio.create_subprocess_exec("nvidia-smi", "--query-compute-apps=process_name,used_memory", "--format=csv,noheader,nounits",
                                                 stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, _ = await asyncio.wait_for(p.communicate(), 5)
        total = 0
        for line in out.decode().strip().splitlines():
            name, _, mem = line.rpartition(",")
            if "comfy" in name.lower():
                total += int(mem.strip())
        return total
    except Exception:
        return None


# what Qwen is doing, as the status line says it (the keys are the `why` each caller passes to to_planner)
WHY = {"chat": "answering you", "styles": "planning the style options", "style prompts": "writing the image prompt for each style", "screen": "checking the pictures",
       "choosing the best take": "comparing the takes and picking the best", "reference check": "checking your item is in each picture", "reference prompts": "planning the reference images",
       "reference feedback": "planning the redo of a reference", "reference edit": "planning a reference edit", "storyboard": "drafting the storyboard", "style choice": "choosing a style",
       "style feedback": "reading your style comment", "combine styles": "combining styles", "palette": "describing the chosen style's palette", "style words": "cleaning the style words",
       "prompt adaptation": "adapting prompts to the image model", "routing": "choosing the image model", "review": "reviewing the results", "final review": "reviewing the film",
       "swap check": "checking the references against the pictures", "layout": "planning the layout", "brief": "writing the brief", "spoken form": "preparing the speech text",
       "reconcile storyboard with references": "matching the storyboard to the references", "choosing the repositioned frame": "choosing the repositioned frame", "change request": "working out your change request", "motion plan": "planning the motion for a choreographed shot"}


class VramManager:
    def __init__(self, cfg: Config, ollama: Ollama, comfy: Comfy):
        self.cfg, self.ollama, self.comfy = cfg, ollama, comfy
        self.phase = "idle"
        self.log: Callable[[str], None] = lambda m: None
        self.on_activity: Callable[[str, str], None] = lambda phase, msg: None      # (phase, what is being done): the status line

    async def _comfy_release(self, need_free_gb: float = 0.0):
        """Ask ComfyUI to drop its models and wait until the GPU has actually let go. Re-asks every few seconds (ComfyUI only acts on it between jobs) and waits up to a minute:
        loading the planner while ComfyUI still holds its models leaves Ollama too little room, and it puts most of the model on the CPU instead (several times slower).
        Returns True when enough memory is free (`need_free_gb`, default: ComfyUI holds under 2.5 GB)."""
        before = await gpu_usage()
        if not before:
            await self.comfy.free(True, True)
            return True
        ours = sum(m.get("size_vram", 0) for m in await self.ollama.ps()) / 1048576          # what Ollama holds now (MiB): not ComfyUI's
        for i in range(120):                                                                    # 60 s
            if i % 10 == 0:
                await self.comfy.free(True, True)
            await asyncio.sleep(0.5)
            now = await gpu_usage()
            if not now:
                return True
            free_gb = (now["total_mb"] - now["used_mb"]) / 1024
            direct = await comfy_gpu_mb()
            theirs = direct if direct is not None else max(0.0, now["used_mb"] - ours)
            if theirs < 2500 and (not need_free_gb or free_gb + ours / 1024 >= need_free_gb):
                return True
        held = await comfy_gpu_mb()
        self.log(f"ComfyUI did not release the GPU within 60 s ({(held if held is not None else max(0.0, (await gpu_usage() or {}).get('used_mb', 0) - ours)) / 1024:.1f} GB still held)")
        return False

    async def _load_whole(self, model: str, num_ctx: int, keep_alive: str) -> None:
        """Load a model and make sure it is entirely on the GPU. If Ollama had to leave part of it on the CPU (not enough room at that moment), free everything and load it again once."""
        await self.ollama.load(model, num_ctx, keep_alive)
        for attempt in (1, 2):
            m = next((x for x in await self.ollama.ps() if (x.get("name") or x.get("model")) == model), None)
            if not m or not m.get("size") or m.get("size_vram", 0) >= 0.97 * m["size"]:
                return
            pct = 100 * m.get("size_vram", 0) / m["size"]
            if attempt == 2:
                self.log(f"WARNING: {model} is only {pct:.0f}% on the GPU (the rest runs on the CPU, much slower): something else is holding GPU memory", )
                return
            self.log(f"{model} landed only {pct:.0f}% on the GPU; freeing the GPU and loading it again")
            await self.ollama.unload(model)
            await self.ollama.unload_all(except_models=())
            await self._comfy_release(need_free_gb=m["size"] / 1073741824 + 4)
            await self.ollama.load(model, num_ctx, keep_alive)

    async def _whole_on_gpu(self, model: str) -> bool:
        """Loaded, and (nearly) all of it on the GPU. A copy that Ollama is still holding from a moment when there was little room stays on the CPU until it is unloaded."""
        m = next((x for x in await self.ollama.ps() if (x.get("name") or x.get("model")) == model), None)
        return bool(m) and (not m.get("size") or m.get("size_vram", 0) >= 0.97 * m["size"])

    async def to_planner(self, why: str = ""):
        self.on_activity("planner", "Qwen: " + WHY.get(why, why or "working"))
        if self.phase == "planner" and await self._whole_on_gpu(self.cfg.planner_model):
            return
        self.log(f"VRAM → planner{(' (' + why + ')') if why else ''}: freeing ComfyUI models")
        await self._comfy_release()
        if await self._planner_loaded() and not await self._whole_on_gpu(self.cfg.planner_model):
            self.log(f"{self.cfg.planner_model} is resident but partly on the CPU: unloading it to load it again fully on the GPU")
            await self.ollama.unload(self.cfg.planner_model)
        await self.ollama.unload_all(except_models=(self.cfg.planner_model,))
        if not await self._planner_loaded():
            self.log(f"loading {self.cfg.planner_model}")
            await self._load_whole(self.cfg.planner_model, self.cfg.planner_ctx, self.cfg.planner_keep_alive)
        self.phase = "planner"
        await self._report()

    async def to_llm(self, model: str, num_ctx: int, why: str = "", keep_alive: str | None = None):
        """One text model resident at a time: free ComfyUI, unload every other Ollama model, load this one with the context size we will use."""
        if model == self.cfg.planner_model and num_ctx == self.cfg.planner_ctx:
            return await self.to_planner(why)
        key = f"llm:{model}"
        self.on_activity("planner", f"{model}: " + WHY.get(why, why or "working"))
        if self.phase == key and await self._whole_on_gpu(model):
            return
        self.log(f"VRAM → {model}{(' (' + why + ')') if why else ''}: freeing everything else")
        await self._comfy_release()
        if await self._is_loaded(model) and not await self._whole_on_gpu(model):
            await self.ollama.unload(model)
        await self.ollama.unload_all(except_models=(model,))
        if not await self._is_loaded(model):
            self.log(f"loading {model} (ctx {num_ctx})")
            await self._load_whole(model, num_ctx, keep_alive or self.cfg.planner_keep_alive)
        self.phase = key
        await self._report()

    async def to_comfy(self, with_runner: bool = False):
        """Unload the big model so ComfyUI can use (nearly) the whole GPU."""
        self.on_activity("comfy", "ComfyUI: drawing")
        runner = self.cfg.runner_model if (with_runner and self.cfg.runner_mode != "off" and self.cfg.runner_model) else None
        keep = (runner,) if runner else ()
        if self.phase != "comfy" or runner:
            self.log(f"VRAM → comfy: unloading {self.cfg.planner_model}" + (f", loading runner {runner}" if runner else ""))
        await self.ollama.unload_all(except_models=keep)
        if runner and not await self._is_loaded(runner):
            await self.ollama.load(runner, self.cfg.runner_ctx, "30m")
        self.phase = "comfy"
        await self._report()

    async def to_idle(self):
        await self._comfy_release()
        await self.ollama.unload_all()
        self.phase = "idle"
        await self._report()

    async def _is_loaded(self, model: str) -> bool:
        return any((m.get("name") or m.get("model")) == model for m in await self.ollama.ps())

    async def _planner_loaded(self) -> bool:
        return await self._is_loaded(self.cfg.planner_model)

    async def _report(self):
        g = await gpu_usage()
        loaded = [m.get("name") for m in await self.ollama.ps()]
        self.log(f"VRAM now: {g['used_mb']/1024:.1f}/{g['total_mb']/1024:.0f} GB used; ollama resident: {loaded or 'none'}" if g
                 else f"ollama resident: {loaded or 'none'}")

    async def status(self) -> dict:
        ps = await self.ollama.ps()
        return {
            "phase": self.phase,
            "gpu": await gpu_usage(),
            "ollama_loaded": [{"name": m.get("name"), "size_vram_gb": round(m.get("size_vram", 0) / 1e9, 1), "size_gb": round(m.get("size", 0) / 1e9, 1),
                               "gpu_pct": round(100 * m.get("size_vram", 0) / m["size"]) if m.get("size") else None} for m in ps],
        }
