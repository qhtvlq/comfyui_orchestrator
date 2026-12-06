"""Pause / Resume: give the GPU back, then pick up exactly where the work was.

How it works
  * Everything that uses the GPU passes a checkpoint first: every ComfyUI render, every Qwen call, every model load, every queued job. While the app is paused a checkpoint simply waits, so the work it belongs to is suspended
    in place (nothing is thrown away: the job, its loop and everything it had worked out are still in memory).
  * Pause does not cut a step in half. The picture being drawn or the answer being written when you press Pause is finished (a few seconds to a few minutes), nothing new starts, and as soon as nothing is using the GPU
    the app unloads Qwen and frees ComfyUI's models. The status line says "Pausing: finishing ..." until then, and "Paused" once the GPU is free.
  * "Stop right now" (offered while it waits) interrupts the step instead: ComfyUI's current picture is dropped and the running job goes back to the queue (it starts again on Resume; pictures and clips already
    saved are on disk). A chat answer being written is never cut: it finishes first.
  * Resume lets the waiting checkpoints go: models are loaded again when they are next needed and the work continues from where it stopped. Countdowns (the 2-minute decision timer) did not run while paused: their
    deadlines are moved by the time you were paused.
  * The paused state is kept in a file, so a restart of the app (or the machine) stays paused until you press Resume."""
from __future__ import annotations

import asyncio
import contextlib
import time
from pathlib import Path
from typing import TYPE_CHECKING

from . import gates

if TYPE_CHECKING:  # pragma: no cover
    from .app import App


class PauseControl:
    def __init__(self, app: "App", flag: Path | None = None):
        self.app = app
        self.flag = flag
        self.paused = bool(flag and flag.exists())
        self.since = time.time() if self.paused else 0.0
        self.settled = False                        # paused AND the models are unloaded (the GPU is free)
        self.llm_inflight = 0
        self.comfy_busy = 0                         # pictures ComfyUI is drawing or has waiting (looked up from its own queue)
        self.atomic_inflight = 0                    # steps that cannot be suspended mid-way (speech, transcription)
        self.requeued_jobs: list[tuple[str, str]] = []
        self.waiting_on: list[str] = []
        self._event = asyncio.Event()
        if not self.paused:
            self._event.set()
        self._settle_task: asyncio.Task | None = None

    # ------------------------------------------------------------------ checkpoints
    async def gate(self) -> None:
        """Wait here while paused."""
        while self.paused:
            await self._event.wait()

    @contextlib.asynccontextmanager
    async def step(self, kind: str = "llm"):
        """One atomic piece of GPU work (a Qwen call, a model load, a speech render): not started while paused, and counted while it runs so Pause knows when the GPU is really free."""
        await self.gate()
        if kind == "llm":
            self.llm_inflight += 1
        else:
            self.atomic_inflight += 1
        try:
            yield
        finally:
            if kind == "llm":
                self.llm_inflight -= 1
            else:
                self.atomic_inflight -= 1

    def busy_steps(self) -> list[str]:
        out = []
        if self.llm_inflight:
            out.append("LLM request is finishing")
        if self.comfy_busy:
            out.append(f"ComfyUI is finishing {self.comfy_busy} picture{'s' if self.comfy_busy != 1 else ''}")
        if self.atomic_inflight:
            out.append("a speech or transcription step is finishing")
        return out

    def state(self) -> str:
        return "running" if not self.paused else ("paused" if self.settled else "pausing")

    def status(self) -> dict:
        return {"state": self.state(), "since": self.since if self.paused else None, "waiting_for": self.busy_steps() if self.paused and not self.settled else []}

    # ------------------------------------------------------------------ pause / resume
    async def pause(self, now: bool = False) -> dict:
        if not self.paused:
            self.paused, self.since, self.settled = True, time.time(), False
            self._event.clear()
            if self.flag:
                self.flag.parent.mkdir(parents=True, exist_ok=True)
                self.flag.write_text(str(self.since))
            self.app.log("PAUSED: finishing current work, then releasing local GPU memory")
            self._emit()
        if now:
            await self.stop_now()
        if self._settle_task is None or self._settle_task.done():
            self._settle_task = asyncio.create_task(self._settle())
        return self.status()

    async def stop_now(self) -> None:
        """Interrupt what is running: ComfyUI's current picture is dropped and the running job goes back to the queue (it starts again on Resume; pictures and clips already saved
        are kept). A chat answer being written is not cut: it finishes first."""
        app = self.app
        busy = app.busy or ""
        if busy.startswith("job:"):
            pid = busy.split(":", 2)[2]
            try:
                jl = gates.JobLog(app.store.get(pid).dir)
                for j in [j for j in jl.load() if j["status"] == "running"]:
                    jl.update(j["id"], status="queued", note="stopped by Pause: starts again when you resume")
                    self.requeued_jobs.append((pid, j["id"]))
            except Exception as e:  # noqa: BLE001
                app.log(f"pause: could not note the running job ({e})", "warn")
            t = app.tasks.get(f"pipeline:{pid}")
            if t and not t.done():
                t.cancel()
        await app.comfy.interrupt()

    async def _settle(self) -> None:
        """Wait until nothing is using the GPU, then give the memory back."""
        app = self.app
        quiet = 0
        while self.paused and not self.settled:
            await asyncio.sleep(0.7)
            try:
                q = await app.comfy.queue_info()
                self.comfy_busy = len(q.get("queue_running") or []) + len(q.get("queue_pending") or [])
            except Exception:  # noqa: BLE001
                self.comfy_busy = 0
            quiet = quiet + 1 if not (self.llm_inflight or self.atomic_inflight or self.comfy_busy) else 0
            self.waiting_on = self.busy_steps()
            if quiet >= 3:
                break
        if not self.paused:
            return
        if getattr(getattr(app, "cfg", None), "llm_provider", "ollama") == "ollama":
            try:
                await app.ollama.unload_all()
            except Exception as e:  # noqa: BLE001
                app.log(f"pause: unloading Ollama models failed ({e})", "warn")
        try:
            await app.comfy.free(True, True)
        except Exception:  # noqa: BLE001
            pass
        app.vram.phase = "idle"
        self.settled = True
        app.log("PAUSED: active work has settled and local GPU memory is free")
        self._emit()

    async def resume(self) -> dict:
        if not self.paused:
            return self.status()
        was = time.time() - self.since
        self.paused, self.settled, self.since = False, False, 0.0
        if self.flag:
            self.flag.unlink(missing_ok=True)
        self._shift_countdowns(was)
        self.app.log(f"RESUMED after {was:.0f} s")
        for pid, jid in self.requeued_jobs:                       # jobs that were stopped right now go back to the queue
            try:
                self.app.jobq.q.put_nowait((pid, jid))
            except Exception as e:  # noqa: BLE001
                self.app.log(f"pause: could not requeue {jid} ({e})", "warn")
        self.requeued_jobs = []
        self._event.set()
        self._emit()
        return self.status()

    def _shift_countdowns(self, seconds: float) -> None:
        """Nothing counted down while paused: the 2-minute decision timers and the question timers start where they were."""
        for s in self.app.store.list():
            try:
                p = self.app.store.get(s["id"])
                changed = False
                for k in ("pending_gate", "pending_question"):
                    d = p.data.get(k)
                    if d and d.get("deadline"):
                        d["deadline"] = float(d["deadline"]) + seconds
                        changed = True
                if changed:
                    p.save()
            except Exception:  # noqa: BLE001
                continue

    def _emit(self) -> None:
        try:
            for pid in list(self.app.buses):
                self.app.bus(pid).emit("pause", state=self.state())
        except Exception:  # noqa: BLE001
            pass
