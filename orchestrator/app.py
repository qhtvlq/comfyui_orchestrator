"""Application container: wires clients, stores and agents together; provides the per-project event bus."""
from __future__ import annotations

import asyncio
from collections import deque
from pathlib import Path
from typing import AsyncIterator

from . import config as config_mod
from .comfy import Comfy
from .ollama import Ollama
from .planner import Planner
from .critic import Critic
from .router import Router
from .runner import Runner
from .store import Store, now
from .vram import VramManager
from .workflows import WorkflowLibrary


class Bus:
    """Fan-out of events for one project, with a short replay buffer so a reloaded page can catch up."""

    def __init__(self):
        self.subs: set[asyncio.Queue] = set()
        self.history: deque = deque(maxlen=400)
        self.seq = 0

    def emit(self, type_: str, **data):
        self.seq += 1
        ev = {"id": self.seq, "type": type_, "t": now(), **data}
        self.history.append(ev)
        for q in list(self.subs):
            q.put_nowait(ev)

    async def stream(self, since: int = 0) -> AsyncIterator[dict]:
        q: asyncio.Queue = asyncio.Queue()
        for ev in list(self.history):
            if ev["id"] > since:
                q.put_nowait(ev)
        self.subs.add(q)
        try:
            while True:
                try:
                    yield await asyncio.wait_for(q.get(), 15)
                except asyncio.TimeoutError:
                    yield {"id": 0, "type": "ping"}
        finally:
            self.subs.discard(q)


class App:
    def __init__(self):
        self.cfg = config_mod.load()
        self.ollama = Ollama(self.cfg.ollama_url)
        self.comfy = Comfy(self.cfg.comfy_url)
        self.vram = VramManager(self.cfg, self.ollama, self.comfy)
        self.workflows = WorkflowLibrary(self.cfg.workflows_dir)
        self.store = Store(self.cfg.projects_dir, self.cfg.aspect)
        self.planner = Planner(self)
        self.critic = Critic(self)
        self.runner = Runner(self)
        self.router = Router(self)
        self.registry_report = {"text": "", "new": [], "removed": []}
        self.job: dict | None = None
        self.busy: str | None = None          # "chat:<pid>" | "pipeline:<pid>" | "assemble:<pid>"
        self.tasks: dict[str, asyncio.Task] = {}
        self.buses: dict[str, Bus] = {}
        self.current_pid: str | None = None
        self.activity = {"phase": "idle", "msg": "", "job": "", "since": 0.0}
        self.vram.on_activity = self.set_activity
        self.gate_runner = None               # set by the server: approves a gate and starts the next stage's work (autogate.py)
        self.queue_runner = None              # set by the server: answers the messages left while the GPU was busy (queuedchat.py)
        self.turn_runner = None               # set by the server: runs an automatic chat turn (see autoanswer.py)
        from .stagejobs import JobRunner
        self.jobq = JobRunner(self)
        from . import pause as pause_mod, tts
        self.pause = pause_mod.PauseControl(self, Path(self.cfg.projects_dir).parent / "paused.flag")
        self.ollama.pause = self.comfy.pause = tts.Worker.pause = self.pause

    def bus(self, pid: str) -> Bus:
        return self.buses.setdefault(pid, Bus())

    def log(self, msg: str, level: str = "info"):
        pid = self.current_pid
        print(f"[{level}] {msg}")
        if pid:
            try:
                self.store.get(pid).log(msg, level)
            except KeyError:
                pass
            self.bus(pid).emit("log", msg=msg, level=level)

    def reload_config(self):
        """Apply a changed config.json to the live clients."""
        self.cfg = config_mod.load()
        self.ollama.url = self.cfg.ollama_url.rstrip("/")
        self.comfy.url = self.cfg.comfy_url.rstrip("/")
        self.vram.cfg = self.cfg
        self.store.default_aspect = self.cfg.aspect

    def set_activity(self, phase: str | None = None, msg: str | None = None, job: str | None = None) -> None:
        """What the app is doing right now (shown in the status line). `since` restarts whenever the step changes, so the line can show how long this step has been going."""
        import time as _t
        cur = self.activity
        new = {"phase": phase if phase is not None else cur["phase"], "msg": msg if msg is not None else cur["msg"], "job": job if job is not None else cur["job"], "since": cur["since"]}
        if new["msg"] != cur["msg"] or new["job"] != cur["job"]:
            new["since"] = _t.time()
        self.activity = new
        if self.current_pid:
            try:
                self.bus(self.current_pid).emit("phase", phase=new["phase"], msg=(new["job"] + ": " if new["job"] else "") + new["msg"])
            except Exception:  # noqa: BLE001
                pass

    async def startup(self):
        self.vram.log = self.log
        # anything that was mid-flight when we last stopped goes back to the queue
        for s in self.store.list():
            p = self.store.get(s["id"])
            changed = False
            for shot in p.data["shots"] + p.data.get("entities", []):
                for st in shot["stages"].values():
                    if st["status"] == "running":
                        st["status"] = "pending"
                        changed = True
            if p.data.pop("gate_resumes", None):                # a new session: the timer may retry an interrupted step again
                changed = True
            if p.data.get("phase") == "generating":
                p.data["phase"] = "ready"
                changed = True
            if changed:
                p.save()
        try:  # scan the models folder (headers only) and tell the user what changed
            from . import registry as reg_mod
            reg, rep = await __import__("asyncio").get_event_loop().run_in_executor(None, reg_mod.rescan, self.cfg.models_dir)
            self.registry_report = {"text": reg_mod.summary_report(reg, rep), "new": rep.get("new", []), "removed": rep.get("removed", []), "first_scan": rep.get("first_scan", False)}
            print("[registry]", self.registry_report["text"].replace(chr(10), " | "))
        except Exception as e:
            print(f"[registry] scan failed: {e}")
        self.jobq.start()
        if self.pause.paused:
            print("[pause] the app was paused when it stopped: staying paused until you press Resume")
            await self.pause.pause()
        from . import autoanswer
        if self.turn_runner:
            n_q = autoanswer.rearm_all(self)
            if n_q:
                print(f"[chat] re-armed {n_q} countdown(s) for unanswered questions")
        from . import autogate
        self.tasks["autogate"] = asyncio.create_task(autogate.loop(self))
        from . import queuedchat
        self.tasks["queuedchat"] = asyncio.create_task(queuedchat.loop(self))
        n = self.jobq.resume_all()
        if n:
            print(f"[jobs] resumed {n} interrupted job(s)")
        if await self.comfy.alive():
            try:
                await self.workflows.validate(await self.comfy.object_info())
            except Exception as e:
                print(f"[startup] could not validate workflows: {e}")
