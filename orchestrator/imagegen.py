"""Shared image machinery for the approval gates (style samples, reference candidates): render, critic-screen, silently retry.

The user only ever sees candidates that passed the critic's anatomy + technical checks (the critic judges defects, not taste).
Failures are regenerated silently (new seed, the critic's fix merged into the prompt), capped at `max_attempts` per candidate;
a candidate that never passes keeps its best attempt and is flagged `needs_review`.

`ScreenedBatch` takes `render` / `screen` / `revise` callables so the loop can be tested without a GPU.
"""
from __future__ import annotations

import asyncio
import random
import time
from pathlib import Path
from typing import Awaitable, Callable, TYPE_CHECKING

from . import media
from .comfy import Comfy
from .router import fit_resolution, lora_name
from .store import Project, now

if TYPE_CHECKING:  # pragma: no cover
    from .app import App


# ====================================================================== rendering primitives
async def render_t2i(app: "App", p: Project, entry: dict, prompt: str, negative: str, loras: list[dict], settings: dict, seed: int,
                     canvas: tuple[int, int], dest_rel: str, progress=None) -> str:
    """Text-to-image with a registry model entry (workflow, LoRAs, settings from the entry/look). Returns the project-relative file."""
    wf = app.workflows.items[entry["workflows"]["t2i"]]
    w, h = fit_resolution(canvas, entry["defaults"].get("resolution", f"{canvas[0]}x{canvas[1]}"))
    vals: dict = {"prompt": prompt, "width": w, "height": h, "seed": seed}
    if "negative" in wf.meta.get("params", {}):
        vals["negative"] = ", ".join(x for x in (wf.meta.get("negative_base", ""), negative) if x)
    for k in ("steps", "cfg", "guidance", "sampler", "scheduler"):
        v = settings.get(k, entry["defaults"].get(k))
        if v is not None:
            vals[k] = v
    if wf.meta.get("model_param") == "ckpt":
        vals["ckpt"] = entry["path"].split("/", 1)[1]
    ok_loras = [{"name": l["name"], "strength": l["strength"]} for l in loras or [] if l.get("base", entry["base"]) == entry["base"]]
    if ok_loras and wf.meta.get("lora"):
        vals["loras"] = ok_loras
    return await _run_wf(app, p, wf, vals, dest_rel, progress)


async def render_edit(app: "App", p: Project, instruction: str, ref_rels: list[str], seed: int, canvas: tuple[int, int], dest_rel: str, progress=None) -> str:
    """Qwen Image Edit 2511 with 1-3 reference images (image 1 = the picture being edited)."""
    k = max(1, min(3, len(ref_rels)))
    wf = app.workflows.items[f"qwen_edit_2511_{k}"]
    vals: dict = {"prompt": instruction, "width": canvas[0], "height": canvas[1], "seed": seed}
    for i, rel in enumerate(ref_rels[:3], 1):
        vals[f"ref{i}"] = await app.comfy.upload(p.abs(rel), subfolder=f"orchestrator/{p.id}/{Path(rel).parent.name}")
    return await _run_wf(app, p, wf, vals, dest_rel, progress)


async def _run_wf(app: "App", p: Project, wf, vals: dict, dest_rel: str, progress) -> str:
    pid = await app.comfy.queue(wf.fill(vals))
    hist = await app.comfy.wait(pid, progress)
    item = Comfy.pick_output(hist, wf.meta.get("output"))
    rel = str(Path(dest_rel).with_suffix(Path(item["filename"]).suffix or ".png"))
    await app.comfy.download(item, p.dir / rel)
    return rel


# ====================================================================== critic screening (anatomy + technical only)
async def screen_image(app: "App", p: Project, rel: str, description: str, prompt: str) -> dict:
    """Anatomy first (full image + zoomed crops), then technical quality. Returns {pass, critical, minor, fix, issues, checks}."""
    crit = app.critic
    img = p.abs(rel)
    work = img.with_suffix("").parent / "critic" / img.stem
    work.mkdir(parents=True, exist_ok=True)
    ctx = {"shot_description": description, "prompt": prompt, "style": p.data["plan"].get("style") or "(none given)"}
    checks = []
    res = await crit.anatomy_keyframe(img, ctx, work)
    checks.append(res)
    if res["verdict"] == "pass":
        res = await crit._stage_step(checks, "kf_technical", [img], ctx, work)
    failed = res if res["verdict"] == "fail" else None
    s = crit.summarize(checks, failed)
    s.pop("full_checks", None)
    return {"pass": s["verdict"] == "pass", "critical": s["critical"], "minor": s["minor"], "fix": "; ".join(s["fixes"]), "issues": s["issues"], "checks": s["checks"],
            "failed_check": s["failed_check"], "verdict": s["verdict"], "score": s["score"]}


# ====================================================================== the silent retry loop
class ScreenedBatch:
    """Render -> screen -> (silently) regenerate until every candidate has passed or hit the attempt cap.

    A *spec* is a dict the caller owns:  {"id", "prompt", "negative", "attempts": [], "status": None, ...caller fields...}
      render(spec, seed, n)   -> project-relative file            (the GPU work)
      screen(spec, rel)       -> {"pass": bool, "fix": str, "critical": int, "minor": int, "issues": [...]}
      revise(spec, verdict)   -> mutate spec prompt/negative using verdict["fix"]
      on_ready(spec, attempt, flagged)  called as soon as a candidate is settled (so the UI can stream it)
    """

    def __init__(self, app, p, render: Callable, screen: Callable, revise: Callable, on_ready: Callable | None = None, max_attempts: int = 4,
                 vram=None, log: Callable[[str], None] = lambda m: None, on_rendered: Callable | None = None):
        self.app, self.p, self.render, self.screen, self.revise = app, p, render, screen, revise
        self.on_rendered = on_rendered        # on_rendered(spec, attempt): called the moment a picture exists, before it is checked (so the UI can show it as "being checked")
        self.on_ready, self.max, self.vram, self.log = on_ready, max_attempts, vram if vram is not None else getattr(app, "vram", None), log

    async def _phase(self, name: str):
        if self.vram is None:
            return
        if name == "render":
            await self.vram.to_comfy()
        else:
            await self.vram.to_planner("screen")

    async def run(self, specs: list[dict]) -> list[dict]:
        pending = [s for s in specs if s.get("status") not in ("passed", "needs_review")]
        for rnd in range(1, self.max + 1):
            if not pending:
                break
            await self._phase("render")
            fresh = []
            for s in pending:
                n = len(s["attempts"]) + 1
                seed = random.randint(0, 2**48)
                t0 = time.time()
                try:
                    rel = await self.render(s, seed, n)
                    thumb_rel = None
                    try:
                        th = await media.make_thumb(self.p.dir / rel, (self.p.dir / rel).with_name(Path(rel).stem + "_thumb.jpg"))
                        thumb_rel = str(Path(rel).with_name(Path(rel).stem + "_thumb.jpg")) if th else None
                    except Exception:
                        pass
                    att = {"n": n, "seed": seed, "file": rel, "thumb": thumb_rel, "prompt": s["prompt"], "negative": s.get("negative") or None, "render_s": round(time.time() - t0, 1),
                           "t": now(), "review": None, "error": None, **(s.get("attempt_extra") or {})}
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # a failed render counts as an attempt
                    att = {"n": n, "seed": seed, "file": None, "thumb": None, "prompt": s["prompt"], "render_s": round(time.time() - t0, 1), "t": now(), "review": None, "error": str(e)[:300]}
                s["attempts"].append(att)
                fresh.append((s, att))
                if self.on_rendered and att.get("file"):
                    try:
                        r_ = self.on_rendered(s, att)
                        if asyncio.iscoroutine(r_):
                            await r_
                    except Exception:  # noqa: BLE001 - showing it early is a nicety; never fail a render over it
                        pass
            await self._phase("screen")
            pending = []
            for s, att in fresh:
                if att["file"] is None:
                    v = {"pass": False, "fix": "", "critical": 99, "minor": 0, "issues": [att["error"] or "render failed"], "verdict": "fail", "checks": []}
                else:
                    v = await self.screen(s, att["file"])
                att["review"] = {k: v.get(k) for k in ("verdict", "critical", "minor", "issues", "checks", "failed_check", "score")}
                if v["pass"]:
                    s["status"] = "passed"
                    s["best"] = len(s["attempts"]) - 1
                    if self.on_ready:
                        await self._call(s, att, False)
                elif len(s["attempts"]) >= self.max:
                    ok = [(i, a) for i, a in enumerate(s["attempts"]) if a.get("file")]
                    if ok:  # best-of: fewest critical findings (ties: fewest minor); never stalls the run
                        i, best = min(ok, key=lambda ia: ((ia[1].get("review") or {}).get("critical", 99), (ia[1].get("review") or {}).get("minor", 99)))
                        s["best"] = i
                        s["status"] = "needs_review"
                        self.log(f"{s['id']}: no attempt passed after {self.max}; keeping the best, flagged needs_review")
                        if self.on_ready:
                            await self._call(s, best, True)
                    else:
                        s["status"] = "failed"
                else:
                    await self._maybe(self.revise, s, v)
                    pending.append(s)
        for s in pending:  # (defensive) anything still pending after the loop is settled as failed
            s.setdefault("status", "failed")
        return specs

    async def _call(self, s, att, flagged):
        r = self.on_ready(s, att, flagged)
        if asyncio.iscoroutine(r):
            await r

    @staticmethod
    async def _maybe(fn, *a):
        r = fn(*a)
        if asyncio.iscoroutine(r):
            await r
