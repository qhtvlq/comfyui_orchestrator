"""Choreographed motion (continuity = "choreographed"): the clip's motion is planned, drawn as a rough control video, and a video model repaints it realistically.

  1. Qwen looks at the shot's keyframe and plans the motion (motiongfx.plan_motion): where each subject is, the path it takes, how it moves (still / walk / run), the camera move.
  2. The app draws that plan as an animatic (motiongfx, style blender_detailed; scripts/blender_control.py): the keyframe's own background with the subject painted out, a lit 3D figure walking over it
     in the colours of the keyframe's person, perspective camera. No GPU.
  3. The engine repaints it, starting from the keyframe:
       ltx  LTX 2.5 + Union Control IC-LoRA (workflow ltx25_control; Canny edges of the animatic steer the structure). The default: fastest and the most faithful to the keyframe.
       h3   MiniMax H3 reference-to-video (workflow h3_motion_ref; the keyframe is <Picture 1>, the animatic is <Video 1>). Slower (about 2x), a looser identity but a freer, natural performance.
     (Wan 2.1 VACE was tried and left out: it copies a detailed control literally instead of repainting it.)

The plan and the animatic are kept on the shot (`motion_plan`) for as long as the keyframe, the motion prompt and the length stay the same, so a critic retry only re-renders the clip. A shot is ONE clip
(2-10 s on LTX, 3-15 s on H3). Measured on the test beach shot: LTX 5 s clip about 90 s, H3 about 210 s, Blender animatic about 1.5 min on the CPU (it does not touch the GPU)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import random
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING

from . import continuity, h3refs, media, motiongfx
from .store import now, working_prompt

if TYPE_CHECKING:  # pragma: no cover
    from .app import App
    from .pipeline import Pipeline
    from .store import Project

MODE = "choreographed"
ENGINES = ("ltx", "h3")
STYLE = "blender_detailed"
WORKFLOWS = {"ltx": "ltx25_control", "h3": "h3_motion_ref"}
TITLES = {"ltx": "LTX 2.5", "h3": "MiniMax H3"}
H3_MIN_S, H3_MAX_S = 3.0, 15.0
LTX_FPS, H3_FPS = 24, 24


def engine(app: "App", shot: dict) -> str:
    e = (shot.get("motion_engine") or getattr(app.cfg, "choreo_engine", "") or "ltx").lower()
    return e if e in ENGINES else "ltx"


def blender_ok() -> bool:
    return Path(motiongfx.BLENDER).exists() or bool(shutil.which("blender"))


def workflow_ok(app: "App", name: str) -> bool:
    w = app.workflows.items.get(name)
    return bool(w and not w.problems)


def clip_limits(app: "App", p: "Project", shot: dict, eng: str) -> tuple[float, float]:
    if eng == "h3":
        return H3_MIN_S, H3_MAX_S
    lo, hi = continuity.limits(app, p, {**shot, "video_family": "ltx25"})
    return lo, hi


def seconds_for(app: "App", p: "Project", shot: dict, eng: str) -> float:
    lo, hi = clip_limits(app, p, shot, eng)
    return max(lo, min(hi, float(shot.get("duration") or 5)))


def frames_for(eng: str, seconds: float) -> int:
    if eng == "h3":                                              # the node's grid: 17k + 5 frames at 24 fps
        n = max(5, round(seconds * H3_FPS))
        return n + (5 - (n % 17)) % 17
    return continuity.frames_for(seconds, LTX_FPS)             # LTX: 8n + 1


def size_for(p: "Project", eng: str) -> tuple[int, int]:
    w, h = p.canvas()
    if eng == "h3":
        return h3refs.size_for((w, h))
    return max(64, w // 64 * 64), max(64, h // 64 * 64)         # the control LoRA needs multiples of 64


def prompt_for(eng: str, action: str) -> str:
    action = action.strip().rstrip(".")
    if eng == "h3":
        return (f"<Picture 1> is the first frame and defines the look, the people and the place. <Video 1> is a rough motion guide: follow its movement and camera exactly, "
                f"but render everything realistically and naturally, not like the guide's crude figure. {action}.")
    return f"{action}. Natural, realistic motion that follows the guide video."


def problems(app: "App", p: "Project", shot: dict) -> list[str]:
    out = []
    eng = engine(app, shot)
    if not blender_ok():
        out.append(f"{shot['id']}: choreographed needs Blender ({motiongfx.BLENDER}); it is not installed")
    if not workflow_ok(app, WORKFLOWS[eng]):
        other = next((e for e in ENGINES if e != eng and workflow_ok(app, WORKFLOWS[e])), None)
        out.append(f"{shot['id']}: the {TITLES[eng]} motion workflow ({WORKFLOWS[eng]}) is not available" + (f"; use motion_engine={other}" if other else ""))
    lo, hi = clip_limits(app, p, shot, eng)
    if float(shot.get("duration", 0)) > hi:
        out.append(f"{shot['id']}: {shot.get('duration')}s is longer than one {TITLES[eng]} clip ({hi:g}s): a choreographed shot is a single clip; split the shot")
    if not (shot.get("motion_prompt") or "").strip():
        out.append(f"{shot['id']}: choreographed needs a motion_prompt that says what moves and how")
    return out


# ---------------------------------------------------------------------- plan + animatic (cached on the shot)
def _key(*parts) -> str:
    return hashlib.sha1("|".join(str(x) for x in parts).encode()).hexdigest()[:16]


async def get_plan(pl: "Pipeline", shot: dict, kf_rel: str, brief: str, secs: float) -> dict:
    """Qwen's motion plan for this keyframe + action + length (or the plan a person put on the shot as motion_plan.manual). Cached."""
    app, p = pl.app, pl.p
    mp = shot.get("motion_plan") or {}
    key = _key(kf_rel, (p.abs(kf_rel).stat().st_mtime_ns if p.abs(kf_rel).exists() else 0), brief, round(secs, 2))
    if mp.get("plan") and (mp.get("manual") or mp.get("key") == key):
        return mp["plan"]
    pl.emit("phase", phase="reviewing", msg=f"Planning the motion for {shot['id']}")
    await app.vram.to_planner("motion plan")
    plan = await motiongfx.plan_motion(app.ollama, app.cfg.planner_model, p.abs(kf_rel), brief, secs, num_ctx=app.cfg.planner_ctx)         # the context the planner is already loaded with: a different one makes Ollama reload the model
    await app.vram.to_comfy()
    shot["motion_plan"] = {"key": key, "plan": plan, "t": now(), "summary": plan["summary"]}
    p.save()
    return plan


async def get_control(pl: "Pipeline", shot: dict, kf_rel: str, plan: dict, eng: str, secs: float, size: tuple[int, int]) -> str:
    """The animatic video for this plan, engine size and length (project-relative path). Cached by content."""
    p = pl.p
    n = frames_for(eng, secs)
    fps = H3_FPS if eng == "h3" else LTX_FPS
    key = _key(json.dumps(plan, sort_keys=True), kf_rel, (p.abs(kf_rel).stat().st_mtime_ns if p.abs(kf_rel).exists() else 0), eng, size, n, STYLE)
    mp = shot.setdefault("motion_plan", {})
    c = mp.get("control") or {}
    if c.get("key") == key and c.get("file") and p.abs(c["file"]).exists():
        return c["file"]
    rel = f"shots/{shot['id']}/choreo/control_{key}.mp4"
    pl.emit("phase", phase="rendering", msg=f"Drawing the motion animatic for {shot['id']} (Blender, CPU)")
    await asyncio.to_thread(motiongfx.render_style, p.abs(kf_rel), plan, STYLE, p.dir / rel, size[0], size[1], fps, n, secs)
    mp["control"] = {"key": key, "file": rel, "engine": eng, "frames": n, "fps": fps, "size": list(size)}
    p.save()
    return rel


# ---------------------------------------------------------------------- the video stage
async def generate(pl: "Pipeline", shot: dict) -> None:
    """The video stage of a choreographed shot. Appends one attempt like any clip, so the critic, retries and the review screens work unchanged."""
    p, app = pl.p, pl.app
    st = shot["stages"]["video"]
    n = len(st["attempts"]) + 1
    pl.set_status(shot, "video", "running")
    folder = f"shots/{shot['id']}"
    error, notes = None, []
    eng = engine(app, shot)
    try:
        t0 = time.time()
        if not blender_ok():
            raise RuntimeError(f"Blender is not installed ({motiongfx.BLENDER})")
        if not workflow_ok(app, WORKFLOWS[eng]):
            alt = next((e for e in ENGINES if e != eng and workflow_ok(app, WORKFLOWS[e])), None)
            if not alt:
                raise RuntimeError("no choreographed-motion workflow is available (ltx25_control / h3_motion_ref)")
            notes.append(f"{TITLES[eng]} is not available: rendered with {TITLES[alt]}")
            pl.log(f"{shot['id']}: {notes[-1]}", "warn")
            eng = alt
        wf = app.workflows.items[WORKFLOWS[eng]]
        kf = p.final_file(shot, "keyframe")
        if not kf:
            raise RuntimeError("the keyframe is not ready")
        secs = seconds_for(app, p, shot, eng)
        action = (shot.get("motion_prompt") or shot.get("description") or shot["title"]).strip()
        plan = await get_plan(pl, shot, kf, action, secs)
        size = size_for(p, eng)
        control = await get_control(pl, shot, kf, plan, eng, secs, size)
        prompt = prompt_for(eng, working_prompt(shot, "video").strip() or action)
        vals = {"control": await pl._upload(p.abs(control)), "image": await pl._upload(p.abs(kf)), "prompt": prompt, "width": size[0], "height": size[1], "seed": random.randint(0, 2**48)}
        if eng == "h3":
            vals["duration"] = secs
        else:
            vals["negative"] = ", ".join(x for x in (wf.meta.get("negative_base", "") or "ugly, blurry, distorted", pl._look_negative(), st.get("negative", "")) if x)
        last = [0.0]

        def prog(pr):
            if time.time() - last[0] > 0.4:
                last[0] = time.time()
                pl.emit("progress", shot=shot["id"], stage="video", value=pr.get("value", 0), max=pr.get("max", 0))
        dest = p.dir / f"{folder}/video_a{n}.mp4"
        await continuity._render_retry(pl, wf, shot, vals, dest, prog, f"{TITLES[eng]} choreographed clip")
        rel = f"{folder}/video_a{n}.mp4"
        thumb = await media.make_thumb(dest, p.dir / f"{folder}/video_a{n}_thumb.jpg")
        total = (await media.probe(dest)).get("duration")
        st["attempts"].append({"n": n, "prompt": prompt, "workflow": wf.name, "seed": vals["seed"], "file": rel, "thumb": f"{folder}/video_a{n}_thumb.jpg" if thumb else None,
                               "ref_files": [], "ref_labels": [], "sent_prompt": prompt, "model_id": None, "loras": None, "resolution": f"{size[0]}x{size[1]}", "style_ref": None,
                               "negative": st.get("negative") or None, "strategy": None, "t": now(), "render_s": round(time.time() - t0, 1), "review": None, "error": None,
                               "continuity": MODE, "engine": eng, "choreo": {"summary": plan.get("summary", ""), "control": control, "plan": plan}, "seconds": round(total, 2) if total else None, "notes": notes})
        st["selected"] = None
        pl.set_status(shot, "video", "generated")
        pl.emit("attempt", shot=shot["id"], stage="video", n=n)
        return
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        error = str(e)
        pl.log(f"{shot['id']} video (choreographed) failed: {error}", "error")
    st["attempts"].append({"n": n, "prompt": shot.get("motion_prompt", ""), "workflow": None, "file": None, "thumb": None, "t": now(), "review": None, "error": error, "continuity": MODE, "engine": eng})
    st["selected"] = None
    pl.set_status(shot, "video", "failed")
    pl.emit("attempt", shot=shot["id"], stage="video", n=n)
