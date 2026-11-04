"""Fix a keyframe by letting the pieces MOVE into place. When an image model keeps drawing the wrong arrangement (the raccoon UNDER the table) but some image has every piece in it (a raccoon
and a table), that image is animated for a few seconds with a prompt that moves things where they belong (the raccoon climbs on top of the table and sits), the frames of that clip are looked
at, and the frame where the arrangement is right becomes the keyframe.

  source   which image to animate: the shot's current keyframe (default), an earlier attempt ("attempt:2"), an uploaded image ("img3"/"asset:img3") or another shot's keyframe ("shot:s04")
  motion   what moves and where it ends up (what Qwen writes; the app adds 'static camera, ends still')
  target   the arrangement wanted, to pick the frame by (defaults to the shot's keyframe prompt)

The chosen frame joins the shot's keyframe attempts (selected); the clip and the other candidate frames are kept next to it. The clip made from the old keyframe is marked for re-rendering."""
from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from PIL import Image, ImageOps

from . import media
from .comfy import Comfy
from .store import now

if TYPE_CHECKING:  # pragma: no cover
    from .app import App
    from .store import Project

FRAMES = 7
DEFAULT_SECONDS = 5.0
PICK_SCHEMA = {"type": "object", "properties": {
    "frame": {"type": "integer", "description": "number of the frame that best shows the wanted arrangement"},
    "matches": {"type": "boolean", "description": "true only if that frame really shows the wanted arrangement"},
    "reason": {"type": "string", "description": "one sentence"}}, "required": ["frame", "matches", "reason"]}


def resolve_source(p: "Project", shot: dict, source) -> tuple[str, str]:
    """-> (project-relative image path, a short label). Raises ValueError with a message the planner can act on."""
    s = str(source or "current").strip().lower()
    st = shot["stages"]["keyframe"]
    if s in ("current", "", "keyframe"):
        f = p.final_file(shot, "keyframe")
        label = "the shot's current keyframe"
    elif s.startswith("attempt:") or s.isdigit():
        k = int(s.split(":")[-1])
        a = st["attempts"][k - 1] if 1 <= k <= len(st["attempts"]) else None
        f, label = (a or {}).get("file"), f"keyframe attempt {k}"
    elif s.startswith("shot:"):
        other = p.shot(s.split(":", 1)[1])
        f, label = (p.final_file(other, "keyframe") if other else None), f"the keyframe of {s.split(':', 1)[1]}"
    else:
        asset = p.asset(s.split(":", 1)[-1])
        f, label = (asset.get("file") if asset and asset["kind"] == "image" else None), f"the uploaded image {s.split(':', 1)[-1]}"
    if not f or not p.abs(f).exists():
        raise ValueError(f"no image to animate for '{source or 'current'}' on {shot['id']} (use 'current', 'attempt:N', an uploaded image id, or 'shot:sNN')")
    return f, label


def fit_to_canvas(src: Path, dest: Path, size: tuple[int, int]) -> Path:
    """Centre-crop and resize to the project's canvas, so the clip keeps the project's framing."""
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = ImageOps.fit(im, size, Image.LANCZOS, centering=(0.5, 0.5))
        dest.parent.mkdir(parents=True, exist_ok=True)
        im.save(dest)
    return dest


def clip_workflow(app: "App", p: "Project", shot: dict):
    wl = app.workflows
    fam = shot.get("video_family") or p.data["settings"].get("video_family") or app.cfg.video_family
    ok = [w for w in (wl.video_for(fam) or wl.video_for(None)) if not w.lipsync and not w.meta.get("end_image")]
    if not ok:
        raise ValueError("no usable image-to-video workflow")
    return ok[0]


def move_prompt(motion: str) -> str:
    return (motion.strip().rstrip(".") + ". Locked-off camera, no cuts, no camera movement. The movement finishes well before the end of the clip, and everything then holds still in its final arrangement.")


async def pick_frame(app: "App", frames: list[Path], target: str) -> dict:
    """Qwen looks at the candidate frames and says which one shows the wanted arrangement. Falls back to the last frame when it cannot look."""
    last = {"frame": len(frames), "matches": None, "reason": "picked the last frame (no vision model)"}
    try:
        if not await app.ollama.has_vision(app.cfg.planner_model):
            return last
        await app.vram.to_planner("choosing the repositioned frame")
        enc = [media.encode_image(f, 768) for f in frames]
        prompt = (f"These {len(frames)} frames come from one short clip, in time order (frame 1 is the earliest). Wanted arrangement: \"{target}\".\n"
                  "Choose the frame that shows exactly that arrangement (who or what is where, and what they are doing). Among frames that do, prefer the sharpest one where the subjects have settled (not mid-motion, "
                  "no motion blur, limbs and faces intact). If no frame shows the arrangement, pick the closest one and say matches=false. Answer in JSON.")
        v = await app.critic._call(prompt, enc, PICK_SCHEMA)
        if v and 1 <= int(v.get("frame", 0)) <= len(frames):
            return {"frame": int(v["frame"]), "matches": bool(v.get("matches")), "reason": str(v.get("reason", ""))[:300]}
    except Exception as e:  # noqa: BLE001 - never lose the clip because the picker failed
        app.log(f"reposition: frame choice failed ({e}); using the last frame", "warn")
    return last


async def run(app: "App", p: "Project", shot_id: str, motion: str, source=None, target: str | None = None, seconds: float | None = None, emit: Callable = lambda *a, **k: None) -> dict:
    from . import autogate, continuity
    shot = p.shot(shot_id)
    if not shot or shot.get("kind") == "entity":
        raise ValueError(f"no shot {shot_id}")
    if not (motion or "").strip():
        raise ValueError("say what should move and where it should end up")
    src_rel, label = resolve_source(p, shot, source)
    wf = clip_workflow(app, p, shot)
    lim = wf.limits
    secs = max(lim.get("min_seconds", 2), min(lim.get("max_seconds", 10), float(seconds or DEFAULT_SECONDS)))
    st = shot["stages"]["keyframe"]
    n = len(st["attempts"]) + 1
    folder = f"shots/{shot_id}"
    t0 = time.time()
    w_px, h_px = p.canvas()
    fitted = fit_to_canvas(p.abs(src_rel), p.dir / folder / f"reposition_a{n}_source.png", (w_px, h_px))
    await app.vram.to_comfy()
    vals = {"prompt": move_prompt(motion), "width": w_px, "height": h_px, "duration": float(secs), "image": await app.comfy.upload(fitted, subfolder=f"orchestrator/{p.id}/{shot_id}_repos")}
    if "negative" in wf.meta.get("params", {}):
        vals["negative"] = ", ".join(x for x in (wf.meta.get("negative_base", ""), "camera movement, cut, jump cut, morphing, extra limbs") if x)
    last = [0.0]

    def prog(pr):
        if time.time() - last[0] > 0.4:
            last[0] = time.time()
            emit("progress", shot=shot_id, stage="keyframe", value=pr.get("value", 0), max=pr.get("max", 0))
    emit("shot", shot=shot_id, stage="keyframe", status="running")
    clip_rel = f"{folder}/reposition_a{n}.mp4"
    try:
        pid = await app.comfy.queue(wf.fill(vals))
        hist = await app.comfy.wait(pid, prog)
        await app.comfy.download(Comfy.pick_output(hist, wf.meta.get("output")), p.dir / clip_rel)
        dur = (await media.probe(p.dir / clip_rel)).get("duration") or secs
        times = [dur * (0.4 + 0.6 * i / (FRAMES - 1)) for i in range(FRAMES)]
        times[-1] = max(0.0, dur - 0.05)
        frames: list[Path] = []
        for i, t in enumerate(times):
            dest = p.dir / f"{folder}/reposition_a{n}_f{i + 1}.png"
            rc, _, err = await media._run("ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(p.dir / clip_rel), "-frames:v", "1", str(dest))
            if rc == 0 and dest.exists():
                frames.append(dest)
        if not frames:
            raise RuntimeError("could not take frames from the clip")
    except Exception:
        st["status"] = "done" if p.final_file(shot, "keyframe") else st["status"]
        p.save()
        emit("shot", shot=shot_id, stage="keyframe", status=st["status"])
        raise
    want = (target or "").strip() or shot.get("keyframe_prompt") or shot.get("description") or ""
    choice = await pick_frame(app, frames, want)
    k = choice["frame"] - 1
    rel = f"{folder}/keyframe_a{n}.png"
    shutil.copy(frames[k], p.dir / rel)
    thumb = await media.make_thumb(p.dir / rel, p.dir / f"{folder}/keyframe_a{n}_thumb.jpg")
    att = {"n": n, "prompt": want, "workflow": wf.name, "seed": None, "file": rel, "thumb": f"{folder}/keyframe_a{n}_thumb.jpg" if thumb else None, "ref_files": [], "ref_labels": [], "sent_prompt": None,
           "model_id": None, "loras": None, "resolution": f"{w_px}x{h_px}", "style_ref": None, "negative": None, "strategy": "reposition", "t": now(), "render_s": round(time.time() - t0, 1), "review": None, "error": None,
           "reposition": {"source": src_rel, "source_label": label, "motion": motion.strip(), "target": want, "clip": clip_rel, "seconds": round(dur, 2), "frame": choice["frame"], "frames": len(frames),
                          "matches": choice["matches"], "reason": choice["reason"], "candidates": [f"{folder}/reposition_a{n}_f{i + 1}.png" for i in range(len(frames))]}}
    try:                                                                  # the critic looks at it like any keyframe (vision is already loaded by the frame choice)
        v = await app.critic.review_keyframe(p, shot, att)
        att["review"] = {x: v[x] for x in ("verdict", "score", "issues", "critical", "minor", "failed_check", "fixes", "checks")}
    except Exception as e:  # noqa: BLE001
        app.log(f"reposition: review skipped ({e})", "warn")
    st["attempts"].append(att)
    st["selected"] = len(st["attempts"]) - 1
    st["status"] = "done"
    st["unresolved"] = bool(att["review"] and att["review"]["verdict"] != "pass") or choice["matches"] is False
    v_ = shot["stages"]["video"]
    if v_["status"] in ("done", "generated", "retry"):                    # a clip made from the old keyframe is stale
        v_["status"] = "pending"
        v_["budget_start"] = len(v_["attempts"])
    for d_ in continuity.dependents(p, shot):
        dv = d_["stages"]["video"]
        if dv["status"] in ("done", "generated", "retry"):
            dv["status"] = "pending"
            dv["budget_start"] = len(dv["attempts"])
    p.save()
    emit("attempt", shot=shot_id, stage="keyframe", n=n)
    emit("shot", shot=shot_id, stage="keyframe", status="done")
    ok = choice["matches"]
    autogate.note(app, p, f"🎬 {shot_id}: I moved the pieces into place with a {dur:.0f}-second clip from {label} and took frame {choice['frame']} of {len(frames)} as the new keyframe"
                          + (" (it shows the wanted arrangement)" if ok else " (it is the closest frame, but not exactly the wanted arrangement)" if ok is False else "") + f". {choice['reason']}")
    return att
