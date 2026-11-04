"""Longer and seamless shots. A video model makes clips of a limited length (LTX 2-10 s, MiniMax 3-15 s); these let a shot be longer than that, or end on a chosen picture.

A shot's `continuity` is one of:
  single      one clip from the keyframe (the default; what every shot did before)
  extend      a LONGER shot: the clip is made in segments. Segment 1 starts from the keyframe; every next segment starts from the LAST FRAME of the one before, so the motion carries on
              without a cut; the segments are joined into one clip. `segment_prompts` says what happens in each (the shot's motion prompt is used for all of them when missing)
  first_last  ONE clip that starts on the keyframe AND ends on a given picture (a workflow that takes both frames), so the shot arrives exactly where you want. The end picture is
              `end_from`: "next_shot" (the next shot's keyframe, so the shot flows straight into the next one: a match cut), a shot id like "s05", or "generate" (the app edits the keyframe
              by `end_change`, e.g. "the stag has turned to face the camera", keeping everything else)
  h3_refs      NO keyframe, MiniMax H3: the clip is made from the shot's reference pictures as separate <Picture N> references (h3refs.py), 5-15 s
  ingredients  NO keyframe: the clip is made straight from the shot's reference pictures laid out on one reference sheet (Ingredients IC-LoRA; ingredients.py), up to about 6 s
  choreographed ONE clip whose motion is planned by Qwen, drawn as a Blender animatic, and repainted by LTX (default) or MiniMax H3 from the keyframe (choreo.py)
  extend + end_from  the last segment is a first-and-last-frame clip, so a long shot also finishes on the chosen picture

The same Qwen toolbox entry (planner: continuity / segment_prompts / end_from / end_change on a shot) and the same fields are editable on the storyboard. Lip-sync and still shots stay single."""
from __future__ import annotations

import asyncio
import math
import random
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING

from . import media, videoloras
from .comfy import Comfy
from .store import now, working_prompt

if TYPE_CHECKING:  # pragma: no cover
    from .app import App
    from .pipeline import Pipeline
    from .store import Project

MODES = ("single", "extend", "first_last", "guided", "ingredients", "h3_refs", "choreographed")
KEYLESS = ("ingredients", "h3_refs")        # shots made straight from their reference pictures: no keyframe
CONTROL_WORKFLOW = "ltx25_control"
CONTROL_LORA = "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"
MAX_TOTAL_S = 90.0          # a safety limit on a single shot
SEAM_FADE_S = 0.02


def mode(shot: dict) -> str:
    m = shot.get("continuity") or "single"
    if m not in MODES or shot.get("kind") != "video":
        return "single"                                       # lip-sync is driven by its audio segment; stills have no clip
    return m


def keyless(shot: dict) -> bool:
    return mode(shot) in KEYLESS


def sync_keyframe(p: "Project", shot: dict) -> None:
    """An ingredients shot has no keyframe (it counts as done); a shot switched back to another mode gets its keyframe back as something to draw."""
    st = shot["stages"]["keyframe"]
    if keyless(shot):
        if st["status"] != "done":
            st.update(status="done", skipped=mode(shot))
    elif st.get("skipped") in KEYLESS:
        st.pop("skipped", None)
        p.reset_stage(shot, "keyframe")


def end_spec(shot: dict) -> str | None:
    """Where the last frame comes from, when one is wanted: 'next_shot', a shot id, or 'generate'."""
    e = (shot.get("end_from") or "").strip()
    if mode(shot) == "first_last":
        return e or "next_shot"
    if mode(shot) in ("extend", "guided"):
        return e or None
    return None


# ---------------------------------------------------------------------- planning
def segment_plan(total: float, lo: float, hi: float) -> list[float]:
    """Split a shot into the fewest equal segments no longer than `hi` (and not shorter than `lo`)."""
    total = max(lo, min(MAX_TOTAL_S, float(total)))
    n = max(1, math.ceil(total / hi - 1e-9))
    while n > 1 and total / n < lo:
        n -= 1
    return [round(total / n, 2)] * n


def segment_count(app: "App", p: "Project", shot: dict) -> int:
    if mode(shot) not in ("extend", "guided"):
        return 1
    lo, hi = limits(app, p, shot)
    return len(segment_plan(shot["duration"], lo, hi))


def limits(app: "App", p: "Project", shot: dict) -> tuple[float, float]:
    wl = app.workflows
    fam = shot.get("video_family") or p.data["settings"].get("video_family") or app.cfg.video_family
    plain = [w for w in (wl.video_for(fam) or wl.video_for(None)) if not w.lipsync and not w.meta.get("end_image")]
    lims = [w.limits for w in plain if w.limits]
    return (max([x.get("min_seconds", 2) for x in lims] or [2]), min([x.get("max_seconds", 10) for x in lims] or [10]))


def beats(shot: dict, n: int) -> list[str]:
    """One motion prompt per segment: the planner's own (`segment_prompts`) or the shot's motion prompt, told to carry on."""
    given = [str(x).strip() for x in (shot.get("segment_prompts") or []) if str(x).strip()]
    base = (shot.get("motion_prompt") or shot.get("description") or "").strip()
    out = given[:n]
    for i in range(len(out), n):
        out.append(f"The same continuous shot carries on without a cut, from exactly where the previous moment ended. {base}" if i else base)
    return out


def render_count(app: "App", p: "Project", shot: dict) -> int:
    n = segment_count(app, p, shot)
    return n + 1 if mode(shot) == "guided" and n > 1 else n          # a guided shot also renders its one fast guide clip


def dependents(p: "Project", shot: dict) -> list[dict]:
    """Shots whose last frame is THIS shot's keyframe (end_from = this id, or 'next_shot' of the shot before): they must be re-rendered when the keyframe changes."""
    shots = sorted(p.data["shots"], key=lambda s: s.get("order", 0))
    out = []
    for i, s in enumerate(shots):
        e = end_spec(s)
        if not e or s["id"] == shot["id"]:
            continue
        if e == shot["id"] or (e == "next_shot" and i + 1 < len(shots) and shots[i + 1]["id"] == shot["id"]):
            out.append(s)
    return out


def problems(app: "App", p: "Project", shot: dict) -> list[str]:
    """Things the planner should fix: an end picture that cannot exist, a shot too long for a single clip."""
    out = []
    m, e = mode(shot), end_spec(shot)
    if m == "ingredients":
        from . import ingredients
        return ingredients.problems(app, p, shot)
    if m == "h3_refs":
        from . import h3refs
        return h3refs.problems(app, p, shot)
    if m == "choreographed":
        from . import choreo
        return choreo.problems(app, p, shot)
    lo, hi = limits(app, p, shot)
    if m == "single" and shot.get("kind") == "video" and shot["duration"] > hi:
        out.append(f"{shot['id']}: {shot['duration']}s is longer than one clip ({hi:g}s); set continuity=extend to chain clips, or split the shot")
    if m == "guided":
        if shot["duration"] <= hi:
            out.append(f"{shot['id']}: guided is for a shot longer than one clip ({hi:g}s); at {shot['duration']}s use single")
        if not (app.workflows.items.get(CONTROL_WORKFLOW) and not app.workflows.items[CONTROL_WORKFLOW].problems):
            out.append(f"{shot['id']}: the motion-guided workflow ({CONTROL_WORKFLOW}) is not available; use continuity=extend")
    if m in ("extend", "guided") and shot["duration"] > MAX_TOTAL_S:
        out.append(f"{shot['id']}: {shot['duration']}s is over the {MAX_TOTAL_S:g}s limit for one shot")
    if m == "first_last" and not (lo <= shot["duration"] <= hi) and shot["duration"] > hi:
        out.append(f"{shot['id']}: a first_last shot is one clip, so it can be at most {hi:g}s (use continuity=extend with end_from for a longer one)")
    if e == "generate" and not (shot.get("end_change") or "").strip():
        out.append(f"{shot['id']}: end_from=generate needs end_change (what is different in the last frame)")
    if e and e not in ("next_shot", "generate"):
        tgt = p.shot(e)
        if not tgt:
            out.append(f"{shot['id']}: end_from '{e}' is not a shot")
        elif tgt["id"] == shot["id"]:
            out.append(f"{shot['id']}: end_from cannot be the shot itself")
    if e == "next_shot":
        shots = sorted(p.data["shots"], key=lambda s: s.get("order", 0))
        if not shots or shots[-1]["id"] == shot["id"]:
            out.append(f"{shot['id']}: it is the last shot, so there is no next shot to end on (use end_from=generate)")
    if m != "single" and not app.workflows.items.get("ltx25_flf") and e:
        out.append(f"{shot['id']}: no first-and-last-frame workflow is installed")
    return out


# ---------------------------------------------------------------------- frames and files
async def last_frame(video: Path, dest: Path) -> Path:
    """The final frame of a clip as a PNG (this becomes the next segment's first frame)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    rc, _, err = await media._run("ffmpeg", "-y", "-v", "error", "-sseof", "-0.5", "-i", str(video), "-update", "1", "-q:v", "1", str(dest))
    if rc != 0 or not dest.exists():
        raise RuntimeError(f"could not take the last frame of {video.name}: {err[-200:]}")
    return dest


async def stitch(parts: list[Path], dest: Path) -> None:
    """Join the segments into one clip. A segment starts on the frame the one before ended on, so its first frame is dropped; the audio of each is faded a hair at the seam."""
    if len(parts) == 1:
        shutil.copy(parts[0], dest)
        return
    infos = [await media.probe(x) for x in parts]
    fps = infos[0].get("fps") or 24
    audio = all(i.get("has_audio") for i in infos)
    args = ["ffmpeg", "-y", "-v", "error"]
    for x in parts:
        args += ["-i", str(x)]
    chains, ins = [], []
    for i in range(len(parts)):
        v = f"[{i}:v]" + (f"trim=start_frame=1,setpts=PTS-STARTPTS" if i else "setpts=PTS-STARTPTS") + f"[v{i}]"
        chains.append(v)
        ins.append(f"[v{i}]")
        if audio:
            trim = f"atrim=start={1 / fps:.4f},asetpts=PTS-STARTPTS," if i else ""
            fade = f"afade=t=in:d={SEAM_FADE_S}" if i else "anull"
            chains.append(f"[{i}:a]{trim}{fade}[a{i}]")
            ins.append(f"[a{i}]")
    chains.append("".join(ins) + f"concat=n={len(parts)}:v=1:a={1 if audio else 0}" + ("[v][a]" if audio else "[v]"))
    maps = ["-map", "[v]"] + (["-map", "[a]"] if audio else [])
    args += ["-filter_complex", ";".join(chains), *maps, "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p"] + (["-c:a", "aac", "-b:a", "192k"] if audio else []) + [str(dest)]
    rc, _, err = await media._run(*args)
    if rc != 0 or not dest.exists():
        raise RuntimeError(f"could not join the segments: {err[-300:]}")


# ---------------------------------------------------------------------- the end picture
async def end_image(pl: "Pipeline", shot: dict) -> str | None:
    """The picture the clip must end on (project-relative path), or None when this shot has none."""
    p, app = pl.p, pl.app
    spec = end_spec(shot)
    if not spec:
        return None
    if spec != "generate":
        if spec == "next_shot":
            shots = sorted(p.data["shots"], key=lambda s: s.get("order", 0))
            nxt = next((shots[i + 1] for i, s in enumerate(shots[:-1]) if s["id"] == shot["id"]), None)
        else:
            nxt = p.shot(spec)
        if not nxt:
            raise RuntimeError(f"the end picture of {shot['id']} should be the keyframe of {spec}, which does not exist")
        f = p.final_file(nxt, "keyframe")
        if not f or nxt["stages"]["keyframe"]["status"] != "done":
            raise RuntimeError(f"the keyframe of {nxt['id']} (the end picture of {shot['id']}) is not ready yet")
        return f
    # generate: edit this shot's own keyframe by the described change, keep it for as long as neither changes
    kf = p.final_file(shot, "keyframe")
    change = (shot.get("end_change") or "").strip()
    key = f"{kf}|{change}"
    cached = shot.get("end_frame") or {}
    if cached.get("key") == key and cached.get("file") and p.abs(cached["file"]).exists():
        return cached["file"]
    from . import imagegen
    inst = ("Keep the same scene, characters, clothing, art style, lighting, colours and camera framing exactly as they are. Change only this: " + change)
    dest = f"shots/{shot['id']}/end_frame_{int(time.time())}.png"
    canvas = p.canvas()
    rel = await imagegen.render_edit(app, p, inst, [kf], random.randint(0, 2**48), canvas, dest, None)
    shot["end_frame"] = {"key": key, "file": rel, "instruction": change, "t": now()}
    p.save()
    return rel


# ---------------------------------------------------------------------- rendering
def _pick(pl: "Pipeline", shot: dict, need_end: bool):
    cands, extra = pl._pick_candidates(shot, "video", end_image=need_end)
    return cands, extra


async def _render_one(pl: "Pipeline", wf, shot: dict, vals: dict, dest: Path, on_prog) -> None:
    app = pl.app
    graph = wf.fill(vals)
    pid = await app.comfy.queue(graph)
    hist = await app.comfy.wait(pid, on_prog)
    item = Comfy.pick_output(hist, wf.meta.get("output"))
    await app.comfy.download(item, dest)


async def generate(pl: "Pipeline", shot: dict) -> None:
    if mode(shot) == "ingredients":
        from . import ingredients
        return await ingredients.generate(pl, shot)
    if mode(shot) == "h3_refs":
        from . import h3refs
        return await h3refs.generate(pl, shot)
    if mode(shot) == "choreographed":
        from . import choreo
        return await choreo.generate(pl, shot)
    if mode(shot) == "guided":
        return await generate_guided(pl, shot)
    return await generate_plain(pl, shot)


async def generate_plain(pl: "Pipeline", shot: dict) -> None:
    """The video stage of an extend / first_last shot. Appends one attempt (the joined clip) exactly like a plain clip, so the critic and the retries work unchanged."""
    p, app = pl.p, pl.app
    st = shot["stages"]["video"]
    m = mode(shot)
    n = len(st["attempts"]) + 1
    pl.set_status(shot, "video", "running")
    w_px, h_px = p.canvas()
    folder = f"shots/{shot['id']}"
    error, notes = None, []
    try:
        t0 = time.time()
        end_rel = await end_image(pl, shot) if end_spec(shot) else None
        cands, extra = _pick(pl, shot, bool(end_rel))
        if end_rel and not any(w.meta.get("end_image") for w in cands):
            notes.append("no first-and-last-frame workflow is available: the clip does not end on the chosen picture")
            pl.log(f"{shot['id']}: {notes[-1]}", "warn")
            end_rel = None
            cands, extra = _pick(pl, shot, False)
        plain = [w for w in cands if not w.meta.get("end_image")]
        wf_plain = await app.runner.pick_workflow(shot, "video", plain) if plain else None
        wf_end = next((w for w in cands if w.meta.get("end_image")), None) if end_rel else None
        lo, hi = limits(app, p, shot)
        base_prompt = working_prompt(shot, "video").strip() or shot["description"] or shot["title"]
        neg = lambda w: ", ".join(x for x in (w.meta.get("negative_base", ""), pl._look_negative(), st.get("negative", "")) if x) if "negative" in w.meta.get("params", {}) else None
        last = [0.0]

        def prog(pr):
            if time.time() - last[0] > 0.4:
                last[0] = time.time()
                pl.emit("progress", shot=shot["id"], stage="video", value=pr.get("value", 0), max=pr.get("max", 0))

        if m in ("extend", "guided"):
            secs = segment_plan(shot["duration"], lo, hi)
        else:
            secs = [max(lo, min(hi, float(shot["duration"])))] if not wf_end else [max(wf_end.limits.get("min_seconds", lo), min(wf_end.limits.get("max_seconds", hi), float(shot["duration"])))]
        prompts = beats(shot, len(secs))
        if st.get("working_prompt"):
            prompts[0] = st["working_prompt"]                  # the critic's rewrite for this retry replaces the first beat
        elif m == "first_last":
            prompts = [base_prompt]
        parts: list[Path] = []
        applied: list = []
        seg_info = []
        start_rel = p.final_file(shot, "keyframe")
        seed0 = random.randint(0, 2**48)
        for i, (sec, prm) in enumerate(zip(secs, prompts)):
            last_seg = i == len(secs) - 1
            use_end = bool(end_rel) and wf_end is not None and last_seg
            wf = wf_end if use_end else wf_plain
            if wf is None:
                raise RuntimeError("no usable video workflow for this shot")
            if i:
                start_rel = f"{folder}/video_a{n}_seg{i}_last.png"
                await last_frame(parts[-1], p.dir / start_rel)
            vals = {"prompt": prm, "width": w_px, "height": h_px, "seed": (seed0 + i * 7919) % 2**48, "duration": float(sec), "image": await pl._upload(p.abs(start_rel))}
            if use_end:
                vals["end_image"] = await pl._upload(p.abs(end_rel))
            ng = neg(wf)
            if ng is not None:
                vals["negative"] = ng
            applied = videoloras.apply(app, p, shot, wf, vals, pl.log)
            dest = p.dir / f"{folder}/video_a{n}_seg{i + 1}.mp4"
            for inner in range(1, 4):
                try:
                    await _render_one(pl, wf, shot, vals, dest, prog)
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001
                    pl.log(f"{shot['id']} segment {i + 1}/{len(secs)} failed: {e}", "error")
                    d = await app.runner.triage(str(e), inner, (vals["width"], vals["height"]))
                    if d["action"] == "give_up" or inner >= 3:
                        raise
                    vals["seed"] = random.randint(0, 2**48)
                    if d["action"] == "retry_smaller":
                        vals["width"], vals["height"] = max(512, int(vals["width"] * 0.75) // 32 * 32), max(512, int(vals["height"] * 0.75) // 32 * 32)
                        await app.comfy.free(True, True)
                        await asyncio.sleep(3)
            parts.append(dest)
            seg_info.append({"n": i + 1, "file": f"{folder}/video_a{n}_seg{i + 1}.mp4", "seconds": sec, "start_image": start_rel, "end_image": end_rel if use_end else None, "prompt": prm, "workflow": wf.name})
        rel = f"{folder}/video_a{n}.mp4"
        await stitch(parts, p.dir / rel)
        thumb = await media.make_thumb(p.dir / rel, p.dir / f"{folder}/video_a{n}_thumb.jpg")
        total = (await media.probe(p.dir / rel)).get("duration")
        att = {"n": n, "prompt": " | ".join(prompts) if len(prompts) > 1 else prompts[0], "workflow": "+".join(dict.fromkeys(s["workflow"] for s in seg_info)), "seed": seed0, "file": rel,
               "thumb": f"{folder}/video_a{n}_thumb.jpg" if thumb else None, "ref_files": [], "ref_labels": [], "sent_prompt": None, "model_id": None, "loras": None, "resolution": f"{w_px}x{h_px}",
               "style_ref": None, "negative": st.get("negative") or None, "strategy": None, "t": now(), "render_s": round(time.time() - t0, 1), "review": None, "error": None,
               "continuity": m, "loras": applied or None, "segments": seg_info, "end_image": end_rel, "seconds": round(total, 2) if total else None, "notes": notes}
        st["attempts"].append(att)
        st["selected"] = None
        pl.set_status(shot, "video", "generated")
        pl.emit("attempt", shot=shot["id"], stage="video", n=n)
        return
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        error = str(e)
        pl.log(f"{shot['id']} video ({m}) failed: {error}", "error")
    st["attempts"].append({"n": n, "prompt": shot.get("motion_prompt", ""), "workflow": None, "file": None, "thumb": None, "t": now(), "review": None, "error": error, "continuity": m})
    st["selected"] = None
    pl.set_status(shot, "video", "failed")
    pl.emit("attempt", shot=shot["id"], stage="video", n=n)


# ---------------------------------------------------------------------- guided: one fluid motion over a long shot
def guide_plan(total: float, lo: float, hi: float) -> dict:
    """A long shot of one fluid motion (a bird crossing the sky, a ship sailing, a skateboarder): the whole motion arc is rendered ONCE as a single clip (`guide_s`, the longest the model
    makes) with the action sped up by `speed`, then cut into `n` pieces and slowed down again; each piece steers one segment of the final shot."""
    segs = segment_plan(total, lo, hi)
    total = round(sum(segs), 2)
    return {"n": len(segs), "seg_s": segs[0], "total": total, "guide_s": float(hi), "speed": round(total / hi, 2)}


def frames_for(seconds: float, fps: float = 24.0) -> int:
    """The model works in 8n+1 frames."""
    return 8 * max(1, round((seconds * fps - 1) / 8)) + 1


async def retime_parts(guide: Path, n: int, speed: float, seg_s: float, out_dir: Path, stem: str) -> list[Path]:
    """Cut the fast guide clip into n equal pieces and slow each one down by `speed` (frame interpolation fills the new frames), to exactly the frame count of a final segment."""
    info = await media.probe(guide)
    fps = info.get("fps") or 24.0
    piece = (info.get("duration") or 0) / n
    want = frames_for(seg_s, fps)
    out_dir.mkdir(parents=True, exist_ok=True)
    outs = []
    for i in range(n):
        dest = out_dir / f"{stem}_part{i + 1}.mp4"
        base = ["ffmpeg", "-y", "-v", "error", "-ss", f"{i * piece:.4f}", "-t", f"{piece:.4f}", "-i", str(guide), "-an"]
        tail = ["-frames:v", str(want), "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(dest)]
        pad = f"tpad=stop_mode=clone:stop_duration={max(1.0, seg_s)}"
        smooth = f"setpts={speed:.4f}*(PTS-STARTPTS),minterpolate=fps={fps:g}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,{pad}"
        rc, _, err = await media._run(*base, "-vf", smooth, *tail, timeout=1800)
        if rc != 0 or not dest.exists():          # interpolation failed (odd size, memory): plain frame repeat still gives the right pace
            rc, _, err = await media._run(*base, "-vf", f"setpts={speed:.4f}*(PTS-STARTPTS),fps={fps:g},{pad}", *tail, timeout=1800)
        if rc != 0 or not dest.exists():
            raise RuntimeError(f"could not slow down guide piece {i + 1}: {err[-200:]}")
        outs.append(dest)
    return outs


def guide_prompt_for(shot: dict, plan: dict) -> str:
    own = (shot.get("guide_prompt") or "").strip()
    if own:
        return own
    base = (shot.get("motion_prompt") or shot.get("description") or "").strip()
    return base + f" The whole movement, from its start to its end, happens quickly within this one clip, at about {plan['speed']:g}x normal speed, so the entire motion is finished by the last frame."


async def _render_retry(pl: "Pipeline", wf, shot: dict, vals: dict, dest: Path, prog, what: str) -> None:
    app = pl.app
    for inner in range(1, 4):
        try:
            return await _render_one(pl, wf, shot, vals, dest, prog)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            pl.log(f"{shot['id']} {what} failed: {e}", "error")
            d = await app.runner.triage(str(e), inner, (vals.get("width", 0), vals.get("height", 0)))
            if d["action"] == "give_up" or inner >= 3:
                raise
            vals["seed"] = random.randint(0, 2**48)


async def generate_guided(pl: "Pipeline", shot: dict) -> None:
    """The video stage of a guided shot: the whole motion arc as ONE fast clip -> cut in n -> each piece slowed back down -> each piece steers one segment (Union Control LoRA), the first
    segment starting on the keyframe and every next one on the last frame of the one before; the segments are joined. One attempt, like any clip."""
    p, app = pl.p, pl.app
    st = shot["stages"]["video"]
    n = len(st["attempts"]) + 1
    pl.set_status(shot, "video", "running")
    folder = f"shots/{shot['id']}"
    error, notes = None, []
    try:
        t0 = time.time()
        lo, hi = limits(app, p, shot)
        plan = guide_plan(shot["duration"], lo, hi)
        wf_ctl = app.workflows.items.get(CONTROL_WORKFLOW)
        if plan["n"] < 2 or not wf_ctl or wf_ctl.problems:
            notes.append("guided needs a shot longer than one clip and the motion-guided workflow; rendered as a plain chained shot instead")
            pl.log(f"{shot['id']}: {notes[-1]}", "warn")
            return await generate_plain(pl, shot)
        end_rel = await end_image(pl, shot) if end_spec(shot) else None
        cands, _ = _pick(pl, shot, bool(end_rel))
        wf_end = next((w for w in cands if w.meta.get("end_image")), None) if end_rel else None
        plain = [w for w in cands if not w.meta.get("end_image")]
        wf_plain = await app.runner.pick_workflow(shot, "video", plain) if plain else None
        if end_rel and not wf_end:
            notes.append("no first-and-last-frame workflow: the guide does not end on the chosen picture")
            end_rel = None
        if wf_plain is None:
            raise RuntimeError("no usable video workflow for this shot")
        w_px, h_px = p.canvas()
        w_px, h_px = max(64, w_px // 64 * 64), max(64, h_px // 64 * 64)          # the control LoRA needs sizes divisible by 64
        kf = p.final_file(shot, "keyframe")
        prompts = beats(shot, plan["n"])
        if st.get("working_prompt"):
            prompts[0] = st["working_prompt"]
        last = [0.0]

        def prog(pr):
            if time.time() - last[0] > 0.4:
                last[0] = time.time()
                pl.emit("progress", shot=shot["id"], stage="video", value=pr.get("value", 0), max=pr.get("max", 0))

        # 1. the guide: the whole arc in one fast clip (kept for retries while its inputs stay the same)
        key = f"{kf}|{shot.get('guide_prompt') or shot.get('motion_prompt')}|{end_rel}|{plan['total']}"
        g = shot.get("guide") or {}
        if g.get("key") == key and g.get("file") and p.abs(g["file"]).exists():
            guide_rel = g["file"]
        else:
            use_end = bool(end_rel and wf_end)
            wf = wf_end if use_end else wf_plain
            vals = {"prompt": guide_prompt_for(shot, plan), "width": w_px, "height": h_px, "seed": random.randint(0, 2**48), "duration": float(max(wf.limits.get("min_seconds", lo), min(wf.limits.get("max_seconds", hi), plan["guide_s"]))),
                    "image": await pl._upload(p.abs(kf))}
            if use_end:
                vals["end_image"] = await pl._upload(p.abs(end_rel))
            if "negative" in wf.meta.get("params", {}):
                vals["negative"] = ", ".join(x for x in (wf.meta.get("negative_base", ""), pl._look_negative(), st.get("negative", "")) if x)
            guide_rel = f"{folder}/guide_{int(time.time())}.mp4"
            await _render_retry(pl, wf, shot, vals, p.dir / guide_rel, prog, "guide clip")
            shot["guide"] = {"key": key, "file": guide_rel, "speed": plan["speed"], "prompt": vals["prompt"]}
            p.save()
        # 2. cut it in n pieces and slow each down to the pace of the final shot
        parts = await retime_parts(p.abs(guide_rel), plan["n"], plan["speed"], plan["seg_s"], p.dir / folder / "guide", f"a{n}")
        # 3. each piece steers one segment
        outs, seg_info = [], []
        start_rel = kf
        seed0 = random.randint(0, 2**48)
        for i, part in enumerate(parts):
            if i:
                start_rel = f"{folder}/video_a{n}_seg{i}_last.png"
                await last_frame(outs[-1], p.dir / start_rel)
            vals = {"control": await pl._upload(part), "image": await pl._upload(p.abs(start_rel)), "prompt": prompts[i], "width": w_px, "height": h_px, "seed": (seed0 + i * 7919) % 2**48,
                    "negative": ", ".join(x for x in (wf_ctl.meta.get("negative_base", "") or "ugly, blurry, distorted", pl._look_negative(), st.get("negative", "")) if x)}
            dest = p.dir / f"{folder}/video_a{n}_seg{i + 1}.mp4"
            await _render_retry(pl, wf_ctl, shot, vals, dest, prog, f"guided segment {i + 1}/{plan['n']}")
            outs.append(dest)
            seg_info.append({"n": i + 1, "file": f"{folder}/video_a{n}_seg{i + 1}.mp4", "seconds": plan["seg_s"], "start_image": start_rel, "guide_part": str(part.relative_to(p.dir)), "prompt": prompts[i], "workflow": wf_ctl.name})
        rel = f"{folder}/video_a{n}.mp4"
        await stitch(outs, p.dir / rel)
        thumb = await media.make_thumb(p.dir / rel, p.dir / f"{folder}/video_a{n}_thumb.jpg")
        total = (await media.probe(p.dir / rel)).get("duration")
        att = {"n": n, "prompt": " | ".join(prompts), "workflow": f"{wf_plain.name}+{wf_ctl.name}", "seed": seed0, "file": rel, "thumb": f"{folder}/video_a{n}_thumb.jpg" if thumb else None, "ref_files": [], "ref_labels": [],
               "sent_prompt": None, "model_id": None, "loras": None, "resolution": f"{w_px}x{h_px}", "style_ref": None, "negative": st.get("negative") or None, "strategy": None, "t": now(),
               "render_s": round(time.time() - t0, 1), "review": None, "error": None, "continuity": "guided", "segments": seg_info, "end_image": end_rel, "seconds": round(total, 2) if total else None, "notes": notes,
               "guide": {"file": guide_rel, "speed": plan["speed"], "seconds": plan["guide_s"], "parts": [s["guide_part"] for s in seg_info]}}
        st["attempts"].append(att)
        st["selected"] = None
        pl.set_status(shot, "video", "generated")
        pl.emit("attempt", shot=shot["id"], stage="video", n=n)
        return
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        error = str(e)
        pl.log(f"{shot['id']} video (guided) failed: {error}", "error")
    st["attempts"].append({"n": n, "prompt": shot.get("motion_prompt", ""), "workflow": None, "file": None, "thumb": None, "t": now(), "review": None, "error": error, "continuity": "guided"})
    st["selected"] = None
    pl.set_status(shot, "video", "failed")
    pl.emit("attempt", shot=shot["id"], stage="video", n=n)
