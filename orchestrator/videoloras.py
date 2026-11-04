"""Video LoRAs in the planner's toolbox. video_loras.json says what each LoRA is, when it helps and when it does not (that text is what Qwen reads); this module decides which ones are
usable right now and does the work.

  modifier   applied while a clip is generated: the shot says `video_loras: [{lora, strength}]` (planner: update_shot) and its clip is (re)rendered with them (slow motion, cinemagraph, exploded view...)
  v2v        takes a FINISHED clip and makes a changed version of it (the planner's `fix_clip` tool, or the clip's "Fix with a LoRA" button): colourise, deblur, remove compression, remove a
             person, add water, day to night, 2x upscale. The result is a new attempt of the same clip; the original attempt stays and can be selected again
  none       installed but not usable (another LTX version, or not wired in yet): shown on the Models tab with the reason, never offered to Qwen

A LoRA is offered only when its file is installed in ComfyUI, its LTX version matches the video model in use, and a workflow that can run it exists."""
from __future__ import annotations

import asyncio
import json
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from . import media
from .comfy import Comfy
from .store import now

if TYPE_CHECKING:  # pragma: no cover
    from .app import App
    from .store import Project

FILE = Path(__file__).resolve().parent.parent / "video_loras.json"
MAX_MODIFIERS = 2
FIX_WORKFLOW = "ltx25_v2v"

RULES = """Default: use NO LoRA. Reach for one only when the user asks for what it does, or a problem you can see is exactly what it is for. Regenerating (a better keyframe or motion prompt) is the answer to wrong content, anatomy, identity, motion or composition: no LoRA fixes those.
- modifier LoRAs shape a clip while it is rendered: set `video_loras` on the shot with update_shot, e.g. [{{"lora": "slow_motion"}}] (strength optional; the default is the tested one). At most {max_mod} per shot, and never two that contradict. The clip is re-rendered with it. Trigger words are added for you; write the motion prompt as the LoRA's hint says.
- repair LoRAs change a clip that is ALREADY right in every other way: call fix_clip(shot_id, lora, instruction). It makes a new version of the selected clip; the original stays and the user can switch back. One fix at a time, and only after the clip exists. Say in `instruction` exactly what should change.
- When the user gives feedback on a clip, first decide whether it needs a re-render (content/motion) or one of these (look/restoration/effect). Tell the user in one sentence which LoRA you used and why."""


def catalog() -> list[dict]:
    try:
        return json.loads(FILE.read_text())["loras"]
    except Exception:
        return []


def get(lora_id: str) -> dict | None:
    return next((x for x in catalog() if x["id"] == lora_id), None)


def installed(app: "App") -> set[str] | None:
    """The LoRA file names ComfyUI can see (from its node list); None when that is not known yet."""
    oi = getattr(app.comfy, "_object_info", None)
    try:
        return set(oi["LoraLoaderModelOnly"]["input"]["required"]["lora_name"][0]) if oi else None
    except Exception:
        return None


def video_version(app: "App", p: "Project | None", shot: dict | None = None) -> str | None:
    wl = app.workflows
    fam = (shot or {}).get("video_family") or (p.data["settings"].get("video_family") if p else None) or app.cfg.video_family
    vs = {w.meta.get("ltx_version") for w in wl.video_for(fam) if w.meta.get("ltx_version")}
    return next(iter(vs)) if len(vs) == 1 else None


def experimental(app: "App", e: dict, ver: str | None) -> bool:
    """A LoRA made for another LTX version that may be tried on this one: only when the user switched the setting on."""
    return bool(ver and e["ltx"] != ver and ver in e.get("experimental_on", []) and getattr(getattr(app, "cfg", None), "video_lora_experimental", False))


def status(app: "App", p: "Project | None", e: dict, shot: dict | None = None) -> str | None:
    """None when usable, else the reason it is not."""
    if e["route"] == "none":
        return e.get("unavailable_reason") or "not usable"
    if e["route"] == "internal":
        have = installed(app)
        w = app.workflows.items.get("ltx25_control")
        if have is not None and e["file"] not in have:
            return f"the file {e['file']} is not in ComfyUI's loras folder"
        return None if w and not w.problems else "the ltx25_control workflow is not available"
    ver = video_version(app, p, shot)
    if ver and e["ltx"] != ver and not experimental(app, e, ver):
        return f"made for LTX {e['ltx']}; the video model in use is LTX {ver}" + (" (switch on 'Try video LoRAs made for LTX 2.3' in Settings to try it)" if ver in e.get("experimental_on", []) else "")
    if not ver:
        return "the video model in use has no LoRA support"
    have = installed(app)
    if have is not None and e["file"] not in have:
        return f"the file {e['file']} is not in ComfyUI's loras folder"
    if e["route"] == "modifier" and not any(w.meta.get("lora") for w in app.workflows.video_for(shot.get("video_family") if shot else None) or app.workflows.video_for(None)):
        return "no video workflow here can take a LoRA"
    if e["route"] == "v2v" and not (app.workflows.items.get(FIX_WORKFLOW) and not app.workflows.items[FIX_WORKFLOW].problems):
        return f"the {FIX_WORKFLOW} workflow is not available"
    return None


def usable(app: "App", p: "Project | None", route: str | None = None) -> list[dict]:
    return [e for e in catalog() if (route is None or e["route"] == route) and status(app, p, e) is None]


def listing(app: "App", p: "Project | None" = None) -> list[dict]:
    return [{**e, "usable": (r := status(app, p, e)) is None, "why_not": r} for e in catalog()]


def _one(e: dict) -> str:
    s = e["strength"]
    bits = [f"- {e['id']} — {e['name']}" + (" [EXPERIMENTAL: made for LTX 2.3, untested on this video model; use only if the user asks for exactly this look]" if e.get("experimental_on") else "") + f": {e['summary']}",
            "  use when: " + "; ".join(e["use_when"]) if e["use_when"] else "",
            "  do not use when: " + "; ".join(e["avoid_when"]) if e["avoid_when"] else "",
            f"  strength {s['default']} (range {s['min']}-{s['max']})" + (f"; trigger word: {e['trigger']}" if e["trigger"] else ""),
            f"  how to write the prompt: {e['prompt_hint']}" if e["prompt_hint"] else ""]
    return "\n".join(b for b in bits if b)


BUILT_IN = [("ingredients", "continuity=ingredients", "video made straight from the shot's reference pictures, no keyframe (short shots, up to about 6 s)"),
            ("union_control", "continuity=guided", "a long shot of one fluid motion that stays consistent across segments (give guide_prompt)")]


def built_in_text(app: "App", p: "Project") -> str:
    """LoRAs the app drives through a shot setting instead of video_loras: the planner learns what they are for and which setting to use."""
    rows = []
    for lid, setting, what in BUILT_IN:
        e = get(lid)
        if not e:
            continue
        have = installed(app)
        if e["route"] == "internal" and status(app, p, e):
            continue
        if lid == "ingredients" and (have is not None and e["file"] not in have or not (app.workflows.items.get("ltx25_ingredients") and not app.workflows.items["ltx25_ingredients"].problems)):
            continue
        rows.append(f"- {e['name']}: set `{setting}` on the shot (update_shot) for {what}. " + ("; ".join(e["use_when"][:2]) if e["use_when"] else ""))
    return "\n".join(rows)


def catalog_text(app: "App", p: "Project") -> str:
    mods, fixes = usable(app, p, "modifier"), usable(app, p, "v2v")
    built = built_in_text(app, p)
    if not mods and not fixes and not built:
        return ""
    out = ["# Video LoRAs (optional tools)", RULES.format(max_mod=MAX_MODIFIERS)]
    if mods:
        out += ["", "## Modifier LoRAs (set on a shot with update_shot.video_loras)"] + [_one(e) for e in mods]
    if fixes:
        out += ["", "## Repair / effect LoRAs (the fix_clip tool, on a finished clip)"] + [_one(e) for e in fixes]
    if built:
        out += ["", "## LoRAs used through a shot setting (not video_loras)", built]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------- modifier LoRAs on a shot
def normalize(app: "App", p: "Project", shot: dict, raw) -> tuple[list[dict], list[str]]:
    """The planner's `video_loras` -> [{lora, strength}] with problems explained (unknown id, not usable, too many)."""
    out, notes = [], []
    for it in (raw or [])[:8]:
        lid, st = (it.get("lora") or it.get("id") or "", it.get("strength")) if isinstance(it, dict) else (str(it), None)
        e = get(lid)
        if not e:
            notes.append(f"no video LoRA '{lid}' (known: {', '.join(x['id'] for x in usable(app, p, 'modifier')) or 'none usable'})")
            continue
        if e["route"] == "none":
            notes.append(f"{lid} cannot be used: {status(app, p, e, shot)}")
            continue
        if e["route"] != "modifier":
            notes.append(f"{lid} is not a shot LoRA" + (" - use fix_clip on a finished clip" if e["route"] == "v2v" else ""))
            continue
        why = status(app, p, e, shot)
        if why:
            notes.append(f"{lid} cannot be used: {why}")
            continue
        s = e["strength"]
        try:
            val = float(st) if st is not None else s["default"]
        except (TypeError, ValueError):
            val = s["default"]
        out.append({"lora": lid, "strength": round(max(s["min"], min(s["max"], val)), 2)})
    if len(out) > MAX_MODIFIERS:
        notes.append(f"at most {MAX_MODIFIERS} LoRAs per shot; kept the first {MAX_MODIFIERS}")
        out = out[:MAX_MODIFIERS]
    return out, notes


def apply(app: "App", p: "Project", shot: dict, wf, vals: dict, log: Callable = lambda *a, **k: None) -> list[dict]:
    """Put the shot's modifier LoRAs (and their trigger words) into a clip render. Returns what was applied (recorded on the attempt)."""
    want = shot.get("video_loras") or []
    if not want:
        return []
    if not wf.meta.get("lora"):
        log(f"{shot['id']}: {wf.name} cannot take a LoRA; rendering without {', '.join(x['lora'] for x in want)}", "warn")
        return []
    applied, loras, triggers = [], [], []
    for w in want:
        e = get(w["lora"])
        if not e or status(app, p, e, shot):
            continue
        loras.append({"name": e["file"], "strength": float(w.get("strength") or e["strength"]["default"])})
        if e["trigger"] and e["trigger"].lower() not in vals["prompt"].lower():
            triggers.append(e["trigger"])
        applied.append({"lora": e["id"], "strength": loras[-1]["strength"]})
    if loras:
        vals["loras"] = loras
        if triggers:
            vals["prompt"] = ", ".join(triggers) + ", " + vals["prompt"]
    return applied


# ---------------------------------------------------------------------- repair: a finished clip -> a changed version
async def match_length(fixed: Path, original: Path, dest: Path) -> float:
    """The model works in 8n+1 frames, so a repaired clip can come back a few frames short. Hold its last frame to the original length and keep the original audio, so the timing against
    the audio and the neighbouring shots does not change. Returns the seconds added (0 = nothing to do, `fixed` is used as is)."""
    a, b = await media.probe(original), await media.probe(fixed)
    gap = (a.get("duration") or 0) - (b.get("duration") or 0)
    if gap < 0.04:
        return 0.0
    args = ["ffmpeg", "-y", "-v", "error", "-i", str(fixed), "-i", str(original), "-filter_complex", f"[0:v]tpad=stop_mode=clone:stop_duration={gap:.3f}[v]", "-map", "[v]"]
    args += (["-map", "1:a"] if a.get("has_audio") else []) + ["-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p"] + (["-c:a", "copy"] if a.get("has_audio") else []) + ["-t", f"{a['duration']:.3f}", str(dest)]
    rc, _, err = await media._run(*args)
    if rc != 0 or not dest.exists():
        raise RuntimeError(f"could not match the repaired clip to the original length: {err[-200:]}")
    return round(gap, 3)


def fix_prompt(shot: dict, e: dict, instruction: str) -> str:
    scene = (shot.get("motion_prompt") or shot.get("description") or shot.get("title") or "").strip()
    return " ".join(x for x in (scene, (instruction or "").strip()) if x)


async def fix_clip(app: "App", p: "Project", shot_id: str, lora_id: str, instruction: str = "", strength: float | None = None, emit: Callable = lambda *a, **k: None) -> dict:
    shot = p.shot(shot_id)
    if not shot or shot.get("kind") == "image":
        raise ValueError(f"no clip to fix on {shot_id}")
    e = get(lora_id)
    if not e or e["route"] != "v2v":
        raise ValueError(f"'{lora_id}' is not a repair LoRA (usable: {', '.join(x['id'] for x in usable(app, p, 'v2v')) or 'none'})")
    why = status(app, p, e, shot)
    if why:
        raise ValueError(f"{lora_id} cannot be used: {why}")
    src_rel = p.final_file(shot, "video")
    if not src_rel or not p.abs(src_rel).exists():
        raise ValueError(f"{shot_id} has no finished clip to fix yet")
    st = shot["stages"]["video"]
    src_idx = st["selected"] if st["selected"] is not None else len(st["attempts"]) - 1
    wf = app.workflows.items[FIX_WORKFLOW]
    s = e["strength"]
    val = max(s["min"], min(s["max"], float(strength) if strength is not None else s["default"]))
    n = len(st["attempts"]) + 1
    await app.vram.to_comfy()
    up = await app.comfy.upload(p.abs(src_rel), subfolder=f"orchestrator/{p.id}/{shot_id}")
    info = await media.probe(p.abs(src_rel))
    short = min(info.get("width") or 704, info.get("height") or 704)
    prompt = fix_prompt(shot, e, instruction)
    t0 = time.time()
    vals = {"video": up, "prompt": prompt, "negative": "blurry, distorted, warped, ugly", "seed": random.randint(0, 2**48), "lora_name": e["file"], "lora_strength": val, "size": short}
    last = [0.0]

    def prog(pr):
        if time.time() - last[0] > 0.4:
            last[0] = time.time()
            emit("progress", shot=shot_id, stage="video", value=pr.get("value", 0), max=pr.get("max", 0))
    st["status"] = "running"
    p.save()
    emit("shot", shot=shot_id, stage="video", status="running")
    try:
        pid = await app.comfy.queue(wf.fill(vals))
        hist = await app.comfy.wait(pid, prog)
        item = Comfy.pick_output(hist, wf.meta.get("output"))
        rel = f"shots/{shot_id}/video_a{n}_{e['id']}.mp4"
        await app.comfy.download(item, p.dir / rel)
        padded = 0.0
        raw = p.dir / (rel[:-4] + "_raw.mp4")
        (p.dir / rel).replace(raw)
        padded = await match_length(raw, p.abs(src_rel), p.dir / rel)
        if not padded:
            raw.replace(p.dir / rel)
        else:
            raw.unlink(missing_ok=True)
        thumb = await media.make_thumb(p.dir / rel, p.dir / f"shots/{shot_id}/video_a{n}_thumb.jpg")
    except Exception:
        st["status"] = "done" if src_rel else "failed"      # the original clip is untouched and still the selected one
        p.save()
        emit("shot", shot=shot_id, stage="video", status=st["status"])
        raise
    out = await media.probe(p.dir / rel)
    att = {"n": n, "prompt": prompt, "workflow": FIX_WORKFLOW, "seed": vals["seed"], "file": rel, "thumb": f"shots/{shot_id}/video_a{n}_thumb.jpg" if thumb else None, "ref_files": [], "ref_labels": [],
           "sent_prompt": None, "model_id": None, "loras": [{"lora": e["id"], "strength": val}], "resolution": f"{out.get('width')}x{out.get('height')}", "style_ref": None, "negative": None,
           "strategy": None, "t": now(), "render_s": round(time.time() - t0, 1), "review": None, "error": None, "seconds": round(out.get("duration") or 0, 2),
           "fix": {"lora": e["id"], "name": e["name"], "strength": val, "instruction": instruction, "source_attempt": src_idx, "source_file": src_rel, "held_last_frame_s": padded or None}}
    st["attempts"].append(att)
    st["selected"] = len(st["attempts"]) - 1                  # the fixed version is the one in the film; the original attempt can be selected again
    st["status"] = "done"
    st["unresolved"] = False
    p.save()
    emit("attempt", shot=shot_id, stage="video", n=n)
    emit("shot", shot=shot_id, stage="video", status="done")
    return att
