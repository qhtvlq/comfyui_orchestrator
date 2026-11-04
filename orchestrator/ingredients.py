"""Video straight from the reference images (LTX Ingredients IC-LoRA): no keyframe.

A shot with `continuity = "ingredients"` is not drawn as a keyframe first. Instead the app lays the chosen reference images of the shot's characters, props and location out on ONE reference sheet
(a black canvas, one clean panel per item, the important ones larger) and the LoRA makes the clip from that sheet and a prompt written in its two-part form:
    Reference sheet: <what each panel shows>.  Generated video: <what happens>.
What the model card says and this follows: the sheet is supplied at the OUTPUT size (so it is made at the clip's size); it was trained at 768x448, 121 frames, 24 fps, so the clip is kept near that
size (the finished film scales it) and to about 5-6 s; no text on the sheet; strength 1.0 to start."""
from __future__ import annotations

import asyncio
import math
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from . import media
from .comfy import Comfy
from .store import now, working_prompt

if TYPE_CHECKING:  # pragma: no cover
    from .app import App
    from .pipeline import Pipeline
    from .store import Project

WORKFLOW = "ltx25_ingredients"
MAX_S = 6.0
FPS = 24
TRAINED_PIXELS = 768 * 448
WEIGHT = {"character": 3.0, "location": 2.4, "prop": 1.3}


def available(app: "App") -> str | None:
    """None when the clip type can be made, else why not."""
    w = app.workflows.items.get(WORKFLOW)
    if not w:
        return f"the {WORKFLOW} workflow is not installed"
    return ("the Ingredients workflow is not usable: " + "; ".join(w.problems[:3])) if w.problems else None


def frames_for(seconds: float) -> int:
    """8n + 1 frames at 24 fps (what the video model needs), at most the trained 121 (about 5 s) plus a little."""
    s = max(2.0, min(MAX_S, float(seconds)))
    return 1 + 8 * max(1, round(s * FPS / 8))


def size_for(canvas: tuple[int, int]) -> tuple[int, int]:
    """About the trained pixel count at the project's aspect ratio, in multiples of 64."""
    cw, ch = canvas
    asp = cw / ch
    h = math.sqrt(TRAINED_PIXELS / asp)
    w = h * asp
    return max(256, round(w / 64) * 64), max(256, round(h / 64) * 64)


def panels(p: "Project", shot: dict) -> list[dict]:
    """The items on the sheet: each of the shot's entities that has a reference picture, important ones first."""
    out = []
    for eid in shot.get("entities", []):
        e = p.entity(eid)
        rel = p.entity_image(e) if e else None
        if e and rel and (p.dir / rel).exists():
            out.append({"id": e["id"], "name": e["name"], "type": e["entity_type"], "file": rel, "visual": (e.get("visual") or "").strip(), "weight": WEIGHT.get(e["entity_type"], 1.3)})
    return sorted(out, key=lambda x: -x["weight"])


def _split(items: list[dict], rect: tuple[int, int, int, int], horizontal: bool, out: list) -> None:
    x, y, w, h = rect
    if len(items) == 1:
        out.append((items[0], rect))
        return
    total, acc, k = sum(i["weight"] for i in items), 0.0, 0
    for k, it in enumerate(items[:-1], 1):             # first part: about half of the weight
        acc += it["weight"]
        if acc >= total / 2:
            break
    a, b = items[:k], items[k:]
    f = sum(i["weight"] for i in a) / total
    if horizontal:
        wa = max(1, round(w * f))
        _split(a, (x, y, wa, h), not horizontal, out)
        _split(b, (x + wa, y, w - wa, h), not horizontal, out)
    else:
        ha = max(1, round(h * f))
        _split(a, (x, y, w, ha), not horizontal, out)
        _split(b, (x, y + ha, w, h - ha), not horizontal, out)


def compose(p: "Project", items: list[dict], size: tuple[int, int], dest: Path, margin: int = 8) -> list[dict]:
    """Lay the pictures out on a black canvas of the clip's size: one panel each, whole picture visible, the more important ones larger. Returns the panels with their rectangles."""
    w, h = size
    canvas = Image.new("RGB", size, (0, 0, 0))
    placed: list = []
    _split(items, (0, 0, w, h), w >= h, placed)
    out = []
    for it, (x, y, rw, rh) in placed:
        im = Image.open(p.dir / it["file"]).convert("RGB")
        bw, bh = max(8, rw - 2 * margin), max(8, rh - 2 * margin)
        k = min(bw / im.width, bh / im.height)
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
        canvas.paste(im, (x + (rw - im.width) // 2, y + (rh - im.height) // 2))
        out.append({**it, "rect": [x, y, rw, rh]})
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    return out


def _where(rect: list[int], size: tuple[int, int]) -> str:
    x, y, w, h = rect
    cx, cy = (x + w / 2) / size[0], (y + h / 2) / size[1]
    return ("top " if cy < 0.4 else "bottom " if cy > 0.6 else "") + ("left" if cx < 0.4 else "right" if cx > 0.6 else "centre") if (cy < 0.4 or cy > 0.6 or cx < 0.4 or cx > 0.6) else "centre"


def _short(text: str, limit: int = 110) -> str:
    """The first sentence of an item's description, cut at a word (never mid-word or on a dangling 'a / and / with')."""
    t = (text or "").strip().split(". ")[0].strip().rstrip(".")
    if len(t) > limit:
        t = t[:limit].rsplit(" ", 1)[0].rstrip(",;:- ")
        while t.split(" ")[-1].lower() in ("a", "an", "the", "and", "with", "of", "in", "on", "to", "her", "his", "pale"):
            t = t.rsplit(" ", 1)[0].rstrip(",;:- ")
    return t


def prompt_for(placed: list[dict], size: tuple[int, int], action: str) -> str:
    """The model's own two-part prompt form."""
    parts = []
    for it in placed:
        look = _short(it["visual"])
        parts.append(f"{_where(it['rect'], size)}: {it['name']} ({it['type']})" + (f", {look}" if look else ""))
    return "Reference sheet: " + "; ".join(parts) + ". Generated video: " + action.strip()


def problems(app: "App", p: "Project", shot: dict) -> list[str]:
    out = []
    why = available(app)
    if why:
        out.append(f"{shot['id']}: {why}")
    if not panels(p, shot):
        out.append(f"{shot['id']}: continuity=ingredients needs at least one character, prop or location with a chosen reference picture (list them in the shot's entities)")
    if shot.get("duration", 0) > MAX_S:
        out.append(f"{shot['id']}: {shot['duration']}s is longer than an Ingredients clip ({MAX_S:g}s, about what it was trained on); use single or extend")
    return out


async def generate(pl: "Pipeline", shot: dict) -> None:
    """The video stage of an ingredients shot. Appends one attempt like any clip, so the critic, the retries and the review screens work unchanged."""
    p, app = pl.p, pl.app
    st = shot["stages"]["video"]
    n = len(st["attempts"]) + 1
    pl.set_status(shot, "video", "running")
    folder = f"shots/{shot['id']}"
    error = None
    try:
        t0 = time.time()
        wf = app.workflows.items.get(WORKFLOW)
        if not wf or wf.problems:
            raise RuntimeError(available(app) or "workflow missing")
        items = panels(p, shot)
        if not items:
            raise RuntimeError("no reference pictures for this shot's characters / props / location: choose its references first")
        size = size_for(p.canvas())
        sheet_rel = f"{folder}/sheet_a{n}.png"
        placed = compose(p, items, size, p.dir / sheet_rel)
        action = working_prompt(shot, "video").strip() or shot.get("description") or shot["title"]
        prompt = prompt_for(placed, size, action)
        secs = max(2.0, min(MAX_S, float(shot["duration"])))
        vals = {"sheet": await pl._upload(p.abs(sheet_rel)), "prompt": prompt, "width": size[0], "height": size[1], "frames": frames_for(secs), "seed": random.randint(0, 2**48)}
        if st.get("negative"):
            vals["negative"] = wf.meta.get("negative_base", "worst quality, inconsistent motion, blurry, jittery, distorted") + ", " + st["negative"]
        last = [0.0]

        def prog(pr):
            if time.time() - last[0] > 0.4:
                last[0] = time.time()
                pl.emit("progress", shot=shot["id"], stage="video", value=pr.get("value", 0), max=pr.get("max", 0))
        dest = p.dir / f"{folder}/video_a{n}.mp4"
        for inner in range(1, 4):
            try:
                pid = await app.comfy.queue(wf.fill(vals))
                hist = await app.comfy.wait(pid, prog)
                await app.comfy.download(Comfy.pick_output(hist, wf.meta.get("output")), dest)
                break
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                pl.log(f"{shot['id']} ingredients render failed: {e}", "error")
                d = await app.runner.triage(str(e), inner, (vals["width"], vals["height"]))
                if d["action"] == "give_up" or inner >= 3:
                    raise
                vals["seed"] = random.randint(0, 2**48)
                await app.comfy.free(True, True)
                await asyncio.sleep(3)
        rel = f"{folder}/video_a{n}.mp4"
        thumb = await media.make_thumb(dest, p.dir / f"{folder}/video_a{n}_thumb.jpg")
        total = (await media.probe(dest)).get("duration")
        st["attempts"].append({"n": n, "prompt": prompt, "workflow": WORKFLOW, "seed": vals["seed"], "file": rel, "thumb": f"{folder}/video_a{n}_thumb.jpg" if thumb else None,
                               "ref_files": [i["file"] for i in items], "ref_labels": [i["name"] for i in items], "sent_prompt": prompt, "model_id": None, "loras": [{"name": "Ingredients IC-LoRA", "strength": vals.get("lora_strength", wf.meta.get("defaults", {}).get("lora_strength", 1.4))}],
                               "resolution": f"{size[0]}x{size[1]}", "style_ref": None, "negative": st.get("negative") or None, "strategy": None, "t": now(), "render_s": round(time.time() - t0, 1),
                               "review": None, "error": None, "continuity": "ingredients", "sheet": sheet_rel, "panels": [{k: v for k, v in i.items() if k in ("id", "name", "type", "rect")} for i in placed],
                               "seconds": round(total, 2) if total else None})
        st["selected"] = None
        pl.set_status(shot, "video", "generated")
        pl.emit("attempt", shot=shot["id"], stage="video", n=n)
        return
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        error = str(e)
        pl.log(f"{shot['id']} video (ingredients) failed: {error}", "error")
    st["attempts"].append({"n": n, "prompt": shot.get("motion_prompt", ""), "workflow": None, "file": None, "thumb": None, "t": now(), "review": None, "error": error, "continuity": "ingredients"})
    st["selected"] = None
    pl.set_status(shot, "video", "failed")
    pl.emit("attempt", shot=shot["id"], stage="video", n=n)
