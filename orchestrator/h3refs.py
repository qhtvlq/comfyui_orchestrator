"""MiniMax H3 straight from reference pictures (ComfyUI's core "MiniMax H3 Reference to Video" node, the ref2va model). The H3 counterpart of ingredients.py.

H3 takes the references as SEPARATE pictures (up to 9), not one composite sheet. The prompt points at them with the node's own tags, <Picture 1> .. <Picture 9>, in the order the pictures are connected, and (following
the user's MiniMax H3 skill sheet) gives every picture ONE job and says what to ignore. The app writes that [REFERENCE USE] block itself from the shot's items; the planner's motion prompt only has to say what happens
(naming the items) and how the camera behaves.

A shot with `continuity = "h3_refs"` has no keyframe. Clips are 24 fps, 5-15 s (the node's trained range is about 124-362 frames) at about 0.6 megapixels, frames on the model's 17k+5 grid."""
from __future__ import annotations

import asyncio
import math
import random
import time
from typing import TYPE_CHECKING

from . import ingredients, media
from .comfy import Comfy
from .store import now, working_prompt

if TYPE_CHECKING:  # pragma: no cover
    from .app import App
    from .pipeline import Pipeline
    from .store import Project

WORKFLOW = "h3_ref2va"
MAX_REFS = 9
MIN_S, MAX_S = 5.0, 15.0
FPS = 24
PIXELS = 0.6e6
NEGATIVES = "No extra people, identity drift, wardrobe swaps, duplicate props, position reversals, subtitles, unmotivated cuts, or unwanted music."


def available(app: "App") -> str | None:
    w = app.workflows.items.get(WORKFLOW)
    if not w:
        return f"the {WORKFLOW} workflow is not installed"
    return ("the MiniMax H3 reference workflow is not usable: " + "; ".join(w.problems[:5])) if w.problems else None


def frames_for(seconds: float) -> int:
    """24 fps, on the model's 17k + 5 frame grid (124 = about 5 s)."""
    n = max(5, round(max(MIN_S, min(MAX_S, float(seconds))) * FPS))
    return n + (5 - (n % 17)) % 17


def size_for(canvas: tuple[int, int]) -> tuple[int, int]:
    """About 0.6 megapixels at the project's aspect, in multiples of 32."""
    cw, ch = canvas
    h = math.sqrt(PIXELS * ch / cw)
    w = h * cw / ch
    return max(256, round(w / 32) * 32), max(256, round(h / 32) * 32)


def panels(p: "Project", shot: dict) -> list[dict]:
    """The pictures, in the order they are connected: characters, then locations, then props."""
    return ingredients.panels(p, shot)[:MAX_REFS]


def _job(it: dict) -> str:
    n = it["name"]
    if it["type"] == "character":
        return f"defines {n}'s face, hair, body and wardrobe only. Ignore its background and pose."
    if it["type"] == "location":
        return f"defines the setting of {n}: its layout, materials, lighting and colours only. Ignore any people in it."
    return f"defines the {n}: its shape, material, colour and markings only. Ignore its background."


def prompt_for(items: list[dict], action: str) -> str:
    """The reference-use block (one job per picture), then the scene, then short negatives, in the order of the MiniMax H3 sheet."""
    use = " ".join(f"<Picture {i}> {_job(it)}" for i, it in enumerate(items, 1))
    return f"[REFERENCE USE]\n{use}\n\n[SCENE]\n{action.strip()}\n\n[NEGATIVES]\n{NEGATIVES}"


def problems(app: "App", p: "Project", shot: dict) -> list[str]:
    out = []
    why = available(app)
    if why:
        out.append(f"{shot['id']}: {why}")
    items = panels(p, shot)
    if not items:
        out.append(f"{shot['id']}: continuity=h3_refs needs at least one character, prop or location with a chosen reference picture (list them in the shot's entities)")
    if len(ingredients.panels(p, shot)) > MAX_REFS:
        out.append(f"{shot['id']}: more than {MAX_REFS} references (MiniMax H3 takes {MAX_REFS}); the extra ones are left out")
    if float(shot.get("duration", 0)) > MAX_S:
        out.append(f"{shot['id']}: {shot.get('duration')}s is longer than a MiniMax H3 clip ({MAX_S:g}s): split the shot")
    return out


def build_graph(wf, items_uploaded: list[str], vals: dict) -> dict:
    """The template graph with one LoadImage per reference wired into the node's ref_images.ref_image_N inputs (N from 0)."""
    g = wf.fill(vals)
    node = g[wf.meta["ref_node"]]["inputs"]
    tmpl = wf.meta["ref_loader_template"]
    for k in [k for k in node if k.startswith("ref_images.")]:
        del node[k]
    g.pop(tmpl, None)
    for i, name in enumerate(items_uploaded):
        nid = f"ref_{i}"
        g[nid] = {"class_type": "LoadImage", "inputs": {"image": name}}
        node[f"ref_images.ref_image_{i}"] = [nid, 0]
    return g


async def generate(pl: "Pipeline", shot: dict) -> None:
    """The video stage of an h3_refs shot. Appends one attempt like any clip, so the critic, retries and the review screens work unchanged."""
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
        action = working_prompt(shot, "video").strip() or shot.get("description") or shot["title"]
        prompt = prompt_for(items, action)
        secs = max(MIN_S, min(MAX_S, float(shot["duration"])))
        uploaded = [await pl._upload(p.abs(it["file"])) for it in items]
        vals = {"prompt": prompt, "width": size[0], "height": size[1], "duration": secs, "seed": random.randint(0, 2**48)}
        last = [0.0]

        def prog(pr):
            if time.time() - last[0] > 0.4:
                last[0] = time.time()
                pl.emit("progress", shot=shot["id"], stage="video", value=pr.get("value", 0), max=pr.get("max", 0))
        dest = p.dir / f"{folder}/video_a{n}.mp4"
        for inner in range(1, 4):
            try:
                g = build_graph(wf, uploaded, vals)
                pid = await app.comfy.queue(g)
                hist = await app.comfy.wait(pid, prog)
                await app.comfy.download(Comfy.pick_output(hist, wf.meta.get("output")), dest)
                break
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                pl.log(f"{shot['id']} H3 reference render failed: {e}", "error")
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
                               "ref_files": [i["file"] for i in items], "ref_labels": [f"<Picture {k}> {i['name']}" for k, i in enumerate(items, 1)], "sent_prompt": prompt, "model_id": None, "loras": None,
                               "resolution": f"{size[0]}x{size[1]}", "style_ref": None, "negative": None, "strategy": None, "t": now(), "render_s": round(time.time() - t0, 1), "review": None, "error": None,
                               "continuity": "h3_refs", "panels": [{"id": i["id"], "name": i["name"], "type": i["type"]} for i in items], "seconds": round(total, 2) if total else None})
        st["selected"] = None
        pl.set_status(shot, "video", "generated")
        pl.emit("attempt", shot=shot["id"], stage="video", n=n)
        return
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        error = str(e)
        pl.log(f"{shot['id']} video (h3_refs) failed: {error}", "error")
    st["attempts"].append({"n": n, "prompt": shot.get("motion_prompt", ""), "workflow": None, "file": None, "thumb": None, "t": now(), "review": None, "error": error, "continuity": "h3_refs"})
    st["selected"] = None
    pl.set_status(shot, "video", "failed")
    pl.emit("attempt", shot=shot["id"], stage="video", n=n)
