"""Layout-controlled keyframes: put things where the shot says they go.

Text-to-image models read "the raccoon stands at the door" loosely. This strategy decides the placement in code instead:
  1. (planner)  look at the approved LOCATION reference and say where each character stands and how big it is (a layout)
  2. (ComfyUI)  depth map of the location reference + a blob of the right size at that spot  ->  depth ControlNet render (Z-Image Turbo Fun Union)
  3. (ComfyUI)  restyle with the project's look model + LoRAs (img2img) so the look survives -- Flux1-family looks only; other looks keep the control render
  4. the caller (pipeline._swap_and_record) then lets the critic check which characters already match their references and swaps in the exact
     reference character with the edit model, keeping pose, position and scene.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFilter

from . import media
from .comfy import Comfy
from .router import fit_resolution
from .store import Project, working_prompt

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

CN_PATCH = "Z-Image-Turbo-Fun-Controlnet-Union.safetensors"
CN_MODEL_ID = "z_image_turbo_bf16"
DEPTH_CKPT = "depth_anything_v2_vitl.pth"
CN_STRENGTH = 0.85
RESTYLE_DENOISE = 0.55
ASPECT = {"character": 0.55, "prop": 1.0}            # subject width / height, for the blob
LAYOUT_SCHEMA = {"type": "object", "properties": {
    "scene_prompt": {"type": "string", "description": "the whole frame as one natural-language description, positive wording only (say what is there, not what is absent)"},
    "subjects": {"type": "array", "items": {"type": "object", "properties": {
        "entity_id": {"type": "string"},
        "anchor": {"type": "string", "description": "the feature of the location this subject is placed relative to, named as it looks in the image (e.g. 'glass double doors', 'wooden counter on the right'); empty if none"},
        "relation": {"type": "string", "enum": ["at", "in_front_of", "beside_left", "beside_right", "on_top_of", "free"], "description": "how the subject relates to the anchor; free = use cx/feet_y as given"},
        "cx": {"type": "number", "description": "horizontal centre of the subject, 0 = left edge, 1 = right edge"},
        "feet_y": {"type": "number", "description": "vertical position of the subject's feet/base, 0 = top edge, 1 = bottom edge"},
        "height": {"type": "number", "description": "subject height as a fraction of the frame height (wide shot 0.25-0.45, medium 0.55-0.75, close-up 0.85-1.0)"}},
        "required": ["entity_id", "anchor", "relation", "cx", "feet_y", "height"]}}},
    "required": ["scene_prompt", "subjects"]}


async def available(app: "App", p: Project) -> tuple[bool, str]:
    """Is the layout strategy usable here (ControlNet patch, depth model, Z-Image, a look model we can restyle with)?"""
    try:
        oi = await app.comfy.object_info()
    except Exception as e:  # noqa: BLE001
        return False, f"ComfyUI not reachable: {e}"
    names = (((oi.get("ModelPatchLoader") or {}).get("input") or {}).get("required") or {}).get("name", [[]])[0]
    if CN_PATCH not in names:
        return False, f"{CN_PATCH} is not installed in models/model_patches"
    if "QwenImageDiffsynthControlnet" not in oi or "DepthAnythingV2Preprocessor" not in oi:
        return False, "ControlNet / depth nodes missing"
    if not app.router.registry()["models"].get(CN_MODEL_ID, {}).get("ready"):
        return False, "Z-Image Turbo is not installed"
    return True, ""


def location_ref(p: Project, shot: dict) -> dict | None:
    for eid in shot.get("entities", []):
        e = p.entity(eid)
        if e and e["entity_type"] == "location":
            rel = p.entity_image(e)
            if rel:
                return {"id": e["id"], "name": e["name"], "rel": rel}
    return None


def subjects_in(p: Project, shot: dict) -> list[dict]:
    """Characters that may appear in the layout (a crowd of one entity is several entries in the plan)."""
    out = []
    for eid in shot.get("entities", []):
        e = p.entity(eid)
        if e and e["entity_type"] == "character":
            out.append({"id": e["id"], "name": e["name"], "visual": e.get("visual", "")})
    return out[:3]


# ---------------------------------------------------------------- 1. the layout (planner)
def grid_image(p: Project, loc: dict) -> Path:
    """The location reference with a labelled 0.1 grid, so the planner can read coordinates instead of guessing them."""
    src = p.abs(loc["rel"])
    im = Image.open(src).convert("RGB")
    w, h = im.size
    d = ImageDraw.Draw(im, "RGBA")
    for i in range(1, 10):
        f = i / 10
        d.line([(int(f * w), 0), (int(f * w), h)], fill=(255, 255, 0, 110), width=1)
        d.line([(0, int(f * h)), (w, int(f * h))], fill=(255, 255, 0, 110), width=1)
        d.rectangle((int(f * w) - 14, 0, int(f * w) + 14, 14), fill=(0, 0, 0, 170))
        d.text((int(f * w) - 10, 1), f"{f:.1f}", fill=(255, 255, 0, 255))
        d.rectangle((0, int(f * h) - 7, 26, int(f * h) + 7), fill=(0, 0, 0, 170))
        d.text((2, int(f * h) - 6), f"{f:.1f}", fill=(255, 255, 0, 255))
    dest = p.dir / "assets" / "layout" / f"{loc['id']}_{src.stem}_grid.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest)
    return dest


async def plan(app: "App", p: Project, shot: dict) -> dict:
    loc = location_ref(p, shot)
    subs = subjects_in(p, shot)
    cfg = app.cfg
    enc = media.encode_image(grid_image(p, loc), cfg.review_max_side)
    system = ("You lay out one film frame. The image is the approved location with a labelled grid: the labels on the top edge are x (0.0 left to 1.0 right) and on the left edge y (0.0 top to 1.0 bottom), a line every 0.1. "
              "For each character name the location feature it is placed relative to (anchor, named as it looks in the image) and the relation (at / in_front_of / beside_left / beside_right / on_top_of); "
              "the app measures the anchor itself, so cx and feet_y (read from the grid) are only a rough fallback. List a character once per individual: three guards are three entries. "
              "If the shot names a feature the image does not have (e.g. 'a low back door' but the room has glass double doors), use the closest real feature in the image. "
              "Write scene_prompt as one natural description of the finished frame, positive wording only, keeping the location as it appears (same doors, windows, furniture). Answer in JSON.")
    user = (f"Shot: {working_prompt(shot)}\nCharacters to place (entity_id: description): " + "; ".join(f"{s['id']}: {s['name']} - {s['visual'][:160]}" for s in subs)
            + "\nCoordinates are fractions of the frame: x from the left, y from the top. A subject standing on the floor has feet_y on the floor area of the image.")
    m = await app.ollama.chat(cfg.planner_model, [{"role": "system", "content": system}, {"role": "user", "content": user, "images": [enc]}], think=False, fmt=LAYOUT_SCHEMA,
                              options={"num_ctx": cfg.planner_ctx, "temperature": 0.1}, keep_alive=cfg.planner_keep_alive)
    j = json.loads(m["content"])
    ids = {s["id"] for s in subs}
    j["subjects"] = [s for s in j["subjects"] if s["entity_id"] in ids][:6]
    for s in j["subjects"]:
        s["cx"] = min(0.95, max(0.05, float(s["cx"])))
        s["feet_y"] = min(0.98, max(0.3, float(s["feet_y"])))
        s["height"] = min(1.0, max(0.12, float(s["height"])))
    return await snap_all(app, p, shot, j)


# ---------------------------------------------------------------- 2. depth + layout image
def make_layout(depth_png: Path, subjects: list[dict], kinds: dict[str, str], dest: Path, size: tuple[int, int]) -> Path:
    """Depth map of the location with a soft blob at each subject's spot (lighter = nearer; the blob is a little nearer than the floor under it)."""
    w, h = size
    d = Image.open(depth_png).convert("L").resize((w, h))
    for s in subjects:
        bh = int(s["height"] * h)
        bw = int(bh * ASPECT.get(kinds.get(s["entity_id"], "character"), 0.55))
        x0, y1 = int(s["cx"] * w - bw / 2), int(s["feet_y"] * h)
        y0 = y1 - bh
        floor = d.getpixel((min(w - 1, max(0, int(s["cx"] * w))), min(h - 1, y1)))
        m = Image.new("L", (w, h), 0)
        dr = ImageDraw.Draw(m)
        if kinds.get(s["entity_id"], "character") == "character":      # body + head: a figure the model reads as one subject, clearly nearer than what is around it
            hh, hw = int(bh * 0.32), int(bh * 0.3)
            dr.ellipse((x0, y0 + hh - int(bh * 0.05), x0 + bw, y1), fill=255)
            dr.ellipse((x0 + bw // 2 - hw // 2, y0, x0 + bw // 2 + hw // 2, y0 + hh), fill=255)
        else:
            dr.ellipse((x0, y0, x0 + bw, y1), fill=255)
        m = m.filter(ImageFilter.GaussianBlur(max(2, bw // 40)))
        d = Image.composite(Image.new("L", (w, h), min(255, floor + 45)), d, m)
    d.convert("RGB").save(dest)
    return dest


def _depth_graph(img: str) -> dict:
    return {"1": {"class_type": "LoadImage", "inputs": {"image": img}},
            "2": {"class_type": "DepthAnythingV2Preprocessor", "inputs": {"image": ["1", 0], "ckpt_name": DEPTH_CKPT, "resolution": 1024}},
            "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "orch_depth"}}}


def _control_graph(layout_img: str, prompt: str, seed: int, w: int, h: int) -> dict:
    return {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3}},
            "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2", "device": "default"}},
            "4": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["3", 0]}},
            "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
            "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
            "11": {"class_type": "ModelPatchLoader", "inputs": {"name": CN_PATCH}},
            "12": {"class_type": "LoadImage", "inputs": {"image": layout_img}},
            "13": {"class_type": "QwenImageDiffsynthControlnet", "inputs": {"model": ["2", 0], "model_patch": ["11", 0], "vae": ["4", 0], "image": ["12", 0], "strength": CN_STRENGTH}},
            "8": {"class_type": "KSampler", "inputs": {"model": ["13", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "seed": seed, "steps": 8, "cfg": 1.0,
                                                       "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1}},
            "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}},
            "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "orch_layout"}}}


def _restyle_graph(img: str, prompt: str, loras: list[dict], seed: int, settings: dict) -> dict:
    g = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux1-dev.safetensors", "weight_dtype": "default"}},
         "3": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": "clip_l.safetensors", "clip_name2": "t5xxl_fp16.safetensors", "type": "flux", "device": "default"}},
         "4": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
         "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["3", 0]}},
         "11": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["5", 0], "guidance": settings.get("guidance") or 3.5}},
         "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
         "20": {"class_type": "LoadImage", "inputs": {"image": img}},
         "21": {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": ["4", 0]}}}
    prev = ["1", 0]
    for i, l in enumerate(loras):
        g[f"3{i}"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": prev, "lora_name": l["name"], "strength_model": l["strength"]}}
        prev = [f"3{i}", 0]
    g["8"] = {"class_type": "KSampler", "inputs": {"model": prev, "positive": ["11", 0], "negative": ["6", 0], "latent_image": ["21", 0], "seed": seed, "steps": settings.get("steps") or 20,
                                                   "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": RESTYLE_DENOISE}}
    g["9"] = {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}}
    g["10"] = {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "orch_restyle"}}
    return g


async def _run(app: "App", graph: dict, dest: Path, progress=None) -> Path:
    pid = await app.comfy.queue(graph)
    hist = await app.comfy.wait(pid, progress)
    await app.comfy.download(Comfy.pick_output(hist, None), dest)
    return dest


async def depth_of(app: "App", p: Project, loc: dict) -> Path:
    """Depth map of the approved location reference (cached: it only changes if the reference does)."""
    src = p.abs(loc["rel"])
    dest = p.dir / "assets" / "layout" / f"{loc['id']}_{src.stem}_depth.png"
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    name = await app.comfy.upload(src, subfolder=f"orchestrator/{p.id}/layout")
    return await _run(app, _depth_graph(name), dest)


# ---------------------------------------------------------------- 3. render
async def render(app: "App", p: Project, shot: dict, lay: dict, look: dict, entry: dict, n: int, seed: int, styled_prompt: str, progress=None) -> tuple[str, dict]:
    """Control render + (flux1 looks) restyle. Returns (project-relative scene file, details). The ComfyUI phase: call after plan()."""
    loc = location_ref(p, shot)
    w, h = fit_resolution(p.canvas(), "1280x704")
    depth = await depth_of(app, p, loc)
    kinds = {e["id"]: e["entity_type"] for e in p.data.get("entities", [])}
    shot_dir = p.dir / "shots" / shot["id"]
    shot_dir.mkdir(parents=True, exist_ok=True)
    layout_png = make_layout(depth, lay["subjects"], kinds, shot_dir / f"layout_a{n}.png", (w, h))
    lname = await app.comfy.upload(layout_png, subfolder=f"orchestrator/{p.id}/{shot['id']}")
    ctrl = await _run(app, _control_graph(lname, styled_prompt, seed, w, h), shot_dir / f"keyframe_a{n}_ctrl.png", progress)
    detail = {"layout_file": f"shots/{shot['id']}/layout_a{n}.png", "control_file": f"shots/{shot['id']}/keyframe_a{n}_ctrl.png", "restyled": False}
    final = ctrl
    if entry.get("base") == "flux1":
        cname = await app.comfy.upload(ctrl, subfolder=f"orchestrator/{p.id}/{shot['id']}")
        final = await _run(app, _restyle_graph(cname, styled_prompt, app.router.loras_for(look, entry) or [], seed, look.get("settings", {})), shot_dir / f"keyframe_a{n}_base.png", progress)
        detail["restyled"] = True
    else:
        final = shot_dir / f"keyframe_a{n}_base.png"
        final.write_bytes(ctrl.read_bytes())
    return f"shots/{shot['id']}/{final.name}", detail


# ---------------------------------------------------------------- placement relative to measured features
def snap_subject(sub: dict, box1000: list[int] | None, fallback_w: float = 0.12) -> dict:
    """Place a subject relative to a measured feature box (0-1000 coordinates, as the vision model reports them) instead of a guessed coordinate.
    `fallback_w` is the subject's width as a fraction of the frame width, used to keep 'beside' placements clear of the feature."""
    rel = sub.get("relation", "free")
    if not box1000 or rel == "free":
        return sub
    x0, y0, x1, y1 = (v / 1000 for v in box1000)
    cx, base, top = (x0 + x1) / 2, y1, y0
    out = dict(sub)
    if rel == "at":
        out["cx"], out["feet_y"] = cx, min(0.98, base + 0.02)
    elif rel == "in_front_of":
        out["cx"], out["feet_y"] = cx, min(0.98, base + 0.07)
    elif rel == "beside_left":
        out["cx"], out["feet_y"] = x0 - fallback_w * 0.6, base
    elif rel == "beside_right":
        out["cx"], out["feet_y"] = x1 + fallback_w * 0.6, base
    elif rel == "on_top_of":
        out["cx"], out["feet_y"] = cx, top
    out["cx"] = min(0.95, max(0.05, out["cx"]))
    out["feet_y"] = min(0.98, max(0.15, out["feet_y"]))
    out["snapped_to"] = {"anchor": sub.get("anchor"), "box": box1000, "relation": rel}
    return out


async def snap_all(app: "App", p: Project, shot: dict, lay: dict) -> dict:
    """Measure each named anchor on the location image with the vision model's grounding and place the subjects against it."""
    loc = location_ref(p, shot)
    src = p.abs(loc["rel"])
    w, h = Image.open(src).size
    boxes: dict[str, list[int] | None] = {}
    out = []
    for sub in lay["subjects"]:
        anchor = (sub.get("anchor") or "").strip()
        if anchor and sub.get("relation", "free") != "free":
            if anchor not in boxes:
                found = await app.critic.locate(src, anchor)
                boxes[anchor] = max((b["bbox"] for b in found), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)
            fw = sub["height"] * ASPECT["character"] * (h / w)
            sub = snap_subject(sub, boxes[anchor], fw)
        out.append(sub)
    lay["subjects"] = out
    return lay


# ---------------------------------------------------------------- how many of each subject should there be?
async def count_check(app: "App", p: Project, rel: str, lay: dict) -> dict:
    """The layout says how many of each character belong in the frame (one entry per individual). Count them in the render and compare."""
    cfg = app.cfg
    enc = media.encode_image(p.abs(rel), cfg.review_max_side)
    expected: dict[str, int] = {}
    for s in lay["subjects"]:
        expected[s["entity_id"]] = expected.get(s["entity_id"], 0) + 1
    found: dict[str, int] = {}
    for eid, want in expected.items():
        e = p.entity(eid)
        m = await app.ollama.chat(cfg.planner_model, [{"role": "user", "content": (
            f"Count the separate individual {e['name']} ({(e.get('visual') or '')[:140]}) in this image. Count every one, including partly hidden or small ones, "
            "and do not count toys, statues, drawings or reflections as separate ones unless they are clearly a second living one. Answer in JSON."), "images": [enc]}],
            think=False, fmt={"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]},
            options={"num_ctx": cfg.planner_ctx, "temperature": 0.0}, keep_alive=cfg.planner_keep_alive)
        found[eid] = int(json.loads(m["content"]).get("count", -1))
    return {"ok": all(found[k] == v for k, v in expected.items()), "expected": expected, "found": found}


# ---------------------------------------------------------------- is each subject where the layout put it?
PLACE_TOL = 0.10


def placement_errors(boxes1000: list[list[int]], subjects: list[dict]) -> list[dict]:
    """Match found boxes to the planned subjects left-to-right and report how far each landed from its planned spot (fractions of the frame).
    Only meaningful when the counts agree (the count check handles the rest)."""
    boxes = sorted(boxes1000, key=lambda b: b[0] + b[2])
    subs = sorted(subjects, key=lambda s: s["cx"])
    out = []
    for b, sub in zip(boxes, subs):
        cx, base = (b[0] + b[2]) / 2000, b[3] / 1000
        out.append({"entity_id": sub["entity_id"], "dx": round(cx - sub["cx"], 3), "dy": round(base - sub["feet_y"], 3), "ok": abs(cx - sub["cx"]) <= PLACE_TOL and abs(base - sub["feet_y"]) <= PLACE_TOL})
    return out


async def placement_check(app: "App", p: Project, rel: str, lay: dict) -> dict:
    """Locate each planned character in the render with the vision model's grounding and compare with the planned position."""
    src = p.abs(rel)
    errs: list[dict] = []
    for eid in dict.fromkeys(s["entity_id"] for s in lay["subjects"]):
        e = p.entity(eid)
        want = [s for s in lay["subjects"] if s["entity_id"] == eid]
        found = await app.critic.locate(src, f"every {e['name']} ({(e.get('visual') or '')[:100]}) - the whole animal or person")
        errs += placement_errors([f["bbox"] for f in found], want) if len(found) == len(want) else []
    return {"ok": bool(errs) and all(x["ok"] for x in errs) or not errs, "errors": errs}
