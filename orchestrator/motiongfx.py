"""Choreographed motion: Qwen plans the motion from a keyframe, the app renders it as a rough control video, a video model repaints it realistically.

A motion plan is plain data (Qwen cannot output video, so it writes the plan and this module draws it):

  {"summary": "...", "subjects": [{"label": "...", "bbox": [x0, y0, x1, y1],           # 0..1 of the frame, at t=0
                                   "track": [{"t": 0, "x": 0, "y": 0, "scale": 1, "rotate": 0}, ...]}],   # x, y = shift as a fraction of the frame width / height
   "camera": [{"t": 0, "zoom": 1, "pan_x": 0, "pan_y": 0}, ...]}                       # t = 0..1 of the clip

Control styles (what the control video looks like):
  plate      the subject cut out of the keyframe, moved along its track over the keyframe's own background (subject area inpainted)
  silhouette the subject as a flat dark shape on a mid-gray background (pure layout / motion, no appearance)
  blender_silhouette  the same flat look, but a real 3D scene (scripts/blender_control.py): a walking mannequin with a leg cycle for a person, an ellipsoid for anything else, a perspective camera
                      that dollies and pans as planned. The subject is placed where its feet are in the keyframe.
  blender_detailed    an animatic: the keyframe's own background (subject painted out) with a lit, coloured 3D figure walking over it. The figure's colours (skin, hair, coat, trousers, shoes) and the coat's
                      hem are sampled from the keyframe's subject, so the control already looks like the finished shot and the video model only has to repaint it, not invent it.
  blender_depth       the same 3D scene as a depth map (near = white, far = black), the control signal LTX's union LoRA and VACE were trained on
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

STYLES = ("plate", "silhouette", "blender_silhouette", "blender_depth", "blender_detailed")
BLENDER_STYLES = {"blender_silhouette": "silhouette", "blender_depth": "depth", "blender_detailed": "detailed"}
BLENDER = shutil.which("blender") or "/snap/bin/blender"   # Blender 5.x (found on PATH, else the snap path); its python (bpy) runs scripts/blender_control.py

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "horizon_y": {"type": "number"},
        "subjects": {"type": "array", "items": {"type": "object", "properties": {
            "label": {"type": "string"},
            "kind": {"type": "string", "enum": ["person", "animal", "vehicle", "object"]},
            "height_m": {"type": "number"},
            "pace": {"type": "string", "enum": ["still", "walk", "run"]},
            "bbox_1000": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
            "track": {"type": "array", "items": {"type": "object", "properties": {
                "t": {"type": "number"}, "x": {"type": "number"}, "y": {"type": "number"}, "scale": {"type": "number"}, "rotate": {"type": "number"}},
                "required": ["t", "x", "y", "scale", "rotate"]}, "minItems": 2}},
            "required": ["label", "bbox_1000", "track"]}, "minItems": 1},
        "camera": {"type": "array", "items": {"type": "object", "properties": {
            "t": {"type": "number"}, "zoom": {"type": "number"}, "pan_x": {"type": "number"}, "pan_y": {"type": "number"}},
            "required": ["t", "zoom", "pan_x", "pan_y"]}, "minItems": 2},
    },
    "required": ["summary", "horizon_y", "subjects", "camera"],
}

PLAN_PROMPT = """You are planning the MOTION of a short video clip that starts on the attached picture (the keyframe).
Clip length: {seconds:g} seconds. Requested action: {brief}

Do not draw anything: describe the motion as data.
- subjects: the 1-3 things that move. For each: a short label and bbox_1000 = [x0, y0, x1, y1], the subject's bounding box in the picture on a 0-1000 scale (x to the right, y downward, tight around the whole subject).
  track = keyframes of the motion, t from 0 to 1 over the clip (first t=0, last t=1, 2-6 keyframes, smooth). Each keyframe is where the subject IS relative to its starting place:
  x, y = shift as a fraction of the picture's width / height (x=+0.2 is one fifth of the width to the right; keep the subject inside the picture), scale = size factor (1 = same, 1.3 = closer to camera),
  rotate = degrees clockwise (small, usually 0). The t=0 keyframe is always x=0, y=0, scale=1, rotate=0.
  pace = how its body moves: still (standing / not stepping), walk or run (a person or animal stepping; this drives the leg cycle, whatever the track says).
  kind = person, animal, vehicle or object; height_m = its real height in metres (a standing adult is about 1.7, a car 1.5, a horse 1.6).
- horizon_y: where the horizon (the eye-level line) is in the picture, 0 = top edge, 1 = bottom edge (for a picture taken from standing height it is usually 0.3-0.5; if no horizon is visible, estimate where it would be).
- camera: keyframes t 0..1 of zoom (1 = as is, 1.15 = pushed in), pan_x, pan_y (fraction of the width / height, usually 0). A locked-off camera is zoom 1, pan 0 at both ends.
- summary: one sentence describing the motion in plain words.
Only move what the action asks for. Realistic speeds: a person walks about 1.4 m/s, so in a medium-wide picture they cross it in 3-5 seconds. If the subject fills much of the picture's height, keep it roughly in frame by panning the camera with it
(camera pan_x moves the same way as the subject, e.g. pan_x=+0.3 for a subject walking right) instead of letting it walk out of the picture."""


# ---------------------------------------------------------------------------------------------- planning
async def plan_motion(ollama, model: str, keyframe: Path, brief: str, seconds: float, num_ctx: int = 16384) -> dict:
    """Ask Qwen (vision) for a motion plan. Returns a normalized plan (see normalize_plan)."""
    import base64
    img = base64.b64encode(Path(keyframe).read_bytes()).decode()
    msg = {"role": "user", "content": PLAN_PROMPT.format(seconds=seconds, brief=brief), "images": [img]}
    last = None
    for _ in range(3):
        m = await ollama.chat(model, [msg], think=False, fmt=PLAN_SCHEMA, options={"num_ctx": num_ctx, "temperature": 0.2}, keep_alive="5m")
        try:
            return normalize_plan(json.loads(re.search(r"\{.*\}", m.get("content", ""), re.S).group(0)))
        except Exception as e:  # noqa: BLE001 - retry on any malformed answer
            last = e
    raise RuntimeError(f"Qwen did not return a usable motion plan: {last}")


def normalize_plan(raw: dict) -> dict:
    """Clamp and complete a plan (from Qwen or from a person): bboxes to 0..1, tracks sorted and anchored at t=0 and t=1, camera defaults."""
    subs = []
    zmax = max([float(k.get("zoom", 1)) for k in raw.get("camera", [])] + [1.0])           # a push-in moves a subject away from the centre
    for s in raw.get("subjects", []):
        bb = s.get("bbox") or [v / 1000.0 for v in s.get("bbox_1000", [0, 0, 1000, 1000])]
        x0, y0, x1, y1 = [min(1.0, max(0.0, float(v))) for v in bb]
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        if x1 - x0 < 0.02 or y1 - y0 < 0.02:
            continue
        tr = sorted(({"t": min(1.0, max(0.0, float(k.get("t", 0)))), "x": float(k.get("x", 0)), "y": float(k.get("y", 0)), "scale": max(0.2, float(k.get("scale", 1))),
                      "rotate": float(k.get("rotate", 0))} for k in s.get("track", [])), key=lambda k: k["t"])
        if not tr or tr[0]["t"] > 0:
            tr.insert(0, {"t": 0.0, "x": 0.0, "y": 0.0, "scale": 1.0, "rotate": 0.0})
        if tr[-1]["t"] < 1:
            tr.append(dict(tr[-1], t=1.0))
        kind = s.get("kind") if s.get("kind") in ("person", "animal", "vehicle", "object") else "person"
        try:
            hm = float(s.get("height_m") or 0)
        except (TypeError, ValueError):
            hm = 0.0
        if not 0.1 <= hm <= 30:
            hm = 1.75 if kind == "person" else 1.5
        pace = s.get("pace") if s.get("pace") in ("still", "walk", "run") else "auto"
        for k in tr:                                                   # keep the subject in the picture (a plan that walks it out of shot leaves nothing to repaint)
            hi_x = 0.5 + (0.95 - 0.5) / zmax - x1 if x1 < 0.5 + 0.45 / zmax else k["x"]         # right edge stays inside 0.95 even after the zoom
            lo_x = -(0.5 + (0.5 - 0.05) / zmax - (1 - x0)) if x0 > 0.5 - 0.45 / zmax else k["x"]
            k["x"] = min(max(k["x"], lo_x), hi_x)
            k["y"] = min(max(k["y"], 0.02 - y0 if y0 > 0.02 else k["y"]), 0.98 - y1 if y1 < 0.98 else k["y"])
        subs.append({"label": str(s.get("label", "subject")), "kind": kind, "height_m": hm, "pace": pace, "bbox": [x0, y0, x1, y1], "track": tr})
    cam = sorted(({"t": min(1.0, max(0.0, float(k.get("t", 0)))), "zoom": max(0.5, float(k.get("zoom", 1))), "pan_x": float(k.get("pan_x", 0)), "pan_y": float(k.get("pan_y", 0))}
                  for k in raw.get("camera", [])), key=lambda k: k["t"])
    if not cam:
        cam = [{"t": 0.0, "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}]
    if cam[0]["t"] > 0:
        cam.insert(0, dict(cam[0], t=0.0))
    if cam[-1]["t"] < 1:
        cam.append(dict(cam[-1], t=1.0))
    if not subs:
        raise ValueError("the motion plan has no usable subject")
    try:
        hz = min(0.95, max(0.0, float(raw.get("horizon_y", 0.45))))
    except (TypeError, ValueError):
        hz = 0.45
    return {"summary": str(raw.get("summary", "")), "horizon_y": hz, "subjects": subs, "camera": cam}


# ---------------------------------------------------------------------------------------------- rendering
def _interp(keys: list[dict], t: float, fields: tuple[str, ...]) -> dict:
    """Smoothstep interpolation between the surrounding keyframes."""
    if t <= keys[0]["t"]:
        return {f: keys[0][f] for f in fields}
    for a, b in zip(keys, keys[1:]):
        if t <= b["t"]:
            u = (t - a["t"]) / max(1e-6, b["t"] - a["t"])
            u = u * u * (3 - 2 * u)
            return {f: a[f] + (b[f] - a[f]) * u for f in fields}
    return {f: keys[-1][f] for f in fields}


def fit_cover(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Scale + center-crop to w x h (what the video workflows do to the keyframe, so the plan's coordinates line up)."""
    ih, iw = img.shape[:2]
    k = max(w / iw, h / ih)
    r = cv2.resize(img, (max(w, round(iw * k)), max(h, round(ih * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    y0, x0 = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
    return r[y0:y0 + h, x0:x0 + w]


def cutout(img: np.ndarray, bbox: list[float]) -> np.ndarray:
    """Rough subject mask (0/255) from its box: GrabCut seeded with the box. Falls back to the box itself if GrabCut finds nothing sensible."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = int(bbox[0] * w), int(bbox[1] * h), max(int(bbox[2] * w), int(bbox[0] * w) + 4), max(int(bbox[3] * h), int(bbox[1] * h) + 4)
    box = np.zeros((h, w), np.uint8)
    box[y0:y1, x0:x1] = 255
    try:
        m = np.zeros((h, w), np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(img, m, (x0, y0, x1 - x0, y1 - y0), bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
        mask = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        if mask.sum() / 255 < 0.12 * box.sum() / 255:
            return box
        return mask
    except Exception:  # noqa: BLE001
        return box


def _clean_plate(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The keyframe with the subject areas painted out. Each hole is filled by copying the same rows from beside it (a beach, a sea, a wall, a street are mostly horizontal bands, so this looks like
    the real background); if no clean strip is available the hole is inpainted and blurred instead. Edges are feathered."""
    h, w = img.shape[:2]
    hole = cv2.dilate(mask, np.ones((21, 21), np.uint8))
    out = img.copy()
    todo = hole.copy()
    n, lab, stats, _ = cv2.connectedComponentsWithStats((hole > 0).astype(np.uint8))
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 30:
            continue
        for sh in (bw + 24, -(bw + 24), 2 * bw + 48, -(2 * bw + 48)):
            x0, x1 = x + sh, x + bw + sh
            if x0 < 0 or x1 > w:
                continue
            if hole[y:y + bh, x0:x1].any():                      # the strip must be clean (no other subject)
                continue
            blob = (lab[y:y + bh, x:x + bw] == i)
            out[y:y + bh, x:x + bw][blob] = img[y:y + bh, x0:x1][blob]
            todo[lab == i] = 0
            break
    if todo.any():                                                # fallback: inpaint small + blur
        s = 0.25
        small = cv2.resize(out, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        ms = cv2.resize(todo, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        filled = cv2.GaussianBlur(cv2.inpaint(small, ms, 9, cv2.INPAINT_TELEA), (0, 0), 3)
        out = np.where(todo[..., None] > 0, cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC), out)
    keep = cv2.GaussianBlur(hole, (0, 0), 4).astype(np.float32)[..., None] / 255.0
    return (img * (1 - keep) + out * keep).astype(np.uint8)


def _camera_warp(f: np.ndarray, c: dict, width: int, height: int) -> np.ndarray:
    if abs(c["zoom"] - 1) < 1e-3 and abs(c["pan_x"]) < 1e-4 and abs(c["pan_y"]) < 1e-4:
        return f
    M = cv2.getRotationMatrix2D((width / 2, height / 2), 0, c["zoom"])
    M[0, 2] -= c["pan_x"] * width
    M[1, 2] -= c["pan_y"] * height
    return cv2.warpAffine(f, M, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def analyze_person(img: np.ndarray, mask: np.ndarray, bbox: list[float]) -> dict:
    """Colours of the keyframe's person by body region (sRGB 0..1) and the coat's hem height (fraction of the person's height above the ground, 0 = no long coat). Rough, but it only has to steer a control."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = int(bbox[0] * w), int(bbox[1] * h), int(bbox[2] * w), int(bbox[3] * h)
    bh = max(8, y1 - y0)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    m = mask > 0

    def region(a: float, b: float):
        ra, rb = y0 + int(a * bh), y0 + int(b * bh)
        sel = m[ra:rb, x0:x1]
        px = rgb[ra:rb, x0:x1][sel]
        return px if len(px) else rgb[ra:rb, x0:x1].reshape(-1, 3)

    def med(px, default):
        return tuple(float(v) for v in np.median(px, axis=0)) if len(px) else default

    head = region(0.0, 0.13)
    warm = head[(head[:, 0] > head[:, 2] + 0.08) & (head[:, 0] >= head[:, 1])]
    skin = med(warm, (0.8, 0.62, 0.5))
    hair = med(head[~np.isin(np.arange(len(head)), np.nonzero((head[:, 0] > head[:, 2] + 0.08) & (head[:, 0] >= head[:, 1]))[0])], (0.25, 0.2, 0.17)) if len(head) else (0.25, 0.2, 0.17)
    coat = med(region(0.2, 0.5), (0.4, 0.4, 0.42))
    low = region(0.68, 0.93)
    far = low[np.linalg.norm(low - np.array(coat), axis=1) > 0.18] if len(low) else low
    legs = med(far, tuple(c * 0.5 for c in coat))
    shoes = med(region(0.94, 1.0), (0.1, 0.07, 0.05))
    # hem: how far down the coat colour continues (rows whose median colour is still the coat's)
    hem_row, gap = None, 0
    for r in range(y0 + int(0.2 * bh), y1):
        px = rgb[r, x0:x1][m[r, x0:x1]]
        if len(px) > 3 and np.linalg.norm(np.median(px, axis=0) - np.array(coat)) < 0.18:
            hem_row, gap = r, 0
        else:
            gap += 1
            if gap > 4:
                break
    hem = (y1 - hem_row) / bh if hem_row is not None else 0.0
    return {"skin": skin, "hair": hair, "coat": coat, "legs": legs, "shoes": shoes, "hem": float(hem if 0.2 < hem < 0.62 else 0.0)}


def _place(layer: np.ndarray, alpha: np.ndarray, centre: tuple[float, float], d: dict, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Move / scale / rotate a full-frame layer about the subject centre by the track values."""
    M = cv2.getRotationMatrix2D(centre, -d["rotate"], d["scale"])
    M[0, 2] += d["x"] * w
    M[1, 2] += d["y"] * h
    return (cv2.warpAffine(layer, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT),
            cv2.warpAffine(alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT))


def render_frames(keyframe: Path, plan: dict, style: str, width: int, height: int, n_frames: int) -> list[np.ndarray]:
    """Control frames (BGR uint8), frame 0 = the keyframe's own layout, n_frames spread over t = 0..1."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")
    img = cv2.imread(str(keyframe))
    if img is None:
        raise ValueError(f"cannot read {keyframe}")
    img = fit_cover(img, width, height)
    subs = []
    for s in plan["subjects"]:
        mask = cutout(img, s["bbox"])
        ys, xs = np.nonzero(mask)
        centre = (float(xs.mean()), float(ys.mean())) if len(xs) else (width / 2, height / 2)
        subs.append((s, mask, centre))
    union = np.zeros((height, width), np.uint8)
    for _, m, _ in subs:
        union = np.maximum(union, m)
    bg = _clean_plate(img, union) if style == "plate" else np.full_like(img, 128)
    frames = []
    for i in range(n_frames):
        t = i / max(1, n_frames - 1)
        f = bg.copy()
        for s, mask, centre in subs:
            d = _interp(s["track"], t, ("x", "y", "scale", "rotate"))
            layer = img if style == "plate" else np.full_like(img, 40)
            L, A = _place(layer, mask, centre, d, width, height)
            a = cv2.GaussianBlur(A, (0, 0), 1.2).astype(np.float32)[..., None] / 255.0
            f = (f * (1 - a) + L * a).astype(np.uint8)
        frames.append(_camera_warp(f, _interp(plan["camera"], t, ("zoom", "pan_x", "pan_y")), width, height))
    return frames


def render_blender(keyframe: Path, plan: dict, style: str, out: Path, width: int, height: int, fps: int, n_frames: int, seconds: float) -> Path:
    """Control video from the 3D scene: Blender renders PNG frames (CPU, no VRAM), ffmpeg makes the mp4. The scratch frames live next to `out` (a snap-packaged Blender cannot see /tmp)."""
    import shutil
    tmp = out.parent / f".{out.stem}_frames"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    plan_file = tmp / "plan.json"
    plan_file.write_text(json.dumps(plan))
    script = Path(__file__).resolve().parent.parent / "scripts" / "blender_control.py"
    frames_dir = tmp / "f"
    extra = []
    img = None
    if style == "blender_detailed":
        img = fit_cover(cv2.imread(str(keyframe)), width, height)
        s0 = plan["subjects"][0]
        pal = analyze_person(img, cutout(img, s0["bbox"]), s0["bbox"]) if s0["kind"] == "person" else None
        if pal:
            (tmp / "palette.json").write_text(json.dumps(pal))
            extra = ["--palette", str(tmp / "palette.json")]
            (out.parent / f"{out.stem}_palette.json").write_text(json.dumps(pal, indent=1))
    r = subprocess.run([BLENDER, "-b", "--factory-startup", "-P", str(script), "--", "--plan", str(plan_file), "--out", str(frames_dir), "--style", BLENDER_STYLES[style],
                        "--width", str(width), "--height", str(height), "--frames", str(n_frames), "--seconds", str(seconds), *extra], capture_output=True, text=True)
    pngs = sorted(frames_dir.glob("*.png")) if frames_dir.exists() else []
    if r.returncode != 0 or len(pngs) != n_frames:
        raise RuntimeError(f"Blender rendered {len(pngs)}/{n_frames} frames (exit {r.returncode}): {(r.stderr or r.stdout)[-800:]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if style == "blender_detailed":                                   # the figure (RGBA) over the keyframe's own background with the subject painted out
        union = np.zeros(img.shape[:2], np.uint8)
        for sub in plan["subjects"]:
            union = np.maximum(union, cutout(img, sub["bbox"]))
        plate = _clean_plate(img, union)
        comp = []
        for i, f in enumerate(pngs):
            fg = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            a = fg[..., 3:4].astype(np.float32) / 255.0
            bgf = _camera_warp(plate, _interp(plan["camera"], i / max(1, n_frames - 1), ("zoom", "pan_x", "pan_y")), width, height)
            comp.append((bgf * (1 - a) + fg[..., :3] * a).astype(np.uint8))
        write_video(comp, out, fps)
        shutil.rmtree(tmp, ignore_errors=True)
        return out
    p = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frames_dir / "%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", str(out)])
    shutil.rmtree(tmp, ignore_errors=True)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg failed encoding the Blender frames")
    return out


def read_video(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def render_style(keyframe: Path, plan: dict, style: str, out: Path, width: int, height: int, fps: int, n_frames: int, seconds: float) -> list[np.ndarray]:
    """Render any style to `out` (mp4) and return its frames (for the contact sheet)."""
    if style in BLENDER_STYLES:
        render_blender(keyframe, plan, style, out, width, height, fps, n_frames, seconds)
        return read_video(out)
    frames = render_frames(keyframe, plan, style, width, height, n_frames)
    write_video(frames, out, fps)
    return frames


def write_video(frames: list[np.ndarray], path: Path, fps: int) -> Path:
    """H.264 mp4 through ffmpeg (what ComfyUI's LoadVideo decodes reliably)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed writing the control video")
    return path


def render_control(keyframe: Path, plan: dict, style: str, out: Path, width: int, height: int, fps: int, n_frames: int) -> Path:
    return write_video(render_frames(keyframe, plan, style, width, height, n_frames), out, fps)


def contact_sheet(frames: list[np.ndarray], path: Path, cols: int = 4, count: int = 8, max_w: int = 360) -> Path:
    """A few evenly spaced frames in a grid: for Qwen to check the plan, and for a person to glance at."""
    idx = np.linspace(0, len(frames) - 1, count).round().astype(int)
    tiles = []
    for i in idx:
        f = frames[i]
        k = max_w / f.shape[1]
        t = cv2.resize(f, (max_w, int(f.shape[0] * k)), interpolation=cv2.INTER_AREA)
        cv2.putText(t, str(int(i)), (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows))
    return path
