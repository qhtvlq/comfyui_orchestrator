"""Replace a generated image with the user's own: the picture they upload becomes THE image of that reference or keyframe (no critic, no regeneration; the older versions stay in the history and can be chosen again).

  reference   becomes one more option of that character / place / prop and is chosen at once ("📤 yours" on the board); the shots built on it are listed and redone only after the user agrees
  keyframe    becomes the shot's newest keyframe attempt and the selected one (cropped to the project's frame); the clip made from the old keyframe is stale and redone after the user agrees"""
from __future__ import annotations

import io
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageOps, UnidentifiedImageError

from . import gates, refboard
from .store import now

if TYPE_CHECKING:  # pragma: no cover
    from .store import Project

MAX_BYTES = 40 * 1024 * 1024
MAX_SIDE = 2560


def normalise(data: bytes, dest: Path, fit_to: tuple[int, int] | None = None) -> tuple[int, int]:
    """Decode the uploaded picture, make it a plain RGB PNG (alpha composited on white, rotation applied, very large ones reduced; `fit_to`: centre-cropped to that frame) and write it with a thumbnail next to it."""
    if len(data) > MAX_BYTES:
        raise ValueError(f"that file is {len(data) / 1048576:.0f} MB; the limit is {MAX_BYTES // 1048576} MB")
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except (UnidentifiedImageError, OSError, ValueError):
        raise ValueError("that file could not be read as a picture (use a PNG, JPG or WebP)") from None
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg
    im = im.convert("RGB")
    if fit_to:
        im = ImageOps.fit(im, fit_to, Image.LANCZOS, centering=(0.5, 0.5))
    elif max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, "PNG")
    th = im.copy()
    th.thumbnail((480, 480), Image.LANCZOS)
    th.save(dest.with_name(dest.stem + "_thumb.jpg"), "JPEG", quality=88)
    return im.size


# ---------------------------------------------------------------------- references
def plan_reference(p: "Project", eid: str) -> dict:
    """What replacing this reference makes stale: only keyframes and clips that EXIST (made from the old image). Shots that have not been drawn yet need no question."""
    plan = gates.plan_change(p, {"type": "swap_reference", "entity_id": eid})
    keep = []
    for a in plan["stale"]:
        s = p.shot(a.get("shot", ""))
        stage = "video" if a["type"] == "clip" else "keyframe"
        if s and s["stages"][stage]["attempts"]:
            keep.append(a)
    imgs, clips = sum(1 for a in keep if a["type"] == "keyframe"), sum(1 for a in keep if a["type"] == "clip")
    return {**plan, "stale": keep, "images": imgs, "clips": clips, "count": len(keep), "eta_s": gates.estimate_seconds(p, "image", imgs) + gates.estimate_seconds(p, "clip", clips) if keep else 0}


def replace_reference(p: "Project", eid: str, data: bytes, filename: str, confirm: bool) -> dict:
    e = p.entity(eid)
    if not e:
        raise KeyError(eid)
    if e.get("user_asset"):
        raise ValueError(f"{e['name']} already IS a picture you uploaded: replace it by uploading the new picture in the Assets tab")
    cs = refboard.candidates(e)
    k = 1 + max([c.get("n") or 0 for c in cs] + [0])
    rel = f"entities/{eid}/upload_{k}.png"
    plan = plan_reference(p, eid)
    if plan["stale"] and not confirm:
        return {"requires_confirmation": True, "plan": plan}
    w, h = normalise(data, p.dir / rel)
    cid = f"{eid}_c{k}"
    cs.append({"id": cid, "n": k, "round": "upload", "kind": "upload", "file": rel, "thumb": rel[:-4] + "_thumb.jpg", "prompt": f"(your own picture: {filename})", "seed": None, "model": None, "loras": [],
               "review": None, "flagged": False, "attempts": 0, "note": "uploaded by you", "t": now(), "parent": None, "uploaded": True, "size": [w, h]})
    if plan["stale"]:
        gates.apply_change(p, {"type": "swap_reference", "entity_id": eid})          # the keyframes (and clips) built on the old image are marked stale and reset; every version is kept
    refboard.choose(p, eid, cid)
    gates.log_event(p, "reference_uploaded", entity=eid, file=rel)
    p.save()
    return {"ok": True, "candidate": cid, "file": rel, "stale": [a["id"] for a in plan["stale"]]}


# ---------------------------------------------------------------------- keyframes
def plan_keyframe(p: "Project", sid: str) -> dict:
    s = p.shot(sid)
    if s["kind"] != "image" and s["stages"]["video"]["status"] in ("done", "generated", "retry") and s["stages"]["video"]["attempts"]:
        return gates.plan_change(p, {"type": "regenerate_clip", "shot_id": sid})
    return {"stale": [], "images": 0, "clips": 0, "eta_s": 0, "notes": []}


def replace_keyframe(p: "Project", sid: str, data: bytes, filename: str, confirm: bool, crop: bool = True) -> dict:
    from . import continuity
    s = p.shot(sid)
    if not s:
        raise KeyError(sid)
    if continuity.keyless(s):                  # a picture of your own as the first frame: this shot is now an ordinary image-to-video clip, not made from the reference sheet
        s["continuity"] = "single"
        continuity.sync_keyframe(p, s)
        p.reset_stage(s, "video")
    st = s["stages"]["keyframe"]
    n = len(st["attempts"]) + 1
    plan = plan_keyframe(p, sid)
    if plan["stale"] and not confirm:
        return {"requires_confirmation": True, "plan": plan}
    rel = f"shots/{sid}/keyframe_a{n}.png"
    w, h = p.canvas()
    sw, sh = normalise(data, p.dir / rel, (w, h) if crop else None)
    st["attempts"].append({"n": n, "prompt": f"(your own picture: {filename})", "workflow": "upload", "seed": None, "file": rel, "thumb": rel[:-4] + "_thumb.jpg", "ref_files": [], "ref_labels": [], "sent_prompt": None,
                           "model_id": None, "loras": None, "resolution": f"{sw}x{sh}", "style_ref": None, "negative": None, "strategy": "upload", "t": now(), "render_s": None, "error": None, "uploaded": True,
                           "review": {"verdict": "pass", "score": None, "issues": ["your own picture: not checked by the critic"], "skipped": True, "critical": 0, "minor": 0, "failed_check": None, "fixes": [], "checks": []}})
    st["selected"] = len(st["attempts"]) - 1
    st["status"], st["unresolved"] = "done", False
    if plan["stale"]:
        gates.apply_change(p, {"type": "regenerate_clip", "shot_id": sid})          # the clip made from the old keyframe is redone (it was marked stale and reset); older clips are kept
    v = s["stages"]["video"]
    if v["status"] in ("done", "generated", "retry"):
        v["status"] = "pending"
        v["budget_start"] = len(v["attempts"])
    for d_ in continuity.dependents(p, s):                                           # a clip made to END on this keyframe is stale too
        dv = d_["stages"]["video"]
        if dv["status"] in ("done", "generated", "retry"):
            dv["status"] = "pending"
            dv["budget_start"] = len(dv["attempts"])
    gates.log_event(p, "keyframe_uploaded", shot=sid, file=rel)
    p.save()
    return {"ok": True, "attempt": n, "file": rel, "size": [sw, sh], "cropped": bool(crop), "stale": [a["id"] for a in plan["stale"]]}


def use_asset_as_keyframe(p: "Project", sid: str, asset_id: str, confirm: bool = True, crop: bool = True) -> dict:
    """An already uploaded picture becomes THE keyframe of a shot (same as uploading it on the shot): the shot is then made from that picture, not from the reference sheet."""
    a = p.asset(asset_id)
    if not a or a.get("kind") != "image":
        raise ValueError(f"'{asset_id}' is not an uploaded picture (pictures: {', '.join(x['id'] for x in p.data['assets'] if x['kind'] == 'image') or 'none'})")
    f = p.dir / a["path"]
    if not f.exists():
        raise ValueError(f"the file of {asset_id} is missing")
    return replace_keyframe(p, sid, f.read_bytes(), a.get("name") or asset_id, confirm, crop)
