"""'I will upload all the references': a project mode with no generated references and no style.

  references_mode = "generate"  (default)  style samples -> a locked look -> generated reference images -> keyframes -> clips
  references_mode = "uploaded"             the user's own pictures ARE the references. There is no style step and nothing is drawn: the storyboard lists every character / location / prop
                                           (named, with a description), the user picks the uploaded picture for each, and every clip is made straight from those pictures with the Ingredients
                                           IC-LoRA (ingredients.py). Keyframes do not exist in this mode.

The assistant asks which one at the start (set_reference_mode tool) when it is not clear, the user can also switch it on the Brief screen. Only possible before any image has been made."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from . import gates, h3refs, ingredients

if TYPE_CHECKING:  # pragma: no cover
    from .app import App
    from .store import Project

MODES = ("generate", "uploaded")
MAX_SHOT_S = ingredients.MAX_S


def mode(p: "Project") -> str:
    return p.data.get("references_mode") if p.data.get("references_mode") in MODES else "generate"


def is_uploaded(p: "Project") -> bool:
    return mode(p) == "uploaded" and gates.is_gated(p)


def pictures(p: "Project") -> list[dict]:
    """The user's uploaded pictures that can stand for an item in the film (style references are for the look, not items)."""
    return [a for a in p.data.get("assets", []) if a.get("kind") == "image" and a.get("role") != "style"]


def unassigned(p: "Project") -> list[dict]:
    return [e for e in p.data.get("entities", []) if not e.get("user_asset") or not p.asset(e["user_asset"])]


def can_switch(p: "Project", new: str) -> str | None:
    """None when the mode can be changed now, else why not."""
    d = p.data
    if not gates.is_gated(p):
        return "only projects with the step-by-step workflow have this setting"
    if gates.stage_index(d["stage"]) > gates.stage_index("references"):
        return "the project is already past the references: rewind to the Style / References step first (↩ Rewind), then change this"
    if any(it["stages"]["keyframe"]["attempts"] for it in d.get("entities", []) if not it.get("user_asset")):
        return "reference images have already been generated for this project; rewind to the Style step first, then change this"
    return None


def set_mode(app: "App", p: "Project", new: str) -> str:
    """Switch the project's reference mode. Returns a sentence for the user / assistant."""
    if new not in MODES:
        raise ValueError(f"mode must be one of: {', '.join(MODES)}")
    if mode(p) == new:
        return f"already set to '{new}'"
    why = can_switch(p, new)
    if why:
        raise ValueError(why)
    d = p.data
    d["references_mode"] = new
    gates.log_event(p, "references_mode", mode=new)
    if new == "uploaded":
        if d["stage"] == "style" or (d["stage"] == "references" and d["gates"].get("style") != "skipped"):
            skip_style(app, p)
        p.save()
        return ("Uploaded mode: no style exploration and no generated references. The storyboard will list every character, location and prop; pick the uploaded picture for each, and every clip is made straight from those pictures.")
    if d["gates"].get("style") == "skipped":                     # back to generated references: the style step is open again
        d["gates"]["style"] = None
        d["stage"] = "style"
        app.jobq.enqueue(p.id, "styles_initial", {"n": 4})
    p.save()
    return "Generated mode: style samples first, then reference images drawn for you."


def skip_style(app: "App", p: "Project") -> None:
    """Nothing to explore: the style gate is skipped and the storyboard is drafted straight away (it lists the items the user will assign pictures to)."""
    d = p.data
    d["gates"]["style"] = "skipped"
    d["stage"] = "references"
    gates.log_event(p, "style_skipped", why="the user supplies every reference picture")
    p.save()
    if not d.get("shots"):
        app.jobq.enqueue(p.id, "storyboard_draft", {})


def proceed_to_style(app: "App", p: "Project", n: int = 4) -> None:
    """Where the app used to start the style samples: in uploaded mode the style step does not exist."""
    if is_uploaded(p):
        skip_style(app, p)
    else:
        app.jobq.enqueue(p.id, "styles_initial", {"n": n})


# ---------------------------------------------------------------------- matching pictures to items
def _tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(t) >= 3 and t not in {"img", "image", "photo", "pic", "picture", "the", "and", "png", "jpg", "jpeg", "final", "ref", "reference", "sheet", "copy"}}


def suggest(p: "Project") -> dict[str, str]:
    """Pictures whose file name or note shares a word with an unassigned item's name (each picture used once, the clearest match wins). {entity id: asset id}"""
    pics = pictures(p)
    taken = {e["user_asset"] for e in p.data.get("entities", []) if e.get("user_asset")}
    scored = []
    for e in unassigned(p):
        en = _tokens(e["name"])
        for a in pics:
            if a["id"] in taken:
                continue
            at = _tokens(a.get("name", "").rsplit(".", 1)[0]) | _tokens(a.get("note", ""))
            common = en & at
            if common:
                scored.append((len(common) / len(en | at) + 0.01 * len(common), e["id"], a["id"]))
    out, used = {}, set()
    for _, eid, aid in sorted(scored, reverse=True):
        if eid in out or aid in used:
            continue
        out[eid] = aid
        used.add(aid)
    return out


def assign(app: "App", p: "Project", eid: str, aid: str | None) -> dict:
    """Make an uploaded picture THE reference of an item (None clears it)."""
    e = p.entity(eid)
    if not e:
        raise KeyError(eid)
    if aid is not None:
        a = p.asset(aid)
        if not a or a.get("kind") != "image":
            raise ValueError(f"'{aid}' is not an uploaded picture")
    if gates.stage_index(p.data["stage"]) > gates.stage_index("references"):
        raise ValueError("the clips are already being made: rewind to the References step to change a picture")
    e["user_asset"] = aid
    st = e["stages"]["keyframe"]
    if aid:
        st["status"] = "done"
        e.pop("chosen", None)
    else:
        st["status"] = "pending"
    p.save()
    return {"entity": eid, "asset": aid}


# ---------------------------------------------------------------------- the end of the references step
def straight_to_clips(p: "Project") -> bool:
    """Approving the references goes straight to the clips (no reconcile, no keyframes): uploaded-references mode, or every shot is made from its reference pictures."""
    from . import continuity
    return is_uploaded(p) or (bool(p.data.get("shots")) and all(continuity.keyless(s) for s in p.data["shots"]))


def route_for(p: "Project", shot: dict, default_family: str | None) -> str:
    """Which reference-to-video route a shot uses: MiniMax H3 (separate numbered pictures) when its video model is H3, else the LTX Ingredients sheet."""
    fam = shot.get("video_family") or p.data["settings"].get("video_family") or default_family
    return "h3_refs" if fam == "minimax_h3" else "ingredients"


def prepare_for_clips(p: "Project", default_family: str | None = None) -> list[str]:
    """Approving the references in uploaded mode: every item has its picture; every shot becomes an Ingredients shot (no keyframe). Raises ValueError listing what blocks it."""
    d = p.data
    missing = [e["name"] for e in unassigned(p)]
    if missing:
        raise ValueError("pick an uploaded picture for: " + ", ".join(missing))
    if not d.get("shots"):
        raise ValueError("there is no storyboard yet")
    notes, blockers, lip = [], [], []
    for s in d["shots"]:
        if s.get("kind") == "lipsync":                  # nobody is drawn singing or speaking in this mode: the shot keeps its place in the music, the mouths just do not sync
            s["kind"] = "video"
            lip.append(s["id"])
        if s.get("kind") == "image":
            s["kind"] = "video"
            s["duration"] = min(max(float(s.get("duration") or 3), 3.0), MAX_SHOT_S)
            notes.append(f"{s['id']} was a still image: now a short clip")
        kf = s["stages"]["keyframe"]
        if any(a.get("file") for a in kf["attempts"]) and not kf.get("skipped") and (s.get("continuity") or "single") == "single":
            continue                                    # it has a picture of its own as the first frame (you chose one): an ordinary image-to-video clip, no sheet
        mode_ = s.get("continuity") if s.get("continuity") in ("ingredients", "h3_refs") else route_for(p, s, default_family)
        limit = h3refs.MAX_S if mode_ == "h3_refs" else MAX_SHOT_S
        if float(s["duration"]) > limit:
            blockers.append(f"{s['id']} is {s['duration']}s (the limit is {limit:g}s per clip): ask the assistant to split it")
            continue
        if not s.get("entities"):
            blockers.append(f"{s['id']} lists no characters, props or location, so there is nothing to make it from")
            continue
        s["continuity"] = mode_
    if blockers:
        raise ValueError("; ".join(blockers))
    if lip:
        notes.append(f"{len(lip)} lip-sync shot(s) ({', '.join(lip[:8])}{'…' if len(lip) > 8 else ''}) became ordinary clips: this mode cannot lip-sync, and they keep their place in the music")
    return notes
