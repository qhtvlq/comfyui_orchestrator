"""Stage 5: the review timeline. Per-shot decisions, free-text change requests, versions, and timeline edits.

Nothing approved is regenerated silently: a change request returns a plan (what the app will do, which assets go stale, how long) and only
`gates.apply_change` after the user's confirmation marks anything stale. Trim / reorder / delete never regenerate anything."""
from __future__ import annotations

from typing import Callable, TYPE_CHECKING

from . import gates, imagegen
from .store import Project, new_shot, now
from .styles import _ask

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

ROUTE_SCHEMA = {"type": "object", "properties": {
    "action": {"type": "string", "enum": ["edit_keyframe", "regenerate_keyframe", "regenerate_clip"]},
    "why": {"type": "string", "description": "one plain sentence the user will read: what you will do and why"},
    "edit_instruction": {"type": "string", "description": "for edit_keyframe: ONE imperative instruction changing only what was asked"},
    "keyframe_prompt": {"type": "string", "description": "for regenerate_keyframe: the full revised keyframe prompt"},
    "motion_prompt": {"type": "string", "description": "for regenerate_clip: the full revised motion prompt"}},
    "required": ["action", "why"]}


def _sel(st: dict) -> int | None:
    return st["selected"] if st["selected"] is not None else (len(st["attempts"]) - 1 if st["attempts"] else None)


# ---------------------------------------------------------------- decisions
def approve(p: Project, sid: str) -> None:
    """Approve a shot as it stands (including needs_review: the human accepted the critic's concern)."""
    s = p.shot(sid)
    for stage in ("keyframe", "video"):
        st = s["stages"][stage]
        i = _sel(st)
        if i is None:
            continue
        st["attempts"][i]["human"] = {"decision": "approve", "feedback": ""}
        st["unresolved"] = False
        st["status"] = "done"
    gates.log_event(p, "shot_approved", shot=sid)
    p.save()


def reject(p: Project, sid: str, stage: str = "video") -> None:
    s = p.shot(sid)
    st = s["stages"][stage if s["kind"] != "image" else "keyframe"]
    i = _sel(st)
    if i is not None:
        st["attempts"][i]["human"] = {"decision": "reject", "feedback": ""}
    gates.log_event(p, "shot_rejected", shot=sid)
    p.save()


def revert(p: Project, sid: str, stage: str, attempt_n: int) -> None:
    """Make an earlier version the current one (every version is kept)."""
    st = p.shot(sid)["stages"][stage]
    idx = next((i for i, a in enumerate(st["attempts"]) if a["n"] == attempt_n and a.get("file")), None)
    if idx is None:
        raise KeyError(f"no version {attempt_n}")
    changed = st.get("selected") != idx
    st["selected"] = idx
    st["attempts"][idx].pop("stale", None)
    st["status"] = "done"
    st["unresolved"] = False
    if stage == "keyframe" and changed:      # a clip made from the other keyframe no longer matches
        v = p.shot(sid)["stages"]["video"]
        if v["status"] in ("done", "generated"):
            v["status"] = "pending"
            v["budget_start"] = len(v["attempts"])
    p.data["stale"] = [x for x in p.data.get("stale", []) if x != f"{'kf' if stage == 'keyframe' else 'clip'}_{sid}"]
    gates.log_event(p, "reverted", shot=sid, stage=stage, to=attempt_n)
    p.save()


# ---------------------------------------------------------------- change requests
async def interpret_change(app: "App", p: Project, sid: str, text: str) -> dict:
    """The app decides: edit the keyframe, regenerate it, or regenerate only the clip. Returns the proposal + the plan (nothing is changed yet)."""
    s = p.shot(sid)
    await app.vram.to_planner("change request")
    j = await _ask(app, "You decide how to carry out a user's change request on one shot of a film. Choose the CHEAPEST action that can satisfy it: "
                        "edit_keyframe = a small change to what is visible in the still (colour, an object, an expression) that keeps composition; "
                        "regenerate_keyframe = the composition, pose, framing, location or subject must change; "
                        "regenerate_clip = only the motion/timing/camera movement is wrong and the still is fine. Answer in JSON.",
                   f"Shot {sid} ({s['kind']}).\nKeyframe prompt: {s['keyframe_prompt']}\nMotion prompt: {s['motion_prompt']}\nUser request: \"{text}\"", ROUTE_SCHEMA, 0.2)
    action = j["action"]
    if action == "regenerate_clip" and s["kind"] == "image":
        action = "regenerate_keyframe"
    ctype = "regenerate_clip" if action == "regenerate_clip" else ("edit_shot" if action == "edit_keyframe" else "regenerate_keyframe")
    plan = gates.plan_change(p, {"type": ctype, "shot_id": sid})
    return {"action": action, "why": j["why"], "edit_instruction": j.get("edit_instruction", ""), "keyframe_prompt": j.get("keyframe_prompt", ""),
            "motion_prompt": j.get("motion_prompt", ""), "text": text, "change": {"type": ctype, "shot_id": sid}, "plan": plan}


def apply_proposal(p: Project, sid: str, prop: dict) -> dict:
    """After the user confirmed: write the new prompt / queue the edit, mark the dependent assets stale. Returns the job to run."""
    s = p.shot(sid)
    a = prop["action"]
    s["stages"]["keyframe"].setdefault("human_requests", []).append({"t": now(), "text": prop["text"], "action": a})
    if a == "regenerate_keyframe" and prop.get("keyframe_prompt"):
        s["keyframe_prompt"] = prop["keyframe_prompt"]
    if a == "regenerate_clip" and prop.get("motion_prompt"):
        s["motion_prompt"] = prop["motion_prompt"]
    edit_from = None
    if a == "edit_keyframe":
        edit_from = p.final_file(s, "keyframe")          # captured BEFORE the stage is reset
    plan = gates.apply_change(p, prop["change"])
    if a == "edit_keyframe":
        s["edit_request"] = {"instruction": prop["edit_instruction"] or prop["text"], "source": edit_from}
    p.save()
    return plan


async def edit_keyframe(app: "App", p: Project, sid: str, emit: Callable = lambda *a, **k: None) -> None:
    """Edit the current keyframe with the edit model (one pass, critic-screened, silent retries); the new version joins the attempt history."""
    s = p.shot(sid)
    req = s.pop("edit_request", None)
    if not req or not req.get("source"):
        return
    st = s["stages"]["keyframe"]
    canvas = p.canvas()

    async def render(spec, seed, n):
        dest = f"shots/{sid}/keyframe_edit_a{len(st['attempts']) + 1}.png"
        (p.dir / dest).parent.mkdir(parents=True, exist_ok=True)
        refs = [req["source"]] + [p.final_file(p.entity(eid), "keyframe") for eid in s.get("entities", [])[:2] if p.entity(eid) and p.final_file(p.entity(eid), "keyframe")]
        return await imagegen.render_edit(app, p, spec["prompt"], refs, seed, canvas, dest,
                                          lambda pr: emit("progress", shot=sid, stage="keyframe", value=pr.get("value", 0), max=pr.get("max", 0)))

    async def screen(spec, rel):
        return await imagegen.screen_image(app, p, rel, s.get("description", ""), s["keyframe_prompt"])

    def revise(spec, v):
        if v.get("fix"):
            spec["prompt"] += f" Also: {v['fix']}"

    def on_ready(spec, att, flagged):
        att = {**att, "model_id": "qwen_image_edit_2511_fp8mixed", "kind": "edit", "edit_of": req["source"], "human": None}
        st["attempts"].append(att)
        st["selected"] = len(st["attempts"]) - 1
        st["status"] = "done"
        st["unresolved"] = flagged
        p.save()
        emit("keyframe", shot=sid)

    spec = {"id": sid, "prompt": req["instruction"], "negative": "", "attempts": [], "status": None}
    await imagegen.ScreenedBatch(app, p, render, screen, revise, on_ready, max_attempts=app.cfg.max_attempts, log=lambda m: app.log(m)).run([spec])
    p.save()


# ---------------------------------------------------------------- timeline edits (never regenerate anything, except a brand-new shot)
def trim(p: Project, sid: str, start: float, end: float) -> None:
    s = p.shot(sid)
    if start < 0 or end <= start:
        raise ValueError("trim needs 0 <= start < end")
    s["trim"] = [round(start, 3), round(end, 3)]   # applied only at assembly; the original clip file is untouched
    gates.log_event(p, "trimmed", shot=sid, trim=s["trim"])
    p.save()


def reorder(p: Project, order: list[str]) -> None:
    ids = [s["id"] for s in p.data["shots"]]
    if sorted(order) != sorted(ids):
        raise ValueError("order must list every shot exactly once")
    for i, sid in enumerate(order, 1):
        p.shot(sid)["order"] = i
    p.data["shots"].sort(key=lambda s: s["order"])
    gates.log_event(p, "reordered")
    p.save()


def delete(p: Project, sid: str) -> None:
    p.data["shots"] = [s for s in p.data["shots"] if s["id"] != sid]
    for i, s in enumerate(p.data["shots"], 1):
        s["order"] = i
    p.data["stale"] = [x for x in p.data.get("stale", []) if not x.endswith(f"_{sid}")]
    gates.log_event(p, "deleted", shot=sid)
    p.save()


def insert(p: Project, after: str | None, keyframe_prompt: str, motion_prompt: str = "", duration: float = 5.0, entities: list[str] | None = None) -> dict:
    """Add a shot; only it is generated (the look and references are reused). It re-opens the keyframe stage for that shot alone."""
    shots = p.data["shots"]
    pos = next((i + 1 for i, s in enumerate(shots) if s["id"] == after), len(shots)) if after else len(shots)
    nid = 1 + max([int(s["id"][1:]) for s in shots if s["id"][1:].isdigit()] + [0])
    s = new_shot(pos + 1, title=f"Shot {nid}", keyframe_prompt=keyframe_prompt, motion_prompt=motion_prompt, duration=duration, entities=entities or [])
    s["id"] = f"s{nid:02d}"
    shots.insert(pos, s)
    for i, x in enumerate(shots, 1):
        x["order"] = i
    if p.data.get("stage") in ("review", "final", "clips"):
        p.data["stage"] = "keyframes"
    gates.log_event(p, "inserted", shot=s["id"])
    p.save()
    return s
