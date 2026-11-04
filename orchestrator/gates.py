"""Gated project workflow (see workflowspec.pdf): intake -> script -> style -> references -> keyframes -> clips -> review -> final.

The script stage (writing pipeline spec) sits between the brief and style exploration; projects with no script skip it.
Gates 0 (brief), script, 1 (style) and 2 (references) need an explicit user approval to advance; stages 3 (keyframes) and 4 (clips)
advance on their own when every asset has passed or been flagged (keyframes optionally pause for a filmstrip review);
going backward is allowed and marks everything downstream `stale` — never silently regenerated, always confirmed first.

This module is pure state/bookkeeping (no GPU, no LLM) so it can be tested without any models.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from .store import Project, now

STAGES = ["intake", "script", "voices", "style", "references", "keyframes", "clips", "review", "final"]
GATE_ORDER = ["brief", "script", "voices", "style", "references", "keyframes"]
GATE_FOR_STAGE = {"intake": "brief", "script": "script", "voices": "voices", "style": "style", "references": "references"}   # stage -> gate that must be approved to leave it
STAGE_LABEL = {"intake": "Brief", "script": "Script", "voices": "Voices", "style": "Style", "references": "References", "keyframes": "Keyframes", "clips": "Clips", "review": "Review", "final": "Final"}


# ====================================================================== workflow state
def init_workflow(p: Project, gated: bool = True) -> None:
    """Give a project the gated-workflow fields. Legacy projects (workflow='legacy') keep the old one-button behaviour."""
    d = p.data
    d.setdefault("workflow", "gated" if gated else "legacy")
    if d["workflow"] != "gated":
        return
    d.setdefault("stage", "intake")
    d.setdefault("gates", {"brief": None, "script": None, "voices": None, "style": None, "references": None, "keyframes": None})
    if "script" not in d["gates"]:                  # project from before the script stage existed: nothing to approve
        d["gates"]["script"] = "skipped" if d.get("stage", "intake") != "intake" else None
    if "voices" not in d["gates"]:                  # ...or before the voices stage: only a project still at (or before) the script has anything left to decide
        d["gates"]["voices"] = None if d.get("stage", "intake") in ("intake", "script") else "skipped"
    d.setdefault("brief", {"premise": "", "tone": "", "audience": "", "target_length_s": None, "aspect": d["settings"].get("aspect", "16:9"),
                           "must_have": [], "avoid": [], "notes": "", "confirmed": False, "drafted": None})
    d.setdefault("styles", {"scene": "", "rounds": [], "chosen": None})
    d.setdefault("auto_continue", False)          # pause on a keyframe filmstrip before video unless the user switches this on
    d.setdefault("stale", [])                      # asset ids currently stale
    d.setdefault("history", [])                    # stage transitions / approvals (audit trail)


def is_gated(p: Project) -> bool:
    return p.data.get("workflow") == "gated"


def stage_index(stage: str) -> int:
    return STAGES.index(stage)


def log_event(p: Project, kind: str, **kw) -> None:
    h = p.data.setdefault("history", [])
    h.append({"t": now(), "kind": kind, **kw})
    del h[:-300]


def can_enter(p: Project, target: str) -> tuple[bool, str]:
    """Forward moves need the previous gates approved; going backward is always allowed."""
    cur = p.data.get("stage", "intake")
    if stage_index(target) <= stage_index(cur):
        return True, ""
    g = p.data["gates"]
    need = {"script": ["brief"], "voices": ["brief", "script"], "style": ["brief", "script", "voices"], "references": ["brief", "script", "voices", "style"],
            "keyframes": ["brief", "script", "voices", "style", "references"], "clips": ["brief", "script", "voices", "style", "references"],
            "review": ["brief", "script", "voices", "style", "references"], "final": ["brief", "script", "voices", "style", "references"]}[target]
    missing = [x for x in need if not (g.get(x) if x not in ("script", "voices") else g.get(x, "skipped"))]
    if missing:
        return False, f"approve first: {', '.join(missing)}"
    if target in ("clips", "review", "final") and not all_keyframes_settled(p):
        return False, "keyframes are not finished yet"
    if target in ("review", "final") and not all_clips_settled(p):
        return False, "clips are not finished yet"
    return True, ""


def approve_gate(p: Project, gate: str) -> str:
    """Record an approval and move to the next stage. Returns the new stage."""
    if gate not in GATE_ORDER:
        raise ValueError(f"unknown gate {gate}")
    d = p.data
    prereq = GATE_ORDER[:GATE_ORDER.index(gate)]
    missing = [g for g in prereq if not (d["gates"].get(g) if g not in ("script", "voices") else d["gates"].get(g, "skipped"))]
    if missing:
        raise ValueError(f"approve first: {', '.join(missing)}")
    if gate == "brief" and not d["brief"].get("premise"):
        raise ValueError("the brief is empty")
    if gate == "script" and not (d.get("script") or {}).get("scenes") and not (d.get("transcript") or {}).get("lines") and (d.get("audio_plan") or {}).get("mode") != "as_is":
        raise ValueError("there is no script or transcript to approve yet")
    if gate == "voices":
        lines = (d.get("speech") or {}).get("lines") or []
        if not lines or any(not l.get("file") for l in lines):
            raise ValueError("every dialogue line needs its speech generated first")
    if gate == "style" and not d.get("look_bible"):
        raise ValueError("no style has been chosen yet")
    if gate == "references":
        unchosen = [e["name"] for e in d.get("entities", []) if not reference_chosen(e)]
        if unchosen:
            raise ValueError("every reference needs a chosen image first: " + ", ".join(unchosen))
    d["gates"][gate] = now()
    if gate == "brief":
        d["brief"]["confirmed"] = True
    nxt = {"brief": "script", "script": "voices", "voices": "style", "style": "references", "references": "keyframes", "keyframes": "clips"}[gate]
    if gate == "script" and not needs_voices(p):           # no dialogue to speak, or the audio was supplied: nothing to cast
        d["gates"]["voices"] = "skipped"
        nxt = "style"
    d["stage"] = nxt
    log_event(p, "approved", gate=gate, stage=nxt)
    p.save()
    return nxt


def needs_voices(p: Project) -> bool:
    """Generated speech is needed when the approved script has dialogue or narration and no audio was supplied."""
    meta = (p.data.get("script") or {}).get("meta") or []
    return any(m.get("dialogue") for m in meta) and not p.master_audio() and not (p.data.get("transcript") or {}).get("lines")


def skip_script(p: Project, why: str = "no script needed") -> str:
    """Projects with no script (a music video cut to a supplied song, say) skip the script stage and go straight to style exploration."""
    d = p.data
    if not d["gates"].get("brief"):
        raise ValueError("approve the brief first")
    d["gates"]["script"] = d["gates"]["voices"] = "skipped"
    if d["stage"] == "script":
        d["stage"] = "style"
    log_event(p, "script_skipped", why=why)
    p.save()
    return d["stage"]


def reference_chosen(entity: dict) -> bool:
    if entity.get("user_asset"):
        return True
    st = entity["stages"]["keyframe"]
    return st["status"] == "done" and bool(st["attempts"]) and (st["selected"] is not None or entity.get("chosen") is not None)


def all_keyframes_settled(p: Project) -> bool:
    return bool(p.data["shots"]) and all(s["stages"]["keyframe"]["status"] == "done" for s in p.data["shots"])


def all_clips_settled(p: Project) -> bool:
    shots = [s for s in p.data["shots"] if s["kind"] != "image"]
    return all(s["stages"]["video"]["status"] == "done" for s in shots)


def settle_stage(p: Project) -> str:
    """Stages 3 and 4 advance automatically when everything has passed or been flagged. Returns the (possibly new) stage."""
    d = p.data
    st = d.get("stage")
    if st == "keyframes" and all_keyframes_settled(p):
        if d.get("auto_continue") or d["gates"].get("keyframes"):
            d["gates"]["keyframes"] = d["gates"].get("keyframes") or now()
            d["stage"] = "clips"
            log_event(p, "advanced", stage="clips", why="keyframes settled" + (" (auto-continue)" if d.get("auto_continue") else ""))
        else:
            d["awaiting"] = "keyframe_checkpoint"      # pause: the user reviews the filmstrip first
    if d.get("stage") == "clips" and all_clips_settled(p):
        d["stage"] = "review"
        d.pop("awaiting", None)
        log_event(p, "advanced", stage="review", why="clips settled")
    p.save()
    return d["stage"]


def go_back(p: Project, target: str) -> None:
    """Move to an earlier stage; the caller has already confirmed the invalidation plan."""
    d = p.data
    if stage_index(target) >= stage_index(d["stage"]):
        return
    order = list(GATE_ORDER)
    stage_gate = {"intake": "brief", "script": "script", "voices": "voices", "style": "style", "references": "references", "keyframes": "keyframes"}
    # leaving a gate open again means its approval (and every later one) no longer holds
    start = order.index(stage_gate.get(target, "keyframes")) if target in stage_gate else len(order)
    for g in order[start:]:
        d["gates"][g] = None
    if target == "intake":
        d["brief"]["confirmed"] = False
    d["stage"] = target
    d.pop("awaiting", None)
    log_event(p, "went_back", stage=target)
    p.save()


# ====================================================================== asset records + invalidation
def asset_id(kind: str, key: str) -> str:
    return f"{kind}:{key}"


def shots_using_entity(p: Project, eid: str) -> list[dict]:
    return [s for s in p.data["shots"] if eid in s.get("entities", [])]


def _attempt_status(st: dict, i: int, att: dict) -> str:
    h = (att.get("human") or {}).get("decision")
    if h == "reject":
        return "rejected"
    if att.get("stale"):
        return "stale"
    sel = st["selected"] if st["selected"] is not None else len(st["attempts"]) - 1
    if i == sel and st["status"] == "done":
        return "needs_review" if st.get("unresolved") else "approved"
    return "candidate"


def asset_records(p: Project) -> list[dict]:
    """Every generated image/clip as a flat record: id, type, status, depends_on, model, loras, prompt, seed, attempt, critic, human, path."""
    out = []
    look = ["look_bible"] if p.data.get("look_bible") else []
    for e in p.data.get("entities", []):
        for i, a in enumerate(e["stages"]["keyframe"]["attempts"]):
            if a.get("file"):
                out.append(_rec(f"ref_{e['id']}_v{a['n']}", "reference", _attempt_status(e["stages"]["keyframe"], i, a), look, a))
    for s in p.data["shots"]:
        deps = [f"ref_{eid}" for eid in s.get("entities", [])] + look
        for stage, typ in (("keyframe", "keyframe"), ("video", "clip")):
            st = s["stages"][stage]
            for i, a in enumerate(st["attempts"]):
                if a.get("file"):
                    out.append(_rec(f"{'kf' if stage == 'keyframe' else 'clip'}_{s['id']}_v{a['n']}", typ, _attempt_status(st, i, a),
                                    deps if stage == "keyframe" else deps + [f"kf_{s['id']}"], a))
    for r in p.data.get("styles", {}).get("rounds", []):
        for smp in r.get("samples", []):
            for i, a in enumerate(smp.get("attempts", [])):
                if a.get("file"):
                    out.append(_rec(f"style_{smp['id']}_v{a['n']}", "style", "approved" if p.data.get("styles", {}).get("chosen") == smp["id"] and smp.get("chosen_attempt") == i else "candidate", ["brief"], a))
    return out


def _rec(rid: str, typ: str, status: str, depends: list, a: dict) -> dict:
    rv = a.get("review") or {}
    return {"id": rid, "type": typ, "status": status, "depends_on": depends, "model": a.get("model_id") or a.get("workflow"), "loras": [l["name"] for l in (a.get("loras") or [])],
            "prompt": a.get("prompt"), "seed": a.get("seed"), "attempt": a.get("n"), "critic": {"verdict": rv.get("verdict"), "findings": rv.get("issues", [])},
            "human": a.get("human") or {"decision": "none", "feedback": ""}, "path": a.get("file")}


def estimate_seconds(p: Project, kind: str, count: int = 1, speed_hint: float | None = None) -> float:
    """Rough time for regenerating `count` assets of a kind (measured render times from this project when available, else defaults)."""
    def avg(stage_key: str, default: float) -> float:
        xs = [a["render_s"] for s in p.data["shots"] for a in s["stages"][stage_key]["attempts"] if a.get("render_s")]
        return sum(xs) / len(xs) if xs else default
    if kind == "clip":
        per = avg("video", 80.0) + 45.0           # render + critic (≈6 checks)
    else:
        per = (speed_hint or avg("keyframe", 15.0)) + 30.0   # render + critic
    return per * count


def plan_change(p: Project, change: dict, speed_hint: float | None = None) -> dict:
    """What would this change make stale? -> {stale: [{id,type,shot?}], shots: [...], count, eta_s, notes, needs_choice}. Nothing is modified."""
    t = change.get("type")
    stale: list[dict] = []
    notes: list[str] = []
    needs_choice = False
    shots = p.data["shots"]
    if t in ("edit_shot", "request_change"):
        s = p.shot(change["shot_id"])
        stale = [{"id": f"kf_{s['id']}", "type": "keyframe", "shot": s["id"]}] + ([{"id": f"clip_{s['id']}", "type": "clip", "shot": s["id"]}] if s["kind"] != "image" else [])
        notes.append("regenerate the keyframe first, then the clip")
    elif t == "regenerate_clip":
        stale = [{"id": f"clip_{change['shot_id']}", "type": "clip", "shot": change["shot_id"]}]
        notes.append("the keyframe stays")
    elif t == "regenerate_keyframe":
        s = p.shot(change["shot_id"])
        stale = [{"id": f"kf_{s['id']}", "type": "keyframe", "shot": s["id"]}] + ([{"id": f"clip_{s['id']}", "type": "clip", "shot": s["id"]}] if s["kind"] != "image" else [])
    elif t == "edit_lyric":
        ln = int(change["line"])
        for s in shots:
            if ln in (s.get("lines") or []):                          # each shot remembers the lyric lines it spans: only those are redone
                stale.append({"id": f"kf_{s['id']}", "type": "keyframe", "shot": s["id"]})
                if s["kind"] != "image":
                    stale.append({"id": f"clip_{s['id']}", "type": "clip", "shot": s["id"]})
        notes.append("only the shots that cover this lyric line are redone; every other shot is kept")
    elif t == "edit_section":
        ids = set(change["section_ids"])
        for s in shots:
            if s.get("section") in ids:
                stale.append({"id": f"kf_{s['id']}", "type": "keyframe", "shot": s["id"]})
                if s["kind"] != "image":
                    stale.append({"id": f"clip_{s['id']}", "type": "clip", "shot": s["id"]})
        notes.append("the shots in the changed section(s) are redone; the cut plan is rebuilt for them, everything else is kept")
    elif t == "edit_dialogue":
        sid = change["shot_id"]
        s = p.shot(sid)
        stale = [{"id": f"clip_{sid}", "type": "clip", "shot": sid}] if s and s["kind"] != "image" and s["stages"]["video"]["attempts"] else []
        notes.append("only this line is re-recorded; the shot's clip is made from the speech, so it is redone (and its sound effects with it); every other line and shot is kept")
    elif t == "edit_script":
        ids = set(change["scene_ids"])
        for s in shots:
            if s.get("scene_id") in ids:
                stale.append({"id": f"kf_{s['id']}", "type": "keyframe", "shot": s["id"]})
                if s["kind"] != "image":
                    stale.append({"id": f"clip_{s['id']}", "type": "clip", "shot": s["id"]})
        have = {e["name"].lower() for e in p.data.get("entities", [])}
        new = sorted({c for m in (p.data.get("script") or {}).get("meta", []) if m["scene_id"] in ids for c in m.get("characters", [])
                      for e in [next((b for b in (p.data.get("bible") or {}).get("entries", []) if b["id"] == c), None)] if e and e["name"].lower() not in have})
        notes.append("storyboard shots, keyframes and clips of the edited scenes are redone; everything else is kept")
        if new:
            notes.append("new characters get a reference-image row: " + ", ".join(new))
    elif t in ("swap_reference", "edit_reference"):
        used = shots_using_entity(p, change["entity_id"])
        pick = change.get("shot_ids")
        for s in used:
            if pick is not None and s["id"] not in pick:
                continue
            stale.append({"id": f"kf_{s['id']}", "type": "keyframe", "shot": s["id"]})
            if s["kind"] != "image":
                stale.append({"id": f"clip_{s['id']}", "type": "clip", "shot": s["id"]})
        needs_choice = pick is None and len(used) > 1
        notes.append("the user picks which shots to redo" if needs_choice else "only the selected shots are redone")
    elif t == "change_look":
        stale = [{"id": f"ref_{e['id']}", "type": "reference", "entity": e["id"]} for e in p.data.get("entities", []) if not e.get("user_asset")]
        for s in shots:
            stale.append({"id": f"kf_{s['id']}", "type": "keyframe", "shot": s["id"]})
            if s["kind"] != "image":
                stale.append({"id": f"clip_{s['id']}", "type": "clip", "shot": s["id"]})
        notes.append("reference images, keyframes and clips are all redone; explicit confirmation required")
    elif t == "add_shot":
        notes.append("only the new shot is generated; the look and references are reused")
    elif t in ("delete_shot", "reorder", "trim"):
        notes.append("nothing is regenerated" + ("; the original clip is kept" if t == "trim" else "; only assembly changes"))
    elif t == "mix_change":
        notes.append("only the final mix is re-run from the cached stems; nothing is regenerated")
    elif t == "edit_brief":
        notes.append("the brief only guides later stages; nothing is marked stale")
    else:
        raise ValueError(f"unknown change type {t}")
    n_img = sum(1 for a in stale if a["type"] in ("keyframe", "reference"))
    n_clip = sum(1 for a in stale if a["type"] == "clip")
    eta = estimate_seconds(p, "image", n_img, speed_hint) + estimate_seconds(p, "clip", n_clip)
    return {"change": change, "stale": stale, "count": len(stale), "images": n_img, "clips": n_clip, "eta_s": round(eta), "notes": notes,
            "needs_choice": needs_choice, "requires_confirmation": bool(stale)}


def apply_change(p: Project, change: dict) -> dict:
    """Mark everything that depends on the change `stale` and reset those stages so they can be regenerated (all versions are kept)."""
    plan = plan_change(p, change)
    t = change["type"]
    for a in plan["stale"]:
        if a["type"] == "reference":
            e = p.entity(a["entity"])
            _stale_attempts(e["stages"]["keyframe"])
            p.reset_stage(e, "keyframe")
        else:
            s = p.shot(a["shot"])
            stage = "keyframe" if a["type"] == "keyframe" else "video"
            _stale_attempts(s["stages"][stage])
            p.reset_stage(s, stage)
    p.data["stale"] = sorted({*p.data.get("stale", []), *(a["id"] for a in plan["stale"])})
    if t == "change_look":
        p.data.pop("look", None)
        go_back(p, "style")
    elif t in ("swap_reference", "edit_reference") and plan["stale"]:
        if p.data.get("stage") in ("review", "final", "clips"):
            p.data["stage"] = "keyframes"
            p.data["gates"]["keyframes"] = None
    elif t in ("edit_shot", "request_change", "regenerate_keyframe", "edit_script", "edit_lyric", "edit_section") and p.data.get("stage") in ("review", "final"):
        p.data["stage"] = "keyframes"
        p.data["gates"]["keyframes"] = now()   # keyframes were already approved; only this shot is redone
    elif t == "regenerate_clip" and p.data.get("stage") in ("review", "final"):
        p.data["stage"] = "clips"
    log_event(p, "change_applied", change=change, stale=len(plan["stale"]))
    p.save()
    return plan


def _stale_attempts(st: dict) -> None:
    for a in st["attempts"]:
        if a.get("file") and not (a.get("human") or {}).get("decision") == "reject":
            a["stale"] = True


def clear_stale(p: Project, asset_ids: list[str]) -> None:
    p.data["stale"] = [x for x in p.data.get("stale", []) if x not in asset_ids]


# ====================================================================== job queue (jobs.json): survives crashes and restarts
class JobLog:
    """Generation jobs are written here BEFORE they run, so a restart can resume the queue."""

    def __init__(self, project_dir: Path):
        self.path = project_dir / "jobs.json"

    def load(self) -> list[dict]:
        try:
            return json.loads(self.path.read_text())
        except Exception:
            return []

    def _save(self, jobs: list[dict]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(jobs[-200:], indent=1))
        tmp.replace(self.path)

    def add(self, kind: str, params: dict, est_s: float = 0, base_s: float | None = None, basis: str = "") -> dict:
        jobs = self.load()
        j = {"id": uuid.uuid4().hex[:8], "kind": kind, "params": params, "status": "queued", "created": time.time(), "started": None, "finished": None, "est_s": est_s, "base_s": base_s if base_s is not None else est_s,
             "est_basis": basis, "note": ""}
        jobs.append(j)
        self._save(jobs)
        return j

    def update(self, jid: str, **kw) -> None:
        jobs = self.load()
        for j in jobs:
            if j["id"] == jid:
                j.update(kw)
        self._save(jobs)

    def pending(self) -> list[dict]:
        """Jobs that were queued or running when the app stopped (running ones are re-queued)."""
        return [j for j in self.load() if j["status"] in ("queued", "running", "paused")]

    def requeue_interrupted(self) -> list[dict]:
        jobs = self.load()
        out = []
        for j in jobs:
            if j["status"] == "running":
                j["status"], j["note"] = "queued", "resumed after restart"
            if j["status"] == "queued":
                out.append(j)
        self._save(jobs)
        return out
