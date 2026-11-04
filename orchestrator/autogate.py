"""Decision timer for the approval workflow: when the project is waiting on YOU (approve the brief / script / voices, pick a style, pick references, continue to video)
and nothing is running and you do nothing for `auto_answer_s` seconds (default 120), the app makes the choice itself and carries on, so a run never sits waiting forever.

(autoanswer.py does the same for questions the assistant asks in the CHAT; this covers the workflow's own decision points, which are buttons, not questions.)

  * what it picks: the style Qwen recommends (it looks at the samples), the best reference image per item (the critic's verdict, newest round first), and otherwise just
    approves what is on screen. Every automatic decision leaves a note in the chat saying what was chosen and why
  * any click, edit or typing on the project pushes the deadline back; you can hold it for the current decision or fire it now
  * it never counts down while a job is running, the GPU is busy, or a chat question has its own countdown
  * the review of the finished film is NOT on the timer unless you add "review" to `auto_gates` (that is the deliverable)
  * the Generate button of a workflow project does exactly what the timer would do (one step forward through the proper gates), instead of the old one-button pipeline"""
from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

from . import autoanswer, gates, refboard, refmode

if TYPE_CHECKING:  # pragma: no cover
    from .app import App
    from .store import Project

TICK_S = 5.0
MAX_RESUMES = 2          # a shot that keeps failing is not re-rendered forever on the timer; after this many tries it waits for you
DEFAULT_GATES = ["brief", "script", "voices", "style", "references", "keyframes"]


def _jobs_active(p: "Project") -> bool:
    return any(j["status"] in ("queued", "running", "paused") for j in gates.JobLog(p.dir).load())   # a job YOU paused is not 'nothing happening': the timer must not start it again


def _resumes(p: "Project") -> int:
    return int((p.data.get("gate_resumes") or {}).get(p.data.get("stage"), 0))


def _have_files(e: dict) -> bool:
    return gates.reference_chosen(e) or any(c.get("file") for c in refboard.candidates(e)) or bool(refboard.shown_attempt(e))   # the older one-button flow left attempts, not candidates


def waiting_on(app: "App", p: "Project") -> dict | None:
    """What this project is waiting for the user to decide, and what the app would do: {key, gate, summary, action, ...}. None when nothing is waiting (a job is running, the
    GPU is busy, a chat question has its own countdown, or the project is not at a decision)."""
    if not gates.is_gated(p) or app.busy or _jobs_active(p) or autoanswer.pending(p):
        return None
    d, st = p.data, p.data.get("stage")
    if st == "intake":
        b = d["brief"]
        if b.get("premise") and not b.get("confirmed") and d["messages"]:
            return {"gate": "brief", "action": "gate:brief", "summary": "approve the brief as drafted and start on the script"}
    elif st == "script":
        sc, plan = d.get("script") or {}, d.get("audio_plan") or {}
        if sc.get("scenes") or (d.get("transcript") or {}).get("lines") or plan.get("mode") == "as_is":
            what = "use the music as it is" if plan.get("mode") == "as_is" and not sc.get("scenes") else "approve the script" if sc.get("scenes") else "approve the transcript"
            return {"gate": "script", "action": "gate:script", "summary": f"{what} and move on to choosing a style"}
    elif st == "voices":
        lines = (d.get("speech") or {}).get("lines") or []
        if lines and all(l.get("file") for l in lines):
            return {"gate": "voices", "action": "gate:voices", "summary": "approve the voices and speech as they are"}
        return {"gate": "voices", "action": "voices_auto", "summary": "design a voice for each speaker, approve it, and speak the lines"}
    elif st == "style":
        samples = [s for r in (d.get("styles") or {}).get("rounds", []) for s in r.get("samples", []) if any(a.get("file") for a in s.get("attempts", []))]
        if samples:
            return {"gate": "style", "action": "style_auto", "summary": f"pick the style it recommends from the {len(samples)} sample(s) and lock the look"}
        return {"gate": "style", "action": "styles_initial", "summary": "generate the style samples"}
    elif st == "references" and refmode.is_uploaded(p):
        if d["shots"] and d.get("entities") and not refmode.unassigned(p):
            return {"gate": "references", "action": "gate:references", "summary": "approve the references and make the clips straight from your pictures"}
        return None                                              # the user's own pictures: nothing the timer could choose for them
    elif st == "references":
        ents = d.get("entities", [])
        if d["shots"] and not ents:                              # a storyboard that saved shots but no characters/locations (a failed draft): there is nothing to draw, so draft it again
            return {"gate": "references", "action": "storyboard_draft", "summary": "the storyboard has no characters or locations (the earlier draft did not finish), so draft it again"}
        if d["shots"] and ents:                                  # (a project whose every reference is the user's own picture has nothing to draw or choose: it goes straight on)
            if any(not _have_files(e) for e in ents if not e.get("user_asset")):
                return {"gate": "references", "action": "refs_generate", "summary": "generate the reference images (3 options each)"}
            todo = [e for e in d["entities"] if not gates.reference_chosen(e)]
            names = ", ".join(e["name"] for e in todo[:4]) + ("…" if len(todo) > 4 else "")
            return {"gate": "references", "action": "refs_choose_all", "summary": ("pick the best option for " + names + ", then approve the references and render the keyframes") if todo
                    else "approve the references and render the keyframes"}
    elif st == "keyframes":
        if d.get("awaiting") == "keyframe_checkpoint":
            return {"gate": "keyframes", "action": "gate:keyframes", "summary": "continue to the video clips"}
        if not gates.all_keyframes_settled(p) and _resumes(p) < MAX_RESUMES:
            return {"gate": "keyframes", "action": "keyframes_resume", "summary": "finish rendering the keyframes that are not done"}
    elif st == "clips":
        if not gates.all_clips_settled(p) and _resumes(p) < MAX_RESUMES:
            return {"gate": "clips", "action": "clips_resume", "summary": "finish rendering the video clips that are not done"}
    elif st == "review":
        return {"gate": "review", "action": "review_approve", "summary": "approve the review and assemble the final film"}
    return None


def _key(sit: dict, p: "Project") -> str:
    k = f"{p.data.get('stage')}:{sit['action']}"
    if p.data.get("stage") == "style":                 # "wait, I will decide" holds for THESE samples; a new set of samples is a new decision
        k += f":{len((p.data.get('styles') or {}).get('rounds', []))}"
    return k


def allowed(app: "App", sit: dict) -> bool:
    return sit["gate"] in (getattr(app.cfg, "auto_gates", None) or DEFAULT_GATES) or (sit["gate"] == "clips" and "keyframes" in (getattr(app.cfg, "auto_gates", None) or DEFAULT_GATES))


def note(app: "App", p: "Project", text: str, for_model: bool = True) -> None:
    """A visible line in the chat saying what the app did on its own (the planner reads it too, unless for_model is False)."""
    from .store import now
    p.data["messages"].append({"role": "note", "for_model": for_model, "content": text, "t": now()})
    p.save()
    try:
        app.bus(p.id).emit("project")
    except Exception:
        pass


# ---------------------------------------------------------------- the actions
async def perform(app: "App", p: "Project", sit: dict, why: str) -> str:
    """Do the step. `why` = what to tell the user ('No decision in 2 minutes' / 'you pressed Generate'). Returns a one-line description of what happened."""
    pid, act = p.id, sit["action"]
    p.data["pending_gate"] = None
    p.data.pop("gate_hold", None)
    if act.startswith("gate:"):
        await app.gate_runner(pid, act.split(":", 1)[1])
        out = sit["summary"]
    elif act == "refs_choose_all":
        picked = []
        for e in p.data["entities"]:
            if gates.reference_chosen(e) or e.get("user_asset"):
                continue
            c = refboard.best_candidate(e)
            if not c and refboard.shown_attempt(e):
                refboard.adopt_attempt(p, e)
                picked.append(f"{e['name']} (the image already shown)")
                continue
            if c:
                refboard.choose(p, e["id"], c["id"])
                picked.append(f"{e['name']} (option {c.get('n', '?')}{', flagged by the critic' if c.get('flagged') else ''})")
        await app.gate_runner(pid, "references")
        out = ("picked " + "; ".join(picked) + ". " if picked else "") + "Approved the references; rendering the keyframes next"
    elif act == "storyboard_draft":
        app.jobq.enqueue(pid, "storyboard_draft", {})
        out = "drafting the storyboard again"
    elif act == "refs_generate":
        app.jobq.enqueue(pid, "refs_generate", {"entity_ids": None})
        out = "generating the reference images"
    elif act == "style_auto":
        app.jobq.enqueue(pid, "style_auto", {})
        out = "choosing the style it recommends (it will say which and why)"
    elif act == "styles_initial":
        app.jobq.enqueue(pid, "styles_initial", {"n": 4})
        out = "generating the style samples"
    elif act == "voices_auto":
        app.jobq.enqueue(pid, "voices_auto", {})
        out = "casting a voice per speaker and speaking the lines"
    elif act in ("keyframes_resume", "clips_resume"):
        r = p.data.setdefault("gate_resumes", {})
        r[p.data["stage"]] = r.get(p.data["stage"], 0) + 1
        p.save()
        app.jobq.enqueue(pid, "keyframes" if act == "keyframes_resume" else "clips", {})
        out = "rendering the remaining " + ("keyframes" if act == "keyframes_resume" else "video clips")
    elif act == "review_approve":
        app.jobq.enqueue(pid, "assemble", {})
        out = "assembling the final film"
    else:
        raise ValueError(f"unknown action {act}")
    note(app, p, f"⏱ {why}, so I went ahead: {out}.")
    return out


# ---------------------------------------------------------------- the watcher
def pending(p: "Project") -> dict | None:
    return p.data.get("pending_gate")


def tick(app: "App", p: "Project") -> dict | None:
    """One look at one project. Starts / keeps / clears its countdown. Returns the situation whose time is up (for the caller to perform), else None."""
    secs = int(getattr(app.cfg, "auto_answer_s", 0) or 0)
    sit = waiting_on(app, p) if secs > 0 else None
    pg = pending(p)
    if not sit or not allowed(app, sit):
        if pg:
            p.data["pending_gate"] = None
            p.save()
            app.bus(p.id).emit("project")
        return None
    key = _key(sit, p)
    if p.data.get("gate_hold") == key:
        return None                                              # the user said "wait, I'll decide" for this decision
    if p.data.get("gate_hold"):
        p.data.pop("gate_hold")                                  # a different decision now: the hold no longer applies
    if not pg or pg["key"] != key:
        p.data["pending_gate"] = {"key": key, "gate": sit["gate"], "action": sit["action"], "summary": sit["summary"], "secs": secs, "deadline": time.time() + secs}
        p.save()
        app.bus(p.id).emit("project")
        return None
    if pg["deadline"] <= time.time():
        return sit
    return None


def touch(app: "App", pid: str) -> None:
    """The user did something on this project: give them the full wait again."""
    try:
        p = app.store.get(pid)
    except KeyError:
        return
    pg = pending(p)
    if pg:
        pg["deadline"] = max(pg["deadline"], time.time() + int(pg.get("secs") or 120))
        p.save()


def hold(app: "App", p: "Project") -> bool:
    pg = pending(p)
    if not pg:
        return False
    p.data["gate_hold"] = pg["key"]
    p.data["pending_gate"] = None
    p.save()
    app.bus(p.id).emit("project")
    return True


def go_now(p: "Project") -> bool:
    pg = pending(p)
    if not pg:
        return False
    pg["deadline"] = 0.0
    p.save()
    return True


async def loop(app: "App") -> None:
    while True:
        try:
            await asyncio.sleep(TICK_S)
            if app.pause.paused:
                continue
            for s in app.store.list():
                p = app.store.get(s["id"])
                due = tick(app, p)
                if due:
                    secs = int(pending(p)["secs"]) if pending(p) else 120
                    try:
                        await perform(app, p, due, f"No decision in {secs // 60} minute{'s' if secs // 60 != 1 else ''}" if secs % 60 == 0 else f"No decision in {secs} seconds")
                    except Exception as e:  # noqa: BLE001 - never retry the same failing step every few seconds: hold it and say why
                        p.data["gate_hold"] = _key(due, p)
                        p.data["pending_gate"] = None
                        p.save()
                        note(app, p, f"⚠ I tried to go ahead on my own ({due['summary']}) but could not: {e}. Waiting for you.")
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            print(f"[autogate] {type(e).__name__}: {e}")
