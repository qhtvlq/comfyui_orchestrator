"""Rewind: go back to an earlier step and throw away everything made after it, so you can start that step over (e.g. you reach the references and realise you do not like the style).

  what each target keeps and removes (the step you rewind TO stays open, with its own work still on screen):
    style       keeps the style samples you were shown (pick another, or make new ones); removes the chosen look, the storyboard (shots + reference list), references, keyframes, clips, the film
    references  keeps the storyboard and the reference options; removes your reference picks, keyframes, clips, the film
    keyframes   keeps the storyboard and the chosen references; removes keyframes, clips, the film
    clips       keeps the keyframes; removes the clips and the film
    review      keeps the clips; removes the finished film
  Nothing is deleted outright: removed files are moved into the project's `rewound/<date-time>/` folder (delete that folder to get the disk space back).
  Earlier steps (brief, script, voices) are never touched."""
from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING

from . import autogate, autoanswer, gates
from .store import new_stage, now

if TYPE_CHECKING:  # pragma: no cover
    from .store import Project

TARGETS = ["style", "references", "keyframes", "clips", "review"]
LABEL = {"style": "the style", "references": "the references", "keyframes": "the keyframes", "clips": "the video clips", "review": "the review"}


def _n_files(st: dict) -> int:
    return sum(1 for a in st.get("attempts", []) if a.get("file"))


def plan(p: "Project", target: str) -> dict:
    d = p.data
    if not gates.is_gated(p):
        raise ValueError("only projects with the step-by-step workflow can be rewound")
    if target not in TARGETS:
        raise ValueError(f"cannot rewind to '{target}' (choose one of: {', '.join(TARGETS)})")
    if gates.stage_index(target) >= gates.stage_index(d["stage"]):
        raise ValueError(f"the project is at '{d['stage']}': you can only go back to an earlier step")
    ti = gates.STAGES.index(target)
    shots = d.get("shots", [])
    items: list[str] = []
    keeps: list[str] = []
    if target == "style":
        n_ref = sum(sum(1 for c in (e.get("candidates") or []) if c.get("file")) for e in d.get("entities", []))
        if d.get("look_bible"):
            items.append("the chosen style (the look that every image is drawn in)")
        items.append(f"the storyboard: {len(shots)} shot{'s' if len(shots) != 1 else ''} and {len(d.get('entities', []))} reference item{'s' if len(d.get('entities', [])) != 1 else ''}")
        if n_ref:
            items.append(f"{n_ref} reference image{'s' if n_ref != 1 else ''}")
        keeps.append("the style samples you were shown (pick one again, or make new ones)")
    elif target == "references":
        n_pick = sum(1 for e in d.get("entities", []) if not e.get("user_asset") and gates.reference_chosen(e))
        if n_pick:
            items.append(f"your reference choices ({n_pick}); the options themselves stay")
        keeps.append("the storyboard and every reference option")
    n_kf = sum(_n_files(s["stages"]["keyframe"]) for s in shots) if ti <= 5 else 0
    n_clip = sum(_n_files(s["stages"]["video"]) for s in shots) if ti <= 6 else 0
    if target in ("references", "keyframes") and n_kf:
        items.append(f"{n_kf} keyframe image{'s' if n_kf != 1 else ''}")
    if target in ("references", "keyframes", "clips") and n_clip:
        items.append(f"{n_clip} video clip{'s' if n_clip != 1 else ''}")
    if target == "keyframes":
        keeps.append("the storyboard and the chosen references")
    if target == "clips":
        keeps.append("the keyframes")
    if target == "review":
        keeps.append("the clips")
    if d.get("final") or (p.dir / "output").is_dir() and any((p.dir / "output").iterdir()):
        items.append("the assembled film and its review")
    return {"target": target, "label": LABEL[target], "removes": items, "keeps": keeps, "needs_confirmation": True,
            "note": "Removed files are moved to the project's rewound/ folder, not erased. Queued jobs for this project are cancelled."}


def _move(p: "Project", rel: str, trash: Path) -> bool:
    src = p.dir / rel
    if not src.exists():
        return False
    dst = trash / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return True


def _reset_shots(p: "Project", trash: Path, video_only: bool) -> None:
    for s in p.data.get("shots", []):
        d = p.dir / "shots" / s["id"]
        if d.is_dir():
            if video_only:
                for f in d.iterdir():
                    if f.is_file() and not f.name.startswith("keyframe"):
                        _move(p, f"shots/{s['id']}/{f.name}", trash)
            else:
                _move(p, f"shots/{s['id']}", trash)
        s["stages"]["video"] = new_stage()
        if not video_only:
            s["stages"]["keyframe"] = new_stage()


def apply(app, p: "Project", target: str) -> dict:
    """Do the rewind. The caller has checked that nothing is running and that the user confirmed."""
    res = plan(p, target)
    d = p.data
    trash = p.dir / "rewound" / time.strftime("%Y%m%d-%H%M%S")
    ti = gates.STAGES.index(target)
    # everything queued for this project is for work that no longer exists
    jl = gates.JobLog(p.dir)
    for j in jl.load():
        if j["status"] in ("queued", "paused", "running"):
            jl.update(j["id"], status="cancelled", note=f"cancelled: rewound to {LABEL[target]}", finished=time.time())
    autoanswer.cancel(app, p)
    # the film and its review
    for rel in [f"output/{f.name}" for f in (p.dir / "output").iterdir()] if (p.dir / "output").is_dir() else []:
        _move(p, rel, trash)
    d["final"], d["final_review"] = None, None
    d.pop("escalation", None)
    if target == "style":
        for rel in ("shots", "entities", "look_bible.json"):
            _move(p, rel, trash)
        d["shots"], d["entities"] = [], []
        d.pop("look_bible", None)
        d.pop("look", None)
        d.setdefault("styles", {})["chosen"] = None
    elif target in ("references", "keyframes"):
        _reset_shots(p, trash, video_only=False)
        if target == "references":
            for e in d.get("entities", []):
                if not e.get("user_asset"):
                    e["stages"]["keyframe"] = new_stage()
                    e.pop("chosen", None)
    elif target == "clips":
        _reset_shots(p, trash, video_only=True)
    for k in ("awaiting", "gate_hold"):
        d.pop(k, None)
    d["pending_gate"], d["pending_question"] = None, None
    d["gate_resumes"], d["stale"] = {}, []
    gates.go_back(p, target)                                   # reopens this step's approval and every later one, and sets the stage
    d["gates"]["keyframes"] = d["gates"].get("keyframes") if target in ("clips", "review") else None
    if target in ("clips", "review") and not d["gates"]["keyframes"]:
        d["gates"]["keyframes"] = now()
    gates.log_event(p, "rewound", stage=target)
    p.save()
    try:                                                       # you went back to decide for yourself: the 2-minute timer must not pick for you
        sit = autogate.waiting_on(app, p)
        if sit:
            d["gate_hold"] = autogate._key(sit, p)
    except Exception:  # noqa: BLE001
        pass
    autogate.note(app, p, f"↩ Rewound to {LABEL[target]}: " + ("; ".join(res["removes"]) or "nothing needed removing") + " removed. "
                  + ("The decision timer is on hold: continue when you are ready." if d.get("gate_hold") else ""))
    return res
