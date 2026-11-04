"""Storyboard for LONG speech audio (an essay, a documentary voice-over): the audio is cut into slots by code, Qwen fills the slots eight at a time.

Why: asking Qwen to plan a whole 18-minute film in one tool-calling turn does not work. The transcript plus the shot list fill its 49 152-token context, and Qwen spends what is left
thinking, so the turn ends with no save_plan call and nothing saved. Here every Qwen call is small and structured (no thinking, no tools); code decides the timing, so the
shots tile the audio from 0 to the end with no gap and no overlap, exactly as musicvideo.py does for a song."""
from __future__ import annotations

import json
from typing import Callable, TYPE_CHECKING

from . import videoprompting
from .writing import ask_qwen

if TYPE_CHECKING:  # pragma: no cover
    from .app import App
    from .store import Project

BATCH = 8                       # slots per Qwen call
TARGET_S = 7.0                  # a slot is closed once it is this long (the shot length: clips are short, cuts keep a documentary moving)

CONCEPT_SCHEMA = {"type": "object", "properties": {
    "title": {"type": "string"}, "logline": {"type": "string", "description": "one sentence: what the visuals are"},
    "entities": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string"}, "type": {"type": "string", "enum": ["character", "location", "prop"]},
        "description": {"type": "string", "description": "rich standalone visual description, 30-60 words: face/build/outfit or architecture/materials or shape/material/markings. No story, no action."}},
        "required": ["name", "type", "description"]}}},
    "required": ["title", "logline", "entities"]}

SHOTS_SCHEMA = {"type": "object", "properties": {"shots": {"type": "array", "items": {"type": "object", "properties": {
    "slot": {"type": "integer"}, "title": {"type": "string"}, "description": {"type": "string", "description": "what happens in this shot, 1-2 sentences"},
    "keyframe_prompt": {"type": "string", "description": "ONE frozen, easily drawn moment: pose, place, framing, light. 25-45 words, no motion, no incidental details"},
    "motion_prompt": {"type": "string", "description": "what moves from that frame; the camera move"},
    "entities": {"type": "array", "items": {"type": "string"}, "description": "names of the entities VISIBLE in the frame (max 3)"}},
    "required": ["slot", "title", "description", "keyframe_prompt", "motion_prompt", "entities"]}}}, "required": ["shots"]}


def lines_of(p: "Project") -> list[dict]:
    tr = p.data.get("transcript") or {}
    return [ln for ln in tr.get("lines") or [] if not ln.get("unwanted") and (ln.get("text") or "").strip()]


def wanted(p: "Project") -> bool:
    """A transcript-driven film too long for one turn: more than ~12 000 characters of transcript (the old path put all of it, as JSON, into one instruction)."""
    from . import refmode
    tr = p.data.get("transcript") or {}
    if p.data.get("music_video") or refmode.is_uploaded(p) or not tr.get("approved") or ((p.data.get("script") or {}).get("meta")):
        return False
    return sum(len(ln["text"]) + 40 for ln in lines_of(p)) > 12000


def make_slots(lines: list[dict], lo: float, hi: float) -> list[dict]:
    """Contiguous slots from 0 to the end of the last line: whole lines are grouped until a slot is about TARGET_S long; a line longer than the clip limit is split into equal parts."""
    slots, cur = [], None
    t = 0.0

    def close():
        nonlocal cur, t
        if cur:
            cur["end"] = max(cur["end"], cur["start"] + 0.5)
            slots.append(cur)
            t = cur["end"]
            cur = None

    for ln in lines:
        end = float(ln["end"])
        if cur is None:
            cur = {"start": t, "end": end, "text": []}
        cur["end"] = end
        cur["text"].append(ln["text"].strip())
        if cur["end"] - cur["start"] >= TARGET_S:
            close()
    close()
    out = []
    for s in slots:                                   # split what is longer than a clip can be, and fold a too-short tail into the slot before it
        length = s["end"] - s["start"]
        n = max(1, -(-length // hi)) if length > hi else 1
        n = int(n)
        for k in range(n):
            a, b = s["start"] + length * k / n, s["start"] + length * (k + 1) / n
            out.append({"start": round(a, 2), "end": round(b, 2), "text": " ".join(s["text"]) + (f" (part {k + 1} of {n})" if n > 1 else "")})
    if len(out) > 1 and out[-1]["end"] - out[-1]["start"] < lo:
        out[-2]["end"] = out[-1]["end"]
        out.pop()
    for i, s in enumerate(out):
        s["idx"], s["length"] = i + 1, round(s["end"] - s["start"], 2)
    return out


async def draft(app: "App", p: "Project", emit: Callable = lambda *a, **k: None) -> dict:
    lines = lines_of(p)
    lo, hi = app.planner._clip_limits(p)
    slots = make_slots(lines, lo, hi)
    look = p.data.get("look_bible") or {}
    brief = p.data.get("brief") or {}
    style = p.data["plan"].get("style", "")
    full = "\n".join(f"[{ln['start']:.0f}-{ln['end']:.0f}s] {ln['text'].strip()}" for ln in lines)
    concept = await ask_qwen(app, ("You direct the B-roll for a voice-over film. The audio is a spoken essay; the pictures illustrate what is being said, one idea after another. Decide the title, the one-sentence concept, "
                                   "and the characters, recurring locations and key props that recur across the film (at most 18; each with a rich standalone visual description, so image models can draw them consistently). "
                                   "Keep a character's design simple and recognisable. Answer in JSON."),
                             f"Project brief:\n{json.dumps(brief)}\n\nApproved look: {look.get('name', '')} {look.get('description', '')}\n\nTRANSCRIPT WITH TIMES:\n{full}", CONCEPT_SCHEMA, 0.4, "storyboard concept")
    ents = concept["entities"][:18]
    ent_names = {e["name"] for e in ents}
    ent_text = "\n".join(f"- {e['name']} ({e['type']}): {e['description'][:140]}" for e in ents)
    made: dict[int, dict] = {}
    notes: list[str] = []
    recent: list[str] = []
    for i in range(0, len(slots), BATCH):
        chunk = slots[i:i + BATCH]
        desc = [{"slot": s["idx"], "seconds": s["length"], "narration": s["text"]} for s in chunk]
        try:
            j = await ask_qwen(app, ("You fill the shot slots of a film whose audio is a spoken essay, in order. Each slot is a fixed length (already cut: do not change it). For every slot write ONE shot that SHOWS what the narration "
                                     "says in that slot, literally and visually (the concept, the example, the joke). keyframe_prompt = a single frozen, easily drawn moment (pose, place, framing, light; 25-45 words; NO motion words like "
                                     "'starts to' or 'about to'; no incidental details); motion_prompt = what moves from that frame and how the camera moves. " + videoprompting.SHORT + " Use only the entities listed; at most 3 are visible "
                                     "per shot, and list only the ones visible. Do not put style words in the prompts (the look is added automatically). Vary the framing (wide, medium, close-up). Write a different picture for every slot."),
                               f"Concept: {concept['logline']}\nTone: {brief.get('tone', '')}\nEntities:\n{ent_text}\n\nThe shots just before this batch (for continuity, do not repeat them):\n" + ("\n".join(recent[-4:]) or "(none: this is the start)")
                               + f"\n\nSLOTS:\n{json.dumps(desc)}", SHOTS_SCHEMA, 0.5, "storyboard shots")
            for sh in j["shots"]:
                if sh["slot"] in {s["idx"] for s in chunk}:
                    made[sh["slot"]] = sh
        except Exception as e:  # noqa: BLE001
            notes.append(f"slots {chunk[0]['idx']}-{chunk[-1]['idx']}: Qwen failed ({e}); placeholders were used")
        for s in chunk:
            if s["idx"] in made:
                recent.append(f"slot {s['idx']}: {made[s['idx']]['keyframe_prompt'][:110]}")
        emit("workflow")
    shots_in = []
    for s in slots:
        m = made.get(s["idx"])
        if not m:
            m = {"title": f"Shot {s['idx']}", "description": s["text"][:140], "keyframe_prompt": f"{concept['logline']}: an illustration of '{s['text'][:120]}'",
                 "motion_prompt": "slow camera drift", "entities": []}
            notes.append(f"slot {s['idx']}: the model gave no shot, a placeholder was used")
        names = [n for n in m.get("entities", []) if n in ent_names][:3]
        shots_in.append({"title": m["title"], "description": m["description"], "kind": "video", "duration": s["length"], "keyframe_prompt": m["keyframe_prompt"], "motion_prompt": m["motion_prompt"],
                         "entities": names, "audio_start": s["start"], "audio_end": s["end"]})
    args = {"title": concept["title"], "logline": concept["logline"], "script": "Voice-over film cut to the supplied audio. " + concept["logline"], "style": style, "entities": ents, "shots": shots_in}
    msg, info = app.planner._save_plan(p, args)
    for sh, s in zip(p.data["shots"], slots):               # code is the authority for timing: the shots tile the audio
        sh["audio_start"], sh["audio_end"], sh["duration"] = s["start"], s["end"], s["length"]
    p.save()
    return {"shots": len(p.data["shots"]), "message": msg, "notes": notes + info.get("notes", [])}
