"""Music-video mode, part 2: the song drives the edit (audio and assembly spec: Music-video mode).

  1. the lyrics are transcribed or aligned (transcripts.py)                        4. the song stays the MASTER audio track; sound effects are optional and quiet by
  2. the song map: sections, beats, bars (songmap.py)                                 default, and no speech is generated unless the project asks for it
  3. Qwen proposes the shot list against the sections: shot lengths follow the beats (code does the timing), a repeated section reuses its first occurrence's
     visual motif with variation

Timing is decided by code, never by the language model: each shot gets `audio_start`, `audio_end` and `duration` straight from the cut plan, so the shots tile the
whole song with no gap and no overlap. Qwen decides what is SEEN: the concept and references, then the content of each slot, section by section in order.

Changing a lyric line invalidates only the shots that cover it (`edit_lyric` in gates.plan_change): each shot remembers the lyric lines it spans."""
from __future__ import annotations

import asyncio
import json
from typing import Callable, TYPE_CHECKING

from . import songmap as SM, videoprompting
from .store import Project

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

CONCEPT_SCHEMA = {"type": "object", "properties": {
    "title": {"type": "string"}, "logline": {"type": "string", "description": "what the video is about, in the song's own terms"},
    "entities": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "type": {"type": "string", "enum": ["character", "location", "prop"]},
                                                                             "description": {"type": "string", "description": "rich standalone visual description, 30-70 words"}}, "required": ["name", "type", "description"]}},
    "motifs": {"type": "array", "items": {"type": "object", "properties": {"label": {"type": "string", "description": "a section kind: intro, verse, pre-chorus, chorus, bridge, instrumental, outro"},
                                                                           "motif": {"type": "string", "description": "the visual idea that section kind keeps returning to"}}, "required": ["label", "motif"]}}},
    "required": ["title", "logline", "entities", "motifs"]}
SLOTS_SCHEMA = {"type": "object", "properties": {"shots": {"type": "array", "items": {"type": "object", "properties": {
    "slot": {"type": "integer"}, "title": {"type": "string"}, "description": {"type": "string", "description": "what happens in this shot, 1-2 sentences"},
    "kind": {"type": "string", "enum": ["video", "lipsync"], "description": "lipsync = a character on screen sings these words (only for slots marked sing); video = everything else"},
    "keyframe_prompt": {"type": "string", "description": "ONE frozen, easily drawn moment: pose, place, framing, light. 25-50 words, no motion, no incidental details"},
    "motion_prompt": {"type": "string", "description": "what moves from that frame, timed to the music; camera move"},
    "entities": {"type": "array", "items": {"type": "string"}, "description": "names of the entities VISIBLE in the frame (max 3)"}},
    "required": ["slot", "title", "description", "kind", "keyframe_prompt", "motion_prompt", "entities"]}}}, "required": ["shots"]}


def is_instrumental(p: Project) -> bool:
    return (p.data.get("audio_plan") or {}).get("mode") == "as_is" or not transcript_lines(p)


def lyric_text(p: Project) -> str:
    if is_instrumental(p):
        return "(instrumental music: there are no lyrics)"
    t = p.data.get("transcript") or {}
    return "\n".join(f"[{ln['start']:.1f}-{ln['end']:.1f}]{' (' + ln['section'] + ')' if ln.get('section') else ''} {ln['text']}" for ln in t.get("lines", []) if not ln.get("unwanted"))


def transcript_lines(p: Project) -> list[dict]:
    return [ln for ln in (p.data.get("transcript") or {}).get("lines", []) if not ln.get("unwanted")]


async def ensure_map(app: "App", p: Project, force: bool = False) -> dict:
    """The song map from the master audio and the transcript (user edits to the sections are kept unless `force`)."""
    old = p.data.get("songmap")
    a = p.master_audio()
    if not a:
        raise ValueError("there is no audio: music-video mode needs the song")
    lo, hi = app.planner._clip_limits(p)
    lines = transcript_lines(p)
    if old and old.get("edited") and not force:                      # keep the user's sections; only the cut plan is rebuilt
        old["slots"] = SM.plan_slots(old["sections"], old["bars"], old["duration"], lo, hi, lines, features=old)
        sm = old
    else:
        sm = await asyncio.get_running_loop().run_in_executor(None, lambda: SM.analyze(p.abs(a["path"]), lines, lo, hi))
        sm["instrumental"] = not lines
    p.data["songmap"] = sm
    SM.save(p.dir, sm)
    p.save()
    return sm


def set_mode(p: Project, enabled: bool) -> None:
    """Music-video mode on/off. On: the song is the master track and sound effects start quiet (they are optional here)."""
    from . import timeline as tlm
    p.data["music_video"] = bool(enabled)
    if enabled:
        a = tlm.audio_state(p)
        if a["gains_db"].get("sfx") == tlm.AUDIO_DEFAULTS["gains_db"]["sfx"]:
            a["gains_db"]["sfx"] = -18.0                       # optional and quiet by default
        if a["gains_db"].get("music") == tlm.AUDIO_DEFAULTS["gains_db"]["music"]:
            a["gains_db"]["music"] = 0.0                       # the song IS the film's sound: full level, not tucked under dialogue that is not there
    p.save()


async def draft(app: "App", p: Project, emit: Callable = lambda *a, **k: None) -> dict:
    """Propose the whole shot list against the song map and save it through the normal planner path (same entities, same shot fields)."""
    from .writing import ask_qwen
    sm = await ensure_map(app, p)
    slots = sm["slots"]
    secs = {s["id"]: s for s in sm["sections"]}
    lines = transcript_lines(p)
    by_id = {ln["id"]: ln for ln in lines}
    look = p.data.get("look_bible") or {}
    instr = is_instrumental(p)
    concept = await ask_qwen(app, ("You direct a music video for INSTRUMENTAL music: there are no lyrics, so the visuals follow the music's mood, tempo and energy and the user's brief. " if instr else "") +
                                  "You direct a music video. The SONG drives everything: pick a concept that fits the lyrics and the mood, the characters, locations and props that recur "
                                  "(each with a rich standalone visual description, so image models can draw them consistently), and one visual motif per kind of song section "
                                  "(verses, choruses, bridge, ...) that the video keeps returning to. Answer in JSON.",
                             f"Project brief:\n{json.dumps(p.data.get('brief'))}\n\nApproved look: {look.get('name', '')} {look.get('description', '')}\n\nLYRICS WITH TIMES:\n{lyric_text(p)}\n\n"
                             f"TEMPO: {sm['tempo']:.0f} bpm\nSECTIONS: " + "; ".join(f"{s['name']} ({s['label']}, {s['start']:.0f}-{s['end']:.0f}s, energy {s.get('energy', 0.5):.1f})" for s in sm["sections"]), CONCEPT_SCHEMA, 0.4, "music video concept")
    motif = {m["label"]: m["motif"] for m in concept["motifs"]}
    ents = concept["entities"]
    ent_text = "\n".join(f"- {e['name']} ({e['type']}): {e['description'][:140]}" for e in ents)
    made: dict[int, dict] = {}                                   # slot idx -> filled shot
    by_section: dict[str, list[dict]] = {}
    chars = {e["name"] for e in ents if e["type"] == "character"}
    from . import refmode
    no_sing = refmode.is_uploaded(p)                             # uploaded pictures only: nothing can be lip-synced, so no shot is planned as singing
    sing_budget = {}                                             # lip-sync on at most about half of the sung slots, so there is room for cutaways
    for i in range(0, len(slots), 8):
        chunk = slots[i:i + 8]
        desc = []
        for s in chunk:
            sec = secs[s["section"]]
            ls = [by_id[x] for x in s["lines"] if x in by_id]
            first = sec.get("repeat_of")
            prev = [f"slot {m['slot']}: {m['keyframe_prompt'][:110]}" for m in by_section.get(first, [])][:4] if first else []
            desc.append({"slot": s["idx"], "section": f"{sec['name']} ({sec['label']}, occurrence {sec['occurrence']})", "seconds": s["length"], "sing": s["sing"],
                         "lyrics": [l["text"] for l in ls], "motif": motif.get(sec["label"], ""), "first_occurrence_shots": prev})
        j = await ask_qwen(app, "You fill the shot slots of a music video, in order. Each slot is a fixed length (already cut on the beat: do not change it). For every slot write ONE shot: "
                                "keyframe_prompt = a single frozen, easily drawn moment (pose, place, framing, light; 25-50 words; NO motion words like 'starts to' or 'about to'; no incidental details); "
                                "motion_prompt = what moves from that frame and how the camera moves, timed to the music. " + videoprompting.SHORT + " Use only the entities listed; at most 3 are visible per shot. "
                                "A section that REPEATS (its `first_occurrence_shots` are given) keeps the same locations, props and motif but varies the framing, angle and action, so the "
                                "audience recognises the return. kind = lipsync ONLY when `sing` is true and a character is on screen singing those words; use it for roughly half of the sung "
                                "slots and give the others to cutaways and performance details. " + ("NOBODY is shown singing in this video: kind is ALWAYS 'video' (never lipsync); show the story, the places and the objects the lyrics are about. " if no_sing else "") + "Answer in JSON.",
                           f"Concept: {concept['logline']}\nEntities:\n{ent_text}\n\nSLOTS:\n{json.dumps(desc)}", SLOTS_SCHEMA, 0.4, "music video shots")
        for sh in j["shots"]:
            if sh["slot"] in {s["idx"] for s in chunk}:
                made[sh["slot"]] = sh
        for s in chunk:
            by_section.setdefault(s["section"], [])
            if s["idx"] in made:
                by_section[s["section"]].append(made[s["idx"]])
        emit("workflow")
    # code is the authority for timing and for what lip-sync is allowed to be
    shots_in, notes = [], []
    singing_so_far = 0
    for s in slots:
        m = made.get(s["idx"])
        if not m:
            m = {"slot": s["idx"], "title": f"{secs[s['section']]['name']} {s['idx']}", "description": "", "kind": "video", "keyframe_prompt": f"{concept['logline']}, {secs[s['section']]['label']} moment",
                 "motion_prompt": "slow camera drift in time with the music", "entities": []}
            notes.append(f"slot {s['idx']}: the model gave no shot, a placeholder was used")
        names = [n for n in m["entities"] if n in {e["name"] for e in ents}][:3]
        kind = m["kind"]
        if kind == "lipsync" and (no_sing or not (s["sing"] and any(n in chars for n in names))):
            kind = "video"
        singing_so_far += kind == "lipsync"
        shots_in.append({"title": m["title"], "description": m["description"], "kind": kind, "duration": s["length"], "keyframe_prompt": m["keyframe_prompt"], "motion_prompt": m["motion_prompt"],
                         "entities": names, "audio_start": s["start"], "audio_end": s["end"]})
    # lip-sync is capped in code (the prompt only asks): at most ~55% of the sung slots, the rest become cutaways. Keep the ones that matter most: choruses first, then the
    # slots where the singing covers the most time.
    sung = [s for s in slots if s["sing"]]
    limit = -(-55 * len(sung) // 100)
    lip = [i for i, sh in enumerate(shots_in) if sh["kind"] == "lipsync"]
    if len(lip) > limit:
        cover = {s["idx"]: sum(min(by_id[x]["end"], s["end"]) - max(by_id[x]["start"], s["start"]) for x in s["lines"] if x in by_id) for s in slots}
        rank = sorted(lip, key=lambda i: (secs[slots[i]["section"]]["label"] != "chorus", -cover[slots[i]["idx"]], i))
        for i in rank[limit:]:
            shots_in[i]["kind"] = "video"
        notes.append(f"lip-sync limited to {limit} of {len(sung)} sung shots (the others are cutaways); {len(lip) - limit} were changed to plain video")
        singing_so_far = limit
    args = {"title": concept["title"], "logline": concept["logline"], "script": f"Music video for the supplied song ({sm['tempo']:.0f} bpm). " + concept["logline"], "style": p.data["plan"].get("style", ""),
            "entities": ents, "shots": shots_in}
    msg, info = app.planner._save_plan(p, args)
    for sh, s in zip(p.data["shots"], slots):
        sh["section"], sh["slot"], sh["lines"] = s["section"], s["idx"], s["lines"]
        sh["audio_start"], sh["audio_end"], sh["duration"] = s["start"], s["end"], s["length"]
    set_mode(p, True)
    p.save()
    return {"shots": len(p.data["shots"]), "sing": singing_so_far, "message": msg, "notes": notes + info.get("notes", [])}
