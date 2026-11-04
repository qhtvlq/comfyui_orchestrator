"""timeline.json: the one file the mix and assembly are rebuilt from (audio and assembly spec: Mix and assembly).

Every shot in order with pointers to its picture and its audio, plus music placements. A change to one shot only touches what it points at,
and a gain change only needs the final mix step again. This module is pure bookkeeping (no ffmpeg), so it is tested without media.

Project state it reads:
  shot["dialogue"] = [{"line": 31, "file": "audio/speech/line_031.wav", "offset": 0.4, "duration": 2.1, "overlap_ok": false}]   (written by the speech stage)
  shot["sfx"]      = "audio/sfx/shot_014.wav"                                                                              (written by the sound-effects stage)
  p.data["audio"]  = mix settings + the user's music placements (below)
"""
from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING

from .store import Project

AUDIO_DEFAULTS = {
    "loudness_lufs": -14.0,                                                    # web-video target, adjustable per project
    "gains_db": {"dialogue": 0.0, "sfx": -9.0, "music": -12.0},                # dialogue first at the reference level; effects below it; music below both
    "mute": [],                                                                # tracks muted in the review player ("dialogue" | "sfx" | "music")
    "solo": None,
    "keep_model_audio": False,                                                 # the mix uses the approved speech, not what the video model returned
    "duck": {"threshold": 0.01, "ratio": 8.0, "attack_ms": 20.0, "release_ms": 400.0},
    "music": [],                                                               # [{id, name, file, start, end, src_start, gain_db, fade_in, fade_out}]
    "commercial_safe": False,
}
TRACKS = ("dialogue", "sfx", "music")
CUT_FADE = 0.012          # short fades at every cut so clip edges do not click


def audio_state(p: Project) -> dict:
    """Project audio settings with every default filled in (existing projects pick them up without a migration)."""
    a = p.data.setdefault("audio", {})
    for k, v in AUDIO_DEFAULTS.items():
        if k not in a:
            a[k] = copy.deepcopy(v)
    for k, v in AUDIO_DEFAULTS["gains_db"].items():
        a["gains_db"].setdefault(k, v)
    for k, v in AUDIO_DEFAULTS["duck"].items():
        a["duck"].setdefault(k, v)
    return a


def shot_source(p: Project, shot: dict) -> tuple[str | None, bool]:
    """(project-relative file, is_still): the approved clip, or the keyframe held for the shot's duration."""
    if shot["kind"] != "image":
        v = shot["stages"]["video"]
        if v["status"] in ("done", "generated"):
            f = p.final_file(shot, "video")
            if f:
                return f, False
    f = p.final_file(shot, "keyframe")
    return (f, True) if f else (None, True)


def master_entry(p: Project, use_master: bool) -> dict | None:
    """A song or recording the user supplied that drives the film (music-video mode): the master track, no ducking needed unless dialogue is added."""
    m = p.master_audio()
    if not m or not use_master:
        return None
    shots = sorted(p.data["shots"], key=lambda s: s["order"])
    first = shots[0].get("audio_start") if shots else None
    return {"id": "master", "name": m.get("name", "master audio"), "file": m["path"], "start": 0.0, "end": None, "src_start": float(first or 0.0), "gain_db": 0.0,
            "fade_in": 0.0, "fade_out": 0.3, "master": True}


def build_timeline(p: Project, lengths: dict[str, float] | None = None, use_master: bool = False) -> dict:
    """The timeline for the current project state. `lengths` = measured length of each shot's picture (after trim); falls back to the planned duration."""
    a = audio_state(p)
    lengths = lengths or {}
    t = 0.0
    shots = []
    for s in sorted(p.data["shots"], key=lambda s: s["order"]):
        src, still = shot_source(p, s)
        tr = s.get("trim") if not still else None
        length = float(lengths.get(s["id"]) or ((tr[1] - tr[0]) if tr else s.get("duration") or 3.0))
        dlg = [{"line": d.get("line"), "file": d["file"], "offset": float(d.get("offset", 0.0)), "duration": d.get("duration"), "overlap_ok": bool(d.get("overlap_ok"))}
               for d in s.get("dialogue", []) if d.get("file")]
        status = "approved" if s["stages"]["keyframe"]["status"] == "done" and (s["kind"] == "image" or s["stages"]["video"]["status"] == "done") else "pending"
        shots.append({"id": s["id"], "order": s["order"], "video": src, "still": still, "trim": tr, "start": round(t, 3), "length": round(length, 3), "dialogue": dlg,
                      "sfx": s.get("sfx") if "sfx" not in a["mute"] else None, "status": status, "sfx_muted": bool(s.get("sfx_muted"))})
        t += length
    music = [dict(m) for m in a["music"]]
    master = master_entry(p, use_master)
    if master:
        music.insert(0, master)
    return {"fps": int(p.data["settings"].get("fps", 24)), "width": p.canvas()[0], "height": p.canvas()[1], "total": round(t, 3), "shots": shots, "music": music,
            "settings": {"loudness_lufs": a["loudness_lufs"], "gains_db": a["gains_db"], "mute": a["mute"], "solo": a["solo"], "duck": a["duck"], "keep_model_audio": a["keep_model_audio"]}}


def enabled_tracks(a: dict) -> list[str]:
    """Which tracks are heard in the mix: solo wins, otherwise everything not muted."""
    if a.get("solo") in TRACKS:
        return [a["solo"]]
    return [t for t in TRACKS if t not in a.get("mute", [])]


def music_window(m: dict, total: float) -> tuple[float, float]:
    """Where a music placement sits on the timeline: (start, end), end defaulting to the film's end."""
    start = max(0.0, float(m.get("start") or 0.0))
    end = float(m["end"]) if m.get("end") is not None else total
    return start, max(start, min(end, total))


def save(p: Project, tl: dict) -> None:
    (p.dir / "timeline.json").write_text(json.dumps(tl, indent=2))


# ====================================================================== checks that need no model
def check_timeline(p: Project, tl: dict, files_exist=lambda rel: True) -> list[dict]:
    """The structural half of the automatic checks before the user sees a preview: every shot has a picture, dialogue sits inside its shot, no unplanned overlaps,
    and every file the timeline points at exists. Each result: {check, ok, detail, shot?}."""
    out: list[dict] = []
    for s in tl["shots"]:
        if not s["video"] or not files_exist(s["video"]):
            out.append({"check": "shot_has_picture", "ok": False, "shot": s["id"], "detail": "no clip or keyframe for this shot"})
    if not any(not r["ok"] for r in out):
        out.append({"check": "shot_has_picture", "ok": True, "detail": f"{len(tl['shots'])} shots all have a picture"})
    bad_files = [d["file"] for s in tl["shots"] for d in s["dialogue"] if not files_exist(d["file"])] + [s["sfx"] for s in tl["shots"] if s["sfx"] and not files_exist(s["sfx"])] + \
                [m["file"] for m in tl["music"] if not files_exist(m["file"])]
    out.append({"check": "audio_files_exist", "ok": not bad_files, "detail": ("missing: " + ", ".join(bad_files)) if bad_files else "every audio file exists"})
    inside, overlaps = [], []
    abs_lines = []
    for s in tl["shots"]:
        for d in s["dialogue"]:
            dur = d.get("duration")
            if dur is None:
                continue
            if d["offset"] < -1e-6 or d["offset"] + dur > s["length"] + 0.05:
                inside.append(f"line {d['line']} ends {d['offset'] + dur - s['length']:.2f}s after shot {s['id']} ends")
            abs_lines.append((s["start"] + d["offset"], s["start"] + d["offset"] + dur, d))
    for (a0, a1, da), (b0, b1, db) in zip(sorted(abs_lines, key=lambda x: x[0]), sorted(abs_lines, key=lambda x: x[0])[1:]):
        if b0 < a1 - 0.02 and not (da.get("overlap_ok") or db.get("overlap_ok")):
            overlaps.append(f"lines {da['line']} and {db['line']} overlap by {a1 - b0:.2f}s")
    out.append({"check": "dialogue_inside_shot", "ok": not inside, "detail": "; ".join(inside) or "every dialogue line is inside its shot"})
    out.append({"check": "dialogue_no_overlap", "ok": not overlaps, "detail": "; ".join(overlaps) or "no two dialogue lines overlap"})
    return out


def music_collisions(tl: dict, loud: dict[str, list[tuple[float, float]]]) -> list[dict]:
    """Information for the user (not a creative decision): where the loud parts of each music file collide with dialogue. `loud` = {music id: [(start, end) on the timeline]}."""
    lines = [(s["start"] + d["offset"], s["start"] + d["offset"] + float(d.get("duration") or 0)) for s in tl["shots"] for d in s["dialogue"] if d.get("duration")]
    out = []
    for mid, spans in loud.items():
        for (l0, l1) in spans:
            hit = [(max(l0, a), min(l1, b)) for a, b in lines if a < l1 and b > l0]
            if hit:
                out.append({"music": mid, "loud": [round(l0, 2), round(l1, 2)], "dialogue_overlap_s": round(sum(b - a for a, b in hit), 2)})
    return out
