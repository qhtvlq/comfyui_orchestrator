"""Speech for a project (audio and assembly spec: Voices and speech).

  lines      the dialogue and narration of the approved script (scenes.json), one record per line, keeping the ORIGINAL text for subtitles and the bible
  spoken     a separate spoken-form copy for the TTS model (numbers, dates, currency, abbreviations by code; ambiguous numbers and names asked of Qwen once)
  generate   every line is spoken through its character's saved voice, then LISTENED TO: Whisper transcribes it and the words are compared with the spoken form
  retry      a failing line changes ONE thing and tries again (a different seed, or a respelling of the word that went wrong), at most 4 attempts, then the best take
             is kept and flagged `needs_review`. Only the failed line is re-recorded; the other lines are never touched
  place      after the storyboard exists: each line is assigned to a shot, the shot's length follows the speech, and a shot where the speaker is on screen gets the
             approved speech file for the video model's lip-sync (the mix uses this file, not any audio the video model returns)

Work is batched by model: all TTS lines, then unload; all Whisper checks; then Qwen for the few respellings that are needed."""
from __future__ import annotations

import asyncio
import difflib
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable, TYPE_CHECKING

from . import gates, listener as L, spoken as S, tts, voices
from .store import Project, now

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

MAX_ATTEMPTS = 4
WER_OK = 0.10
LEAD_IN, GAP, TAIL = 0.35, 0.35, 0.5          # seconds around lines inside a shot
DECISION_SCHEMA = {"type": "object", "properties": {"decisions": {"type": "array", "items": {"type": "object", "properties": {"text": {"type": "string"}, "is_year": {"type": "boolean"}}, "required": ["text", "is_year"]}}}, "required": ["decisions"]}
RESPELL_SCHEMA = {"type": "object", "properties": {"respellings": {"type": "array", "items": {"type": "object", "properties": {"word": {"type": "string"}, "respelling": {"type": "string"}}, "required": ["word", "respelling"]}}}, "required": ["respellings"]}
ASSIGN_SCHEMA = {"type": "object", "properties": {"assignments": {"type": "array", "items": {"type": "object", "properties": {
    "line": {"type": "integer"}, "shot_id": {"type": "string"}, "on_screen": {"type": "boolean"}}, "required": ["line", "shot_id", "on_screen"]}}}, "required": ["assignments"]}


def state(p: Project) -> dict:
    s = p.data.setdefault("speech", {})
    s.setdefault("lines", [])
    s.setdefault("cast", {})
    s.setdefault("years", {})
    s.setdefault("status", "idle")
    s.setdefault("notes", [])
    return s


def pron_file(p: Project) -> Path:
    return p.dir / "voices" / "pronunciations.json"


def pron(p: Project) -> dict[str, str]:
    try:
        return json.loads(pron_file(p).read_text())
    except Exception:
        return {}


def save_pron(p: Project, d: dict[str, str]) -> None:
    pron_file(p).parent.mkdir(parents=True, exist_ok=True)
    pron_file(p).write_text(json.dumps(d, indent=2, ensure_ascii=False))


# ====================================================================== the lines
def sync_lines(p: Project) -> list[dict]:
    """Dialogue lines from the approved script. Re-running keeps every line whose speaker and text did not change (its audio is still good); changed or new
    lines become pending (changed ones are marked stale so the shot's clip is re-made)."""
    s = state(p)
    old = {(l["scene_id"], l["speaker"], l["text"]): l for l in s["lines"]}
    out, n = [], 0
    for m in (p.data.get("script") or {}).get("meta") or []:
        for d in m.get("dialogue", []):
            n += 1
            key = (m["scene_id"], d["speaker"], d["text"])
            if key in old:
                l = dict(old[key])
                l["line"] = n
            else:
                l = {"line": n, "scene_id": m["scene_id"], "speaker": d["speaker"], "text": d["text"], "spoken": None, "status": "pending", "file": None, "duration": None, "wer": None,
                     "attempts": [], "shot_id": None, "on_screen": None, "voice": None}
            out.append(l)
    s["lines"] = out
    p.save()
    return out


def speakers(p: Project) -> list[dict]:
    s = state(p)
    out: dict[str, int] = {}
    for l in s["lines"]:
        out[l["speaker"]] = out.get(l["speaker"], 0) + 1
    return [{"speaker": k, "lines": v, "voice": s["cast"].get(k)} for k, v in out.items()]


def needs_speech(p: Project) -> bool:
    """A project needs generated speech when its script has dialogue and no audio was supplied."""
    return bool(sync_lines(p)) and not p.master_audio() and not (p.data.get("transcript") or {}).get("lines")


def cast_problems(p: Project) -> list[str]:
    s = state(p)
    bad = []
    for sp in speakers(p):
        vid = s["cast"].get(sp["speaker"])
        try:
            rec = voices.get(vid) if vid else None
        except KeyError:
            rec = None
        if not rec:
            bad.append(f"{sp['speaker']}: no voice chosen")
        elif not rec.get("approved"):
            bad.append(f"{sp['speaker']}: the sample line for voice {rec['voice_id']} is not approved yet")
    return bad


def suggest_cast(p: Project) -> dict[str, list[str]]:
    lib = voices.list_voices()
    return {sp["speaker"]: [v["voice_id"] for v in lib if v["character"] == voices.slug(sp["speaker"])] for sp in speakers(p)}


# ====================================================================== spoken form (code first, Qwen for what code cannot know)
def spoken_text(p: Project, text: str) -> str:
    return S.spoken_form(text, state(p)["years"], pron(p))


def refresh_spoken(p: Project) -> None:
    for l in state(p)["lines"]:
        l["spoken"] = spoken_text(p, l["text"])
    p.save()


async def prepare(app: "App", p: Project) -> dict:
    """Ask Qwen only what code cannot know: is an ambiguous number a year or a quantity, and how to respell the character names so the TTS says them right.
    Every respelling is saved in voices/pronunciations.json, so a name fixed once stays fixed."""
    from .writing import ask_qwen
    s = state(p)
    amb: dict[str, str] = {}
    for l in s["lines"]:
        for a in S.ambiguous(l["text"]):
            amb.setdefault(a["text"], l["text"])
    amb = {k: v for k, v in amb.items() if k not in s["years"]}
    if amb:
        j = await ask_qwen(app, "For each 4-digit number decide whether it is read as a YEAR (nineteen ninety-eight) or as a plain quantity (one thousand nine hundred ninety-eight). Answer in JSON.",
                           "\n".join(f'{k}: "{v}"' for k, v in amb.items()), DECISION_SCHEMA, 0.0, "spoken form")
        for d in j["decisions"]:
            s["years"][d["text"]] = bool(d["is_year"])
    names = {e["name"] for e in (p.data.get("bible") or {}).get("entries", []) if e["type"] == "character"} | {sp["speaker"].title() for sp in speakers(p)}
    have = pron(p)
    todo = sorted(n for n in names if n not in have and n.lower() not in {k.lower() for k in have})
    if todo:
        j = await ask_qwen(app, "You prepare names for a US-English text-to-speech engine. For each name, give a respelling ONLY if its spelling is likely to be mispronounced (an unusual name, an "
                                "invented word); otherwise return the name unchanged. Respellings use plain letters and hyphens, e.g. 'Siobhan' -> 'Shi-vawn'. Answer in JSON.",
                           "Names: " + ", ".join(todo), RESPELL_SCHEMA, 0.0, "pronunciations")
        have = {**have, **{r["word"]: r["respelling"] for r in j["respellings"] if r["respelling"].strip() and r["respelling"].strip().lower() != r["word"].lower()}}
        save_pron(p, have)
    refresh_spoken(p)
    return {"years": s["years"], "pronunciations": pron(p)}


# ====================================================================== generate + listen + retry
def _tokens_off(spoken: str, heard: str) -> list[str]:
    """Spoken-form words that the listener did not hear (the evidence for a respelling)."""
    a, b = L.tokens(spoken), L.tokens(S.spoken_form(heard))
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    off = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "delete"):
            off += a[i1:i2]
    return off


def _speed(p_in: Path, p_out: Path, speed: float) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(p_in), "-af", f"atempo={speed:.3f}", str(p_out)], check=True)


async def generate(app: "App", p: Project, line_ids: list[int] | None = None, emit: Callable = lambda *a, **k: None) -> dict:
    """Speak every pending line (or just `line_ids`), check each by listening, retry failures one change at a time, keep the best take after 4 attempts."""
    import soundfile as sf
    s = state(p)
    probs = cast_problems(p)
    if probs:
        raise ValueError("choose and approve a voice for every speaker first: " + "; ".join(probs))
    if not any(l["spoken"] for l in s["lines"]):
        refresh_spoken(p)
    lines = [l for l in s["lines"] if (line_ids is None and l["status"] in ("pending", "stale")) or (line_ids is not None and l["line"] in line_ids)]
    for l in lines:
        l["status"], l["spoken"] = "pending", spoken_text(p, l["text"])
        l["attempts"] = [] if line_ids is not None else l["attempts"]
    out_dir = p.dir / "audio" / "speech"
    (out_dir / "attempts").mkdir(parents=True, exist_ok=True)
    loop = asyncio.get_running_loop()
    s["status"] = "generating"
    for rnd in range(MAX_ATTEMPTS):
        pending = [l for l in lines if l["status"] == "pending"]
        if not pending:
            break
        await app.vram.to_comfy()
        try:
            for l in pending:
                rec = voices.get(s["cast"][l["speaker"]])
                n = len(l["attempts"]) + 1
                seed = (int(rec["settings"].get("seed", 0)) + l["line"] * 101 + n * 7919) % 1000000
                f = out_dir / "attempts" / f"line_{l['line']:03d}_a{n}.wav"
                await tts.speak(voices.prompt_file(rec["voice_id"]), l["spoken"], f, language=rec["settings"].get("language", "english"), seed=seed)
                l["attempts"].append({"n": n, "seed": seed, "file": str(f.relative_to(p.dir)), "spoken": l["spoken"], "wer": None, "heard": None, "seconds": None})
                emit("speech", line=l["line"], attempt=n, state="spoken")
        finally:
            await tts.shutdown()
        s["status"] = "checking"
        fails: list[tuple[dict, list[str], str]] = []
        for l in pending:
            a = l["attempts"][-1]
            r = await loop.run_in_executor(None, lambda f=p.dir / a["file"]: L.transcribe(f, "speech"))
            heard = " ".join(x["text"] for x in r["lines"])
            a["heard"], a["wer"] = heard, round(L.wer(a["spoken"], S.spoken_form(heard)), 3)
            info = sf.info(str(p.dir / a["file"]))
            a["seconds"] = round(info.frames / info.samplerate, 3)
            short = len(L.tokens(a["spoken"])) <= 6
            if a["wer"] <= WER_OK and (a["wer"] == 0 or not short) and a["seconds"] > 0.2:
                l["status"], l["wer"], l["file"], l["duration"] = "generated", a["wer"], a["file"], a["seconds"]
            else:
                fails.append((l, _tokens_off(a["spoken"], heard), heard))
        L.unload()
        # changing one thing: a respelling when the words that went wrong look like names, otherwise just the new seed of the next round
        if fails and rnd < MAX_ATTEMPTS - 1:
            bad = {w for _, off, _ in fails for w in off}
            if bad:
                from .writing import ask_qwen
                j = await ask_qwen(app, "A text-to-speech engine mispronounced some words (a listener did not hear them). For each word that is a NAME or an invented / unusual word, give a plain-letter "
                                        "respelling with hyphens that a US-English TTS would say correctly. Skip ordinary words (just omit them). Answer in JSON.",
                                   "\n".join(f'line "{l["spoken"]}" was heard as "{h}"; words missed: {off}' for l, off, h in fails), RESPELL_SCHEMA, 0.0, "respelling")
                have = pron(p)
                new = {r["word"]: r["respelling"] for r in j["respellings"] if r["word"].lower() in bad and r["respelling"].strip() and r["respelling"].lower() != r["word"].lower()}
                if new:
                    save_pron(p, {**have, **new})
                    for l, _, _ in fails:
                        l["spoken"] = spoken_text(p, l["text"])
        p.save()
    # out of attempts: keep the best take and flag it (never stall the run, never silently pass)
    for l in lines:
        if l["status"] == "pending":
            best = min((a for a in l["attempts"] if a.get("wer") is not None), key=lambda a: a["wer"], default=None)
            if best:
                l.update(status="needs_review", wer=best["wer"], file=best["file"], duration=best["seconds"])
    for l in lines:                                     # finalise: copy the chosen take to its permanent name and apply the voice's speed setting
        if l["file"] and l["status"] in ("generated", "needs_review"):
            final = out_dir / f"line_{l['line']:03d}.wav"
            speed = float(voices.get(s["cast"][l["speaker"]])["settings"].get("speed", 1.0))
            if abs(speed - 1.0) > 0.01:
                _speed(p.dir / l["file"], final, speed)
            else:
                shutil.copy(p.dir / l["file"], final)
            info = sf.info(str(final))
            l["file"], l["duration"], l["voice"] = str(final.relative_to(p.dir)), round(info.frames / info.samplerate, 3), s["cast"][l["speaker"]]
    s["status"] = "done"
    p.save()
    emit("speech", state="done")
    return {"generated": sum(1 for l in lines if l["status"] == "generated"), "needs_review": sum(1 for l in lines if l["status"] == "needs_review")}


def approve_line(p: Project, n: int) -> None:
    l = next(x for x in state(p)["lines"] if x["line"] == n)
    if not l["file"]:
        raise ValueError("this line has no audio yet")
    l["status"] = "approved"
    p.save()


def edit_line(p: Project, n: int, text: str | None = None, spoken: str | None = None, respell: dict[str, str] | None = None, voice: str | None = None) -> dict:
    """Change one line's text, spoken form, a respelling or its voice. Only this line is marked stale (re-recorded on the next run); every other line is untouched."""
    s = state(p)
    l = next(x for x in s["lines"] if x["line"] == n)
    if respell:
        save_pron(p, {**pron(p), **respell})
    if text is not None and text.strip() != l["text"]:
        for m in (p.data.get("script") or {}).get("meta") or []:           # keep scenes.json in step: the original text is what subtitles use
            for d in m.get("dialogue", []):
                if m["scene_id"] == l["scene_id"] and d["speaker"] == l["speaker"] and d["text"] == l["text"]:
                    d["text"] = text.strip()
        l["text"] = text.strip()
    if voice:
        voices.get(voice)
        s["cast"][l["speaker"]] = voice
    l["spoken"] = spoken.strip() if spoken else spoken_text(p, l["text"])
    l["status"] = "stale" if l["file"] else "pending"
    p.save()
    return l


# ====================================================================== placing lines in shots (after the storyboard exists)
async def assign_to_shots(app: "App", p: Project) -> int:
    """Which shot carries each line, and is the speaker on screen (lip-sync) or is it a voice-over? Qwen reads the shots and each line's length; code enforces what a
    clip can carry: a shot holds at most the longest clip minus the lead-in and tail, so overflow spills into the next shot of the same scene, and a scene with
    more speech than its shots can hold is flagged (add shots or shorten the lines) rather than silently overfilled."""
    from .writing import ask_qwen
    s = state(p)
    shots = p.data["shots"]
    lines = [l for l in s["lines"] if l["file"]]
    if not lines or not shots:
        return 0
    lo, hi = app.planner._clip_limits(p)
    cap = hi - LEAD_IN - TAIL
    j = await ask_qwen(app, "You assign script dialogue lines to storyboard shots. Each line goes to exactly ONE shot of the SAME scene, in order (a later line never goes to an earlier shot). "
                            f"A shot can carry at most {cap:.1f} seconds of speech in total (each line's seconds are given), so spread a long exchange over several shots, ideally following who is on screen. "
                            "on_screen = true only if the speaker is visible in that shot (the video model will lip-sync the line); false for narration or an off-screen voice. Answer in JSON.",
                       "SHOTS:\n" + json.dumps([{"shot_id": x["id"], "scene_id": x.get("scene_id"), "what": (x.get("keyframe_prompt") or "")[:180], "motion": (x.get("motion_prompt") or "")[:140]} for x in shots]) +
                       "\n\nLINES:\n" + json.dumps([{"line": l["line"], "scene_id": l["scene_id"], "speaker": l["speaker"], "text": l["text"], "seconds": l["duration"]} for l in lines]), ASSIGN_SCHEMA, 0.0, "assign dialogue")
    by_shot = {x["id"]: x for x in shots}
    got = {a["line"]: a for a in j["assignments"]}
    order = {x["id"]: i for i, x in enumerate(shots)}
    used: dict[str, float] = {}
    s["assign_flags"] = []
    last_idx = 0
    for l in lines:
        a = got.get(l["line"])
        sid = a["shot_id"] if a and a["shot_id"] in by_shot else None
        if not sid or (by_shot[sid].get("scene_id") not in (None, l["scene_id"])) or order[sid] < last_idx:
            sid = next((x["id"] for x in shots[last_idx:] if x.get("scene_id") == l["scene_id"]), shots[min(last_idx, len(shots) - 1)]["id"])
        on = bool(a["on_screen"]) if a else False
        need = l["duration"] + (GAP if used.get(sid) else 0)
        if used.get(sid, 0) + need > cap and used.get(sid):              # this shot is full: spill into the following shots of the same scene
            nxt = next((x["id"] for x in shots[order[sid] + 1:] if x.get("scene_id") == l["scene_id"] and used.get(x["id"], 0) + l["duration"] <= cap), None)
            if nxt:
                sid, on = nxt, False
            else:
                s["assign_flags"].append({"line": l["line"], "scene": l["scene_id"], "note": f"scene {l['scene_id']} has more speech than its shots can carry ({cap:.0f}s per shot): add a shot or shorten the lines"})
        used[sid] = used.get(sid, 0) + need
        l["shot_id"], l["on_screen"] = sid, on
        last_idx = order[sid]
    p.save()
    return len(lines)


def _concat(files: list[tuple[Path, float]], total: float, dest: Path) -> None:
    """One speech file for a shot: each line placed at its offset in silence of the shot's speech length (used as the lip-sync audio)."""
    import numpy as np
    import soundfile as sf
    sr = None
    pieces = []
    for f, off in files:
        w, r = sf.read(str(f), dtype="float32")
        w = w.mean(axis=1) if w.ndim > 1 else w
        sr = sr or r
        pieces.append((w, off))
    buf = np.zeros(int(total * sr) + 1, dtype="float32")
    for w, off in pieces:
        i = int(off * sr)
        buf[i:i + len(w)] += w[: max(0, len(buf) - i)]
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest), buf, sr)


def place(app: "App", p: Project) -> list[dict]:
    """Speech length sets the shot's length. Each shot with lines gets its dialogue entries (offsets inside the shot), a combined speech file for lip-sync, and (when
    the speaker is on screen) kind=lipsync. A shot's clip is stale when its speech changed. Lines too long for one clip are flagged."""
    lo, hi = app.planner._clip_limits(p)
    s = state(p)
    flags = []
    for sh in p.data["shots"]:
        ls = sorted([l for l in s["lines"] if l["shot_id"] == sh["id"] and l["file"]], key=lambda l: l["line"])
        if not ls:
            sh.pop("dialogue", None)
            sh.pop("speech", None)
            continue
        t, entries = LEAD_IN, []
        for l in ls:
            entries.append({"line": l["line"], "file": l["file"], "offset": round(t, 3), "duration": l["duration"], "overlap_ok": False})
            t += l["duration"] + GAP
        total = round(t - GAP + TAIL, 3)
        if total > hi:
            flags.append({"shot": sh["id"], "lines": [l["line"] for l in ls], "needs": total, "limit": hi, "note": f"the speech runs {total:.1f}s but a clip can be at most {hi:.0f}s: split the line or the shot"})
        new_dur = round(min(hi, max(lo, total)), 2)
        prev = sh.get("speech") or {}
        sh["dialogue"] = entries
        on = any(l["on_screen"] for l in ls)
        f = p.dir / "audio" / "speech" / f"shot_{sh['id']}.wav"
        _concat([(p.dir / e["file"], e["offset"]) for e in entries], new_dur, f)
        sh["speech"] = {"file": str(f.relative_to(p.dir)), "duration": new_dur, "on_screen": on, "lines": [e["line"] for e in entries]}
        if on and sh["kind"] != "image":
            sh["kind"] = "lipsync"
        if abs(float(sh.get("duration") or 0) - new_dur) > 0.01 or prev.get("lines") != sh["speech"]["lines"]:
            sh["duration"] = new_dur
            if sh["stages"]["video"]["attempts"]:
                p.reset_stage(sh, "video")
    s["flags"] = flags + [{"shot": None, "note": f["note"], "lines": [f["line"]]} for f in s.get("assign_flags", [])]
    p.save()
    return flags
