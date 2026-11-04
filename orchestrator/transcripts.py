"""Project-level transcript of supplied audio (audio and assembly spec: Audio input path).

classify -> transcribe with the right pipeline -> word timestamps -> the user edits the transcript -> approved transcript saved as audio/transcript.json.
Later stages read ONLY that file, never the raw model output. When the words are already known (the user's lyrics, or the writing pipeline's dialogue)
transcription is skipped and the known text is aligned to the audio instead, with divergences flagged."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from typing import Callable, TYPE_CHECKING

from . import listener as L
from .audio_plan import MIN_WORDS_MUSIC
from .store import Project, now

if TYPE_CHECKING:  # pragma: no cover
    from .app import App


def state(p: Project) -> dict | None:
    return p.data.get("transcript")


LYRICS_HEADER = re.compile(r"^\s*\[(verse|chorus|bridge|intro|outro|pre-?chorus|hook)[^\]]*\]\s*$", re.I | re.M)


def lyrics_in(text: str) -> str | None:
    """The lyrics inside one message (from its first [Verse]/[Chorus]-style header on), or None when it has none."""
    if not text or not LYRICS_HEADER.search(text):
        return None
    i = re.search(r"^\s*\[", text, re.M).start()
    return text[i:].strip()


def find_known_text(p: Project) -> str | None:
    """Lyrics (or a script) the user already typed into the conversation: a message with [Verse]/[Chorus]-style headers. None if there is nothing."""
    for m in p.data.get("messages", []):
        if m["role"] != "user":
            continue
        got = lyrics_in(m["content"])
        if got:
            return got
    return None


def lyrics_hash(text: str) -> str:
    """Which lyrics a transcript was aligned to (case, spacing and line breaks do not count)."""
    return hashlib.sha1(re.sub(r"\s+", " ", text.lower()).strip().encode()).hexdigest()[:12]


def realign_blocker(p: Project, lyrics: str) -> str | None:
    """Why the lyrics must NOT silently replace the current transcript (None = go ahead): approved, hand-edited, already aligned to these words, or a transcription is running."""
    t = p.data.get("transcript") or {}
    if not p.master_audio():
        return "there is no audio in this project"
    if not t.get("lines"):
        return "there is no transcript yet (the transcription will use the lyrics itself)"
    if pending(p):
        return "a transcription is already running"
    if t.get("known_hash") == lyrics_hash(lyrics):
        return "the transcript is already aligned to these lyrics"
    if t.get("approved"):
        return "the transcript is approved: aligning the lyrics replaces it"
    if any(l.get("edited_by_user") for l in t["lines"]):
        return "you have edited lines of the transcript: aligning the lyrics replaces your edits"
    return None


def on_user_message(app: "App", p: Project, text: str) -> bool:
    """A user message that carries lyrics, in a project whose audio was already transcribed WITHOUT them: align the lyrics to the audio now (a background job, plain code: nothing depends on
    the language model remembering to do it). Returns True when the job was queued. When it must not run on its own (approved, edited) the planner is told why, so it asks instead of claiming a change."""
    lyr = lyrics_in(text)
    if not lyr:
        return False
    why = realign_blocker(p, lyr)
    if why is None:
        app.jobq.enqueue(p.id, "transcribe", {"known_text": lyr})
        from . import autogate
        autogate.note(app, p, "📝 Aligning the lyrics you pasted to the audio now (a background job, about a minute or two). The transcript on the right is replaced by your words with timings when it finishes; "
                              "lines that do not match what the audio says are flagged.", for_model=False)
        p.data["messages"].append({"role": "user", "hidden": True, "t": now(), "content": (
            "SYSTEM NOTE FROM THE APP (not written by the user): the lyrics the user just pasted are being aligned to the audio by a background job that was just started. The transcript on the user's screen is "
            "STILL the machine transcript until it finishes. Do not say the transcript is already fixed or rewritten; say it is being aligned and will update by itself.")})
        p.save()
        return True
    if why.startswith(("the transcript is approved", "you have edited")):
        p.data["messages"].append({"role": "user", "hidden": True, "t": now(), "content": (
            f"SYSTEM NOTE FROM THE APP (not written by the user): the user pasted lyrics, but the app did NOT align them: {why}. You cannot edit the transcript by writing it in a reply. "
            "Ask the user whether to replace the transcript; only if they agree call align_lyrics with confirm=true.")})
        p.save()
    return False


def _ts(x: float) -> str:
    return f"{int(x // 60)}:{x % 60:04.1f}"


def prompt_text(p: Project, limit: int = 60000) -> str | None:
    """The transcript as the planner and the brief writer should read it (None when there is none): so Qwen knows what is SAID in the audio, and therefore what the film is about.
    The limit is only a safety net for a huge transcript (60 000 characters is about 15 000 tokens of the planner's 49 152): the old 12 000 cut a 194-line song in half."""
    t = p.data.get("transcript") or {}
    lines = [ln for ln in t.get("lines") or [] if not ln.get("unwanted") and (ln.get("text") or "").strip()]
    if not lines:
        return None
    head = (f"  transcript of this audio ({t.get('kind') or 'speech'}; {t.get('how') or 'machine transcript'}); it may contain mistakes"
            + ("" if t.get("approved") else " and the user has not approved it yet") + ":")
    out, used = [head], len(head)
    for i, ln in enumerate(lines):
        row = f"    [{_ts(ln['start'])}–{_ts(ln['end'])}] " + (f"{ln['speaker']}: " if ln.get("speaker") else "") + ln["text"].strip()
        if used + len(row) > limit:
            out.append(f"    … ({len(lines) - i} more lines not shown)")
            break
        out.append(row)
        used += len(row) + 1
    return "\n".join(out)


def pending(p: Project) -> bool:
    """A transcription of this project's audio is queued or running."""
    from . import gates
    return any(j["kind"] == "transcribe" and j["status"] in ("queued", "running") for j in gates.JobLog(p.dir).load())


async def run(app: "App", p: Project, asset_id: str | None = None, kind: str | None = None, known_text: str | None = None, model: str | None = None,
              emit: Callable = lambda *a, **k: None) -> dict:
    """The transcription job body. Frees the GPU for the ASR model, runs the right pipeline, stores the (unapproved) transcript on the project."""
    asset = p.asset(asset_id) if asset_id else p.master_audio()
    if not asset:
        raise ValueError("this project has no audio to transcribe")
    path = p.abs(asset["path"])
    loop = asyncio.get_running_loop()
    await app.vram.to_comfy()                                   # the ASR model and the separator need the GPU: Ollama's models are unloaded first
    notes: list[str] = []
    try:
        label = {"kind": kind, "evidence": {}, "by_user": True} if kind else {**(await loop.run_in_executor(None, L.classify, path)), "by_user": False}
        kind = label["kind"]
        emit("log", msg=f"audio classified as {kind}" + ("" if label["by_user"] else f" ({label['evidence']})"), level="info")
        regions = None
        if kind in ("singing", "mixed"):
            emit("log", msg="separating vocals to find where the singing is", level="info")
            voc = await loop.run_in_executor(None, L.separate_vocals, path, p.dir / "audio" / "separated")
            regions = L.vocal_regions(voc) or None
            emit("log", msg=f"{len(regions or [])} vocal region(s) found", level="info")
        res = await loop.run_in_executor(None, lambda: L.transcribe(path, kind, model, regions=regions))
        n_words = sum(len(ln["words"]) for ln in res["lines"])
        if kind in ("singing", "mixed") and n_words < MIN_WORDS_MUSIC and not (known_text and known_text.strip()):
            # safety net: music that yields almost no words is instrumental. Whisper invents words for music with none ("thank you", repeated syllables): never keep them.
            p.data["audio_plan"] = {"mode": "as_is", "reason": f"only {n_words} word(s) were found in it, so it is instrumental music; nothing was transcribed", "by": "app", "evidence": {"words": n_words}}
            p.data.pop("transcript", None)
            L.unload()
            from . import musicvideo
            musicvideo.set_mode(p, True)
            try:
                await musicvideo.ensure_map(app, p, force=True)
            except Exception as e:  # noqa: BLE001
                app.log(f"song structure could not be analysed: {e}", "warn")
            p.save()
            emit("transcript")
            return {"as_is": True, "lines": [], "kind": kind}
        if res.get("notice"):
            notes.append(res["notice"])
        if known_text and known_text.strip():
            known = L.parse_known_text(known_text)
            lines = L.align_known([w for ln in res["lines"] for w in ln["words"]], known)
            how = "aligned the known text to the audio"
            have = L.available_models()
            if not model and kind in ("singing", "mixed") and have.get("large-v2") and res["model"] == "large-v3":
                # the text is known, so we can MEASURE which model heard this recording better instead of trusting a benchmark
                alt = await loop.run_in_executor(None, lambda: L.transcribe(path, kind, "large-v2", regions=regions))
                alt_lines = L.align_known([w for ln in alt["lines"] for w in ln["words"]], known)
                miss = lambda ls: sum(len(x["unmatched"]) for x in ls)
                notes.append(f"compared Whisper models on your lyrics: large-v3 left {miss(lines)} word(s) unmatched, large-v2 left {miss(alt_lines)}")
                if miss(alt_lines) < miss(lines):
                    lines, res = alt_lines, alt
            div = sum(1 for ln in lines if ln.get("diverges"))
            if div:
                notes.append(f"{div} line(s) do not match what the audio says; check them")
        else:
            lines, how = res["lines"], f"transcribed with {res['model']}"
    finally:
        L.unload()
    t = L.to_transcript(asset["path"], kind, lines, {"model": res["model"], "language": res.get("language"), "how": how, "notes": notes, "classification": label,
                                                    "known_text": bool(known_text and known_text.strip()), "known_hash": lyrics_hash(known_text) if known_text and known_text.strip() else None,
                                                    "approved": None, "made": now()})
    p.data["transcript"] = t
    p.save()
    if kind == "singing" and "music_video" not in p.data:        # a song drives the edit: music-video mode (the user can switch it off)
        from . import musicvideo
        musicvideo.set_mode(p, True)
    if p.data.get("music_video"):
        from . import musicvideo
        try:
            await musicvideo.ensure_map(app, p)
        except Exception as e:  # noqa: BLE001 - the transcript is the deliverable here; the map can be re-run
            notes.append(f"the song structure could not be analysed ({e}); use Re-detect")
            p.save()
    emit("transcript")
    return t


# ---------------------------------------------------------------- edits (the transcript editor)
def _line(t: dict, lid: int) -> dict:
    for ln in t["lines"]:
        if ln["id"] == lid:
            return ln
    raise KeyError(lid)


def _renumber(t: dict) -> None:
    for i, ln in enumerate(t["lines"], 1):
        ln["id"] = i


MIN_LINE_S = 0.1


def set_times(p: Project, t: dict, ln: dict, start: float | None, end: float | None) -> list[str]:
    """Move a line's start and/or end. Its words are spread over the new span in the same proportions. The lines stay in order (a line cannot start before the one before it starts or
    after the next one starts) and inside the audio; overlapping a neighbour is allowed (people do talk over each other) and reported. Returns the warnings."""
    s = ln["start"] if start is None else float(start)
    e = ln["end"] if end is None else float(end)
    if s < 0:
        raise ValueError("a line cannot start before the audio does (0:00)")
    if e - s < MIN_LINE_S:
        raise ValueError(f"a line must last at least {MIN_LINE_S:g} s: the end has to come after the start")
    a = p.master_audio() or {}
    if a.get("duration") and e > float(a["duration"]) + 0.05:
        raise ValueError(f"the audio is only {float(a['duration']):.1f} s long: this line cannot end at {e:.1f} s")
    i = t["lines"].index(ln)
    if i > 0 and s < t["lines"][i - 1]["start"] - 1e-6:
        raise ValueError(f"line {t['lines'][i - 1]['id']} starts at {t['lines'][i - 1]['start']:.1f} s: this line cannot start before it (the lines stay in order)")
    if i + 1 < len(t["lines"]) and s > t["lines"][i + 1]["start"] + 1e-6:
        raise ValueError(f"line {t['lines'][i + 1]['id']} starts at {t['lines'][i + 1]['start']:.1f} s: this line cannot start after it (the lines stay in order)")
    warn = []
    if i > 0 and s < t["lines"][i - 1]["end"] - 0.02:
        warn.append(f"overlaps line {t['lines'][i - 1]['id']} by {t['lines'][i - 1]['end'] - s:.1f} s")
    if i + 1 < len(t["lines"]) and e > t["lines"][i + 1]["start"] + 0.02:
        warn.append(f"overlaps line {t['lines'][i + 1]['id']} by {e - t['lines'][i + 1]['start']:.1f} s")
    ln["words"] = L.rescale_words(ln["words"], (ln["start"], ln["end"]), (s, e))
    ln["start"], ln["end"] = round(s, 2), round(e, 2)
    ln["edited_by_user"] = True
    return warn


def edit_line(p: Project, lid: int, text: str | None = None, speaker: str | None = None, unwanted: bool | None = None, start: float | None = None, end: float | None = None) -> dict:
    """Fix words, change when a line starts or ends, assign a speaker, or mark a section the user does not want. A retyped line keeps its time span and is re-timed word by word."""
    t = state(p)
    if t is None:
        raise ValueError("no transcript yet")
    ln = _line(t, lid)
    warn = []
    if (start is not None and abs(float(start) - ln["start"]) > 1e-6) or (end is not None and abs(float(end) - ln["end"]) > 1e-6):
        warn = set_times(p, t, ln, start, end)
    if text is not None and text.strip() != ln["text"].strip():
        ln["text"] = text.strip()
        ln["words"] = L.retime_words(ln["text"], ln["start"], ln["end"])
        ln["edited_by_user"] = True
        ln.pop("diverges", None)
    if speaker is not None:
        ln["speaker"] = speaker.strip() or None
    if unwanted is not None:
        ln["unwanted"] = bool(unwanted)
    t["approved"] = None                                   # any edit means the approval no longer holds
    p.save()
    return {**ln, **({"_warn": "; ".join(warn)} if warn else {})}


def split(p: Project, lid: int, at_word: int) -> None:
    t = state(p)
    ln = _line(t, lid)
    a, b = L.split_line(ln, at_word)
    t["lines"][t["lines"].index(ln):t["lines"].index(ln) + 1] = [a, b]
    _renumber(t)
    t["approved"] = None
    p.save()


def merge_next(p: Project, lid: int) -> None:
    t = state(p)
    ln = _line(t, lid)
    i = t["lines"].index(ln)
    if i + 1 >= len(t["lines"]):
        raise ValueError("this is the last line")
    t["lines"][i:i + 2] = [L.merge_lines(ln, t["lines"][i + 1])]
    _renumber(t)
    t["approved"] = None
    p.save()


def approve(p: Project) -> dict:
    """Save the approved transcript as audio/transcript.json: the only thing later stages read."""
    t = state(p)
    if not t or not t["lines"]:
        raise ValueError("there is no transcript to approve")
    t["approved"] = now()
    out = {"source": t["source"], "kind": t["kind"], "lines": [{k: v for k, v in ln.items() if k in ("id", "speaker", "start", "end", "text", "words", "edited_by_user", "section")}
                                                                 for ln in t["lines"] if not ln.get("unwanted")]}
    f = p.dir / "audio" / "transcript.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=2))
    p.save()
    return out


def unsure_words(t: dict) -> int:
    return sum(1 for ln in t["lines"] for w in ln["words"] if w.get("unsure"))
