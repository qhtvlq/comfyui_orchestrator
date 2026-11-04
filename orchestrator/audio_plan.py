"""What do we do with the audio the user supplied? (audio and assembly spec: Audio input path.)

Three possible plans, decided BEFORE anything is transcribed or written:

  transcribe   the audio has words (speech, a voiceover, a song with lyrics): transcribe it (or align the user's lyrics to it) and let the user fix the transcript
  as_is        the audio is instrumental music (or is simply to be used as it is): NOTHING is transcribed and NO script is written; the music is the master track and, in
               music-video mode, its beats and sections drive the cuts
  script       the user wants a story with new audio: the supplied audio is set aside, a script is written (writer model) and speech is generated

The criteria, in order, and the first one that applies wins:
  1. the user's own words: 'instrumental', 'no lyrics', 'just the music', ... (as_is) or 'replace the audio' (script), or a button press on the Script screen
  2. the intent Qwen reads from the brief and the user's messages (text only)
  3. the evidence in the audio itself: a signal check (beat vs. speech), then a vocal-separation probe: how much of the track has a voice at all
  4. a safety net applied later (transcripts.run): a music file that gives almost no words after transcription is switched to as_is, never left with invented words

Every decision records WHO decided (`by`: user / app), WHY and the EVIDENCE, and is shown on the Script screen where the user can change it."""
from __future__ import annotations

import asyncio
import json
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .app import App
    from .store import Project

MODES = ("transcribe", "as_is", "script")
LABEL = {"transcribe": "It has words: transcribe it", "as_is": "Instrumental: use it as is", "script": "Write a script and make new audio"}
INSTRUMENTAL = re.compile(r"\b(instrumentals?|no lyrics|without lyrics|no words|wordless|no vocals?|without vocals?|no singing|just (the )?music|music only|only (the )?music|score only|"
                          r"the music is the (whole |entire )?(audio|soundtrack|sound)|no (dialogue|dialog|narration|voice ?overs?|talking|speech))\b", re.I)
NEW_AUDIO = re.compile(r"\b(replace|redo|re-?record|ignore) (the |my |this )?(audio|voice|voiceover|track|recording)|generate (new|the|a) (audio|voice|speech|narration|dialogue)|new (voice|narration|dialogue|speech)\b", re.I)
VOCAL_COVERAGE_AS_IS = 0.08            # under 8% of the track has a voice: nothing worth transcribing
MIN_WORDS_MUSIC = 6                    # a music file that gives fewer words than this is instrumental (safety net after transcription)
INTENT_SCHEMA = {"type": "object", "properties": {
    "intent": {"type": "string", "enum": ["instrumental_music", "has_words", "replace_audio", "unclear"],
               "description": "instrumental_music = the supplied audio is music with no words and is to be used as it is; has_words = it contains lyrics, speech or a voiceover; replace_audio = the user wants new speech/audio made instead of the supplied one; unclear = the text does not say"},
    "reason": {"type": "string"}}, "required": ["intent", "reason"]}


def uploaded_audio(p: "Project") -> dict | None:
    """The audio the user uploaded, whether or not it is currently in use (a plan that sets it aside must still be able to bring it back)."""
    return p.master_audio() or next((a for a in p.data["assets"] if a["kind"] == "audio"), None)


def user_text(p: "Project") -> str:
    """Everything the user has said about the project: their chat messages (not the automatic replies) and the brief."""
    msgs = [m["content"] for m in p.data.get("messages", []) if m["role"] == "user" and not m.get("hidden") and not m.get("auto") and m.get("content")]
    b = p.data.get("brief") or {}
    return "\n".join(msgs + [str(b.get(k) or "") for k in ("premise", "tone", "notes", "audience")] + [x for k in ("must_have", "avoid") for x in (b.get(k) or [])])


def explicit(text: str) -> tuple[str | None, str]:
    """(mode, the phrase) when the user's own words settle it."""
    m = NEW_AUDIO.search(text)
    if m:
        return "script", m.group(0)
    m = INSTRUMENTAL.search(text)
    if m:
        return "as_is", m.group(0)
    return None, ""


async def intent(app: "App", p: "Project") -> tuple[str, str]:
    """Qwen reads what the user said (text only: it cannot hear the audio) and says what they mean to do with the audio."""
    text = user_text(p).strip()
    if len(text) < 12:
        return "unclear", "the user has not said"
    cfg = app.cfg
    try:
        r = await app.ollama.chat(cfg.planner_model, [
            {"role": "system", "content": "A user attached an audio file to a film project. From what they wrote, decide what the audio is and what they want done with it. Only use what they actually "
                                          "said or clearly implied; if they do not say whether the audio has words, answer unclear. Answer in JSON."},
            {"role": "user", "content": text[-3000:]}], think=False, fmt=INTENT_SCHEMA, options={"num_ctx": cfg.planner_ctx, "temperature": 0.0}, keep_alive=cfg.planner_keep_alive)
        j = json.loads(r["content"])
        return j["intent"], j["reason"]
    except Exception:
        return "unclear", "could not read the brief"


async def probe(app: "App", p: "Project", asset: dict) -> dict:
    """Evidence from the audio itself. speech -> it is speech (a voice all the way through). Music -> separate the vocals and measure how much of the track has a voice."""
    from . import listener as L
    path = p.abs(asset["path"])
    if not path.exists():
        return {"ok": False, "why": "the audio file is missing"}
    loop = asyncio.get_running_loop()
    try:
        cls = await loop.run_in_executor(None, L.classify, path)
        out = {"ok": True, "kind": cls["kind"], "evidence": cls["evidence"]}
        if cls["kind"] == "speech":
            out["vocal_coverage"] = 1.0
            return out
        await app.vram.to_comfy()
        voc = await loop.run_in_executor(None, L.separate_vocals, path, p.dir / "audio" / "separated")
        regions = L.vocal_regions(voc)
        dur = float(asset.get("duration") or 0) or max([b for _, b in regions] or [1.0])
        out.update(vocal_coverage=round(sum(b - a for a, b in regions) / dur, 3), vocal_regions=len(regions))
        return out
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": f"{type(e).__name__}: {e}"}


async def decide(app: "App", p: "Project", override: str | None = None) -> dict:
    """The plan for the supplied audio: {'mode', 'reason', 'by', 'evidence'}. No audio at all means a script has to be written."""
    asset = uploaded_audio(p)
    if not asset:
        return {"mode": "script", "reason": "no audio was supplied, so the script is written and the speech generated", "by": "app", "evidence": {}}
    if override in MODES:
        return {"mode": override, "reason": "you chose this", "by": "user", "evidence": {}}
    text = user_text(p)
    mode, phrase = explicit(text)
    if mode:
        return {"mode": mode, "reason": f"you said “{phrase}”", "by": "user", "evidence": {"phrase": phrase}}
    prior = p.data.get("audio_plan") or {}
    if prior.get("by") == "app" and prior.get("mode") == "as_is" and (prior.get("evidence") or {}).get("words") is not None:
        return prior                                   # the transcription itself found no words in it: that settled it
    if (p.data.get("transcript") or {}).get("lines"):
        return {"mode": "transcribe", "reason": "it has already been transcribed", "by": "app", "evidence": {"lines": len(p.data["transcript"]["lines"])}}
    what, why = await intent(app, p)
    ev: dict = {"intent": what, "intent_reason": why}
    if what == "instrumental_music":
        return {"mode": "as_is", "reason": f"from your brief: {why}", "by": "app", "evidence": ev}
    if what == "replace_audio":
        return {"mode": "script", "reason": f"from your brief: {why}", "by": "app", "evidence": ev}
    if what == "has_words":
        return {"mode": "transcribe", "reason": f"from your brief: {why}", "by": "app", "evidence": ev}
    pr = await probe(app, p, asset)
    ev["probe"] = pr
    if not pr.get("ok"):
        return {"mode": "transcribe", "reason": f"could not inspect the audio ({pr.get('why')}), so it will be transcribed; switch it if it has no words", "by": "app", "evidence": ev}
    if pr["kind"] in ("singing", "mixed") and pr["vocal_coverage"] < VOCAL_COVERAGE_AS_IS:
        return {"mode": "as_is", "reason": f"it is music with no singing or speech in it (a voice is present in only {pr['vocal_coverage'] * 100:.0f}% of the track)", "by": "app", "evidence": ev}
    why = {"speech": "it is speech", "singing": "it is a song with a voice", "mixed": "it is speech over music"}[pr["kind"]]
    return {"mode": "transcribe", "reason": why, "by": "app", "evidence": ev}
