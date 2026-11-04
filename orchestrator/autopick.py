"""The choices the decision timer (autogate.py) makes when nobody does. Each is a normal job that does what the buttons do, so its result is the same as if the user had
clicked: Qwen picks the style sample (it looks at what is there), a voice is designed per speaker from the script, and so on. What was chosen goes in the chat."""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from . import autogate, gates, speech, styles, voices

if TYPE_CHECKING:  # pragma: no cover
    from .app import App
    from .store import Project

PICK_SCHEMA = {"type": "object", "properties": {"sample_id": {"type": "string"}, "reason": {"type": "string", "description": "one sentence"}}, "required": ["sample_id", "reason"]}
VOICE_SCHEMA = {"type": "object", "properties": {"description": {"type": "string", "description": "the voice only: age, pitch, pace, accent, manner; no content of the lines"}}, "required": ["description"]}


def style_options(p: Project) -> list[dict]:
    return [s for r in p.data["styles"]["rounds"] for s in r["samples"] if styles.sample_best_attempt(s)]


async def pick_style(app: "App", p: Project, enqueue: Callable) -> str:
    from .brief import brief_as_text
    from .writing import ask_qwen
    opts = style_options(p)
    if not opts:
        raise ValueError("there are no style samples to choose from")
    pick, why = opts[0], "the first sample"
    said = (p.data["styles"].get("preferred") or {}).get("sample_id")
    quote = None
    if not said:
        sp = styles.stated_preference(p)
        said, quote = (sp["sample_id"], sp["quote"]) if sp else (None, None)
    chosen_by_user = next((s for s in opts if s["id"] == said), None) if said else None
    if chosen_by_user:
        pick, why = chosen_by_user, "you said you wanted it" + (f": “{quote}”" if quote else " in the chat")
    else:
        try:
            j = await ask_qwen(app, "You choose the visual style for a film project from a few samples. Pick the one that best serves the brief (mood, genre, audience, the places it has to show). "
                                    "Answer in JSON with the sample id and one sentence of reasoning.",
                               brief_as_text(p) + "\n\nSamples:\n" + "\n".join(f"{s['id']}: {s['name']} - {s['description']} ({s['prefix']})" for s in opts), PICK_SCHEMA, 0.2, "style choice")
            found = next((s for s in opts if s["id"] == j["sample_id"]), None)
            if found:
                pick, why = found, j["reason"].strip()
        except Exception as e:  # noqa: BLE001 - the model being unavailable must not stall the run
            app.log(f"style auto-pick: {e}")
    await styles.choose(app, p, pick["id"])
    p.data["styles"].pop("preferred", None)
    p.save()
    enqueue(p.id, "storyboard_draft", {})
    autogate.note(app, p, f"🎨 I chose the style “{pick['name']}” ({why}). It is locked now; you can still change the look from the Style tab.")
    return pick["id"]


async def cast_voices(app: "App", p: Project, emit: Callable) -> None:
    from .brief import brief_as_text
    from .writing import ask_qwen
    s = speech.state(p)
    speech.sync_lines(p)
    for sp in speech.speakers(p):
        vid = s["cast"].get(sp["speaker"])
        try:
            ok = bool(vid) and voices.get(vid).get("approved")
        except KeyError:
            ok = False
        if ok:
            continue
        if vid:
            try:
                voices.approve(vid)
                continue
            except KeyError:
                pass
        lines = " | ".join(l["text"] for l in s["lines"] if l["speaker"] == sp["speaker"])[:600]
        try:
            j = await ask_qwen(app, "Describe the VOICE of a character for a text-to-speech voice designer: age, pitch, pace, accent, manner. No story content. Answer in JSON.",
                               f"{brief_as_text(p)}\nCharacter: {sp['speaker']}\nTheir lines: {lines}", VOICE_SCHEMA, 0.3, "voice casting")
            desc = j["description"].strip() or "a clear, natural adult voice"
        except Exception:  # noqa: BLE001
            desc = "a clear, natural adult voice"
        cands = await voices.candidates(app, desc, voices.SAMPLE_DEFAULT, 1)
        c = cands[0]
        rec = await voices.create(app, sp["speaker"], sp["speaker"], voices.ROOT.parent / c["file"], c["sample_text"], desc, "candidate", voices.SAMPLE_DEFAULT, c["seed"])
        voices.approve(rec["voice_id"])
        s["cast"][sp["speaker"]] = rec["voice_id"]
        p.save()
        autogate.note(app, p, f"🎙 I cast {sp['speaker']} with a new voice: {desc}.")
    await app.vram.to_planner("spoken form")
    await speech.prepare(app, p)
    await speech.generate(app, p, None, emit)
