"""Gate 0: turn the user's plain-language description (the chat) into a short, editable project brief."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from .store import Project, now

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

BRIEF_SCHEMA = {
    "type": "object",
    "properties": {
        "premise": {"type": "string", "description": "2-4 sentences: what the film/video is about"},
        "tone": {"type": "string", "description": "mood/tone in a few words"},
        "audience": {"type": "string"},
        "target_length_s": {"type": "number", "description": "target length in seconds (estimate from the request / audio length)"},
        "aspect": {"type": "string", "enum": ["16:9", "9:16", "1:1"]},
        "must_have": {"type": "array", "items": {"type": "string"}, "description": "hard constraints: characters, objects, moments, text that MUST appear"},
        "avoid": {"type": "array", "items": {"type": "string"}, "description": "things to avoid"},
        "notes": {"type": "string", "description": "anything else the later stages should know (music, references supplied, platform...)"},
    },
    "required": ["premise", "tone", "audience", "target_length_s", "aspect", "must_have", "avoid"],
}


def conversation_text(p: Project, limit: int = 7000) -> str:
    parts = []
    for m in p.data["messages"]:
        if m.get("hidden") or m["role"] not in ("user", "assistant"):
            continue
        c = (m.get("content") or "").strip()
        if c:
            parts.append(("USER: " if m["role"] == "user" else "ASSISTANT: ") + c)
    return "\n\n".join(parts)[-limit:]


def assets_text(p: Project) -> str:
    out = []
    for a in p.data["assets"]:
        line = f"- {a['kind']} \"{a['name']}\" (id {a['id']})"
        if a.get("duration"):
            line += f", {a['duration']:.0f}s"
        if a["kind"] == "audio" and a is p.master_audio():
            from . import transcripts
            tx = transcripts.prompt_text(p)
            if tx:
                line += "\n" + tx + "\n  (the film is built on this audio: what is said in it is the story, so the brief must follow it)"
            elif transcripts.pending(p):
                line += " (its transcript is still being made)"
        out.append(line)
    return "\n".join(out) or "(none)"


async def draft_brief(app: "App", p: Project) -> dict:
    """LLM call: conversation -> brief. Keeps any fields the user already edited by hand when `confirmed` is False and they are non-empty."""
    cfg = app.cfg
    audio = p.master_audio()
    ctx = (f"Conversation so far:\n{conversation_text(p)}\n\nFiles supplied by the user:\n{assets_text(p)}\n"
           + (f"Audio track length: {audio['duration']:.0f} s (the video should normally match it)\n" if audio and audio.get("duration") else "")
           + f"Current canvas: {p.data['settings'].get('aspect')}")
    msgs = [{"role": "system", "content": "You write the one-page project brief for an AI film/video pipeline from the user's description. Be concrete and faithful to what the user asked: "
             "do not invent characters or plot the user did not ask for (keep invented detail minimal and generic). Answer in JSON only."},
            {"role": "user", "content": ctx}]
    m = await app.ollama.chat(cfg.planner_model, msgs, think=False, fmt=BRIEF_SCHEMA, options={"num_ctx": cfg.planner_ctx, "temperature": 0.2}, keep_alive=cfg.planner_keep_alive)
    j = json.loads(m["content"])
    old = p.data["brief"]
    brief = {"premise": j["premise"].strip(), "tone": j["tone"].strip(), "audience": j["audience"].strip(), "target_length_s": float(j.get("target_length_s") or 0) or None,
             "aspect": j.get("aspect") or old.get("aspect", "16:9"), "must_have": [x.strip() for x in j.get("must_have", []) if x.strip()],
             "avoid": [x.strip() for x in j.get("avoid", []) if x.strip()], "notes": (j.get("notes") or "").strip(), "confirmed": False, "drafted": now()}
    p.data["brief"] = brief
    if brief["aspect"] in ("16:9", "9:16", "1:1"):
        p.set_aspect(brief["aspect"])
    p.save()
    return brief


def brief_as_text(p: Project) -> str:
    b = p.data.get("brief") or {}
    if not b.get("premise"):
        return "(no brief yet)"
    return (f"Premise: {b['premise']}\nTone: {b['tone']}\nAudience: {b['audience']}\nTarget length: {b.get('target_length_s')} s; aspect {b.get('aspect')}\n"
            f"Must have: {'; '.join(b.get('must_have', [])) or '-'}\nAvoid: {'; '.join(b.get('avoid', [])) or '-'}\nNotes: {b.get('notes') or '-'}")
