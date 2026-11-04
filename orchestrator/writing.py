"""Writing pipeline (writing pipeline spec): Qwen orchestrates and critiques, a specialist writer model (Cydonia) drafts and revises.

Short projects run the flow once; features run it level by level (treatment -> outline -> scene list -> scene drafts by sequence), each level with its
own capped review loop. The caps live in the project state (`writing.levels[...]`), never in a prompt:

  brief (Qwen) -> bible (Qwen) -> scene plan (Qwen) -> draft (writer, chunked) -> format check (code)
  -> review 1 (Qwen) -> revise (writer, chunked by scene) -> review 2 (Qwen) -> final revision -> final check (flags only) -> human gate

One model is resident at a time (the 5090 cannot hold a 27B vision model, a writer and ComfyUI together), so work is batched by model.
The deterministic parts (format check, chunking, splicing, lorebook triggers) live in scriptlib.py.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, TYPE_CHECKING

from . import audio_plan, gates, scriptlib as sl, textmodels, transcripts
from .brief import assets_text, brief_as_text
from .store import Project, now

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

CATEGORIES = ["continuity", "character_voice", "plot_logic", "pacing", "dialogue", "tone", "brief_violation", "visual_feasibility", "format"]
FINDING = {"type": "object", "properties": {
    "id": {"type": "string"}, "scenes": {"type": "array", "items": {"type": "integer"}}, "category": {"type": "string", "enum": CATEGORIES},
    "severity": {"type": "string", "enum": ["blocker", "major", "minor"]}, "quote": {"type": "string"}, "problem": {"type": "string"}, "fix": {"type": "string"}, "keep": {"type": "string"}},
    "required": ["id", "scenes", "category", "severity", "quote", "problem", "fix", "keep"]}
CRITIQUE_SCHEMA = {"type": "object", "properties": {"round": {"type": "integer"}, "findings": {"type": "array", "items": FINDING}, "overall": {"type": "string"}}, "required": ["round", "findings", "overall"]}
ROUND2_SCHEMA = {"type": "object", "properties": {
    "round": {"type": "integer"},
    "statuses": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "status": {"type": "string", "enum": ["fixed", "partly", "not_fixed", "regressed"]}, "note": {"type": "string"}}, "required": ["id", "status", "note"]}},
    "new_findings": {"type": "array", "items": FINDING}, "overall": {"type": "string"}}, "required": ["round", "statuses", "new_findings", "overall"]}
ROUTE_SCHEMA = {"type": "object", "properties": {
    "kind": {"type": "string", "enum": ["structure_only", "short_narrative", "feature"], "description": "structure_only = music video, ad, explainer, voiceover (little prose, mostly structure); short_narrative = short film or story with dialogue where voice/tone matters; feature = feature-length or multi-act story"},
    "needs_script": {"type": "boolean", "description": "false when the film is cut to supplied audio (a song, a finished voiceover) and no script has to be written"},
    "reason": {"type": "string"}}, "required": ["kind", "needs_script", "reason"]}
KV = {"type": "array", "items": {"type": "object", "properties": {"key": {"type": "string"}, "value": {"type": "string"}}, "required": ["key", "value"]}}
WBRIEF_SCHEMA = {"type": "object", "properties": {
    "logline": {"type": "string"}, "tone_voice": {"type": "string"},
    "characters": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "want": {"type": "string"}, "flaw": {"type": "string"}, "speech": {"type": "string"}, "appearance": {"type": "string"}}, "required": ["name", "want", "flaw", "speech", "appearance"]}},
    "locations": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "look": {"type": "string"}, "mood": {"type": "string"}}, "required": ["name", "look", "mood"]}},
    "structure": {"type": "array", "items": {"type": "string"}, "description": "acts and beats, in order"}, "target_length_s": {"type": "number"},
    "must": {"type": "array", "items": {"type": "string"}}, "must_not": {"type": "array", "items": {"type": "string"}}},
    "required": ["logline", "tone_voice", "characters", "locations", "structure", "target_length_s", "must", "must_not"]}
BIBLE_SCHEMA = {"type": "object", "properties": {"entries": {"type": "array", "items": {"type": "object", "properties": {
    "type": {"type": "string", "enum": ["character", "location", "rule", "object", "timeline", "tone"]}, "name": {"type": "string"}, "aliases": {"type": "array", "items": {"type": "string"}},
    "keywords": {"type": "array", "items": {"type": "string"}}, "always": {"type": "boolean"}, "fields": KV}, "required": ["type", "name", "aliases", "keywords", "always", "fields"]}}}, "required": ["entries"]}
PLAN_SCHEMA = {"type": "object", "properties": {"scenes": {"type": "array", "items": {"type": "object", "properties": {
    "scene_id": {"type": "integer"}, "heading": {"type": "string"}, "characters": {"type": "array", "items": {"type": "string"}}, "purpose": {"type": "string"},
    "beats": {"type": "array", "items": {"type": "string"}}, "est_duration_s": {"type": "number"}}, "required": ["scene_id", "heading", "characters", "purpose", "beats", "est_duration_s"]}}}, "required": ["scenes"]}
FINAL_SCHEMA = {"type": "object", "properties": {"remaining": {"type": "array", "items": {"type": "object", "properties": {"scenes": {"type": "array", "items": {"type": "integer"}}, "severity": {"type": "string", "enum": ["blocker", "major", "minor"]}, "note": {"type": "string"}}, "required": ["scenes", "severity", "note"]}}, "note": {"type": "string"}}, "required": ["remaining", "note"]}
META_SCHEMA = {"type": "object", "properties": {"scenes": {"type": "array", "items": {"type": "object", "properties": {
    "scene_id": {"type": "integer"}, "location_id": {"type": "string"}, "summary": {"type": "string"}, "visual_beats": {"type": "array", "items": {"type": "string"}}, "est_duration_s": {"type": "number"}},
    "required": ["scene_id", "location_id", "summary", "visual_beats", "est_duration_s"]}}}, "required": ["scenes"]}
LEDGER_SCHEMA = {"type": "object", "properties": {"summary": {"type": "string"}, "facts": {"type": "array", "items": {"type": "string"}}, "state_changes": {"type": "array", "items": {"type": "string"}},
                                                  "open_threads": {"type": "array", "items": {"type": "string"}}}, "required": ["summary", "facts", "state_changes", "open_threads"]}
OUTLINE_SCHEMA = {"type": "object", "properties": {"sequences": {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "integer"}, "title": {"type": "string"}, "goal": {"type": "string"}, "turn": {"type": "string"}, "characters": {"type": "array", "items": {"type": "string"}}, "minutes": {"type": "number"}},
    "required": ["id", "title", "goal", "turn", "characters", "minutes"]}}}, "required": ["sequences"]}
SCENELIST_SCHEMA = {"type": "object", "properties": {"scenes": {"type": "array", "items": {"type": "object", "properties": {
    "scene_id": {"type": "integer"}, "sequence": {"type": "integer"}, "heading": {"type": "string"}, "characters": {"type": "array", "items": {"type": "string"}}, "purpose": {"type": "string"},
    "change": {"type": "string"}, "beats": {"type": "array", "items": {"type": "string"}}, "est_duration_s": {"type": "number"}},
    "required": ["scene_id", "sequence", "heading", "characters", "purpose", "change", "beats", "est_duration_s"]}}}, "required": ["scenes"]}
TEXT_FINDINGS_SCHEMA = {"type": "object", "properties": {"findings": {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "string"}, "severity": {"type": "string", "enum": ["blocker", "major", "minor"]}, "problem": {"type": "string"}, "fix": {"type": "string"}, "keep": {"type": "string"}},
    "required": ["id", "severity", "problem", "fix", "keep"]}}, "overall": {"type": "string"}}, "required": ["findings", "overall"]}

WRITER_SYSTEM = ("You are a screenwriter. Write in Fountain screenplay format: each scene starts with a heading line in capitals (INT. PLACE - TIME or EXT. PLACE - TIME), then action lines in the present tense, "
                 "and dialogue as the character's NAME IN CAPITALS on its own line followed by what they say (a parenthetical on its own line is optional). Never use markdown. "
                 "Write only what the camera can see and the microphone can hear; no internal thoughts, no camera directions. Wrap every scene in markers exactly like this: a line '=== SCENE 7 ===' "
                 "before the scene, with the scene id given to you. Return only the scenes, nothing else.")


class WritingError(Exception):
    pass


# ====================================================================== project state
def detect_overrides(text: str) -> dict:
    """Intake phrases that choose how the script is written: 'use Cydonia', 'Qwen only', 'no script'."""
    t, out = text.lower(), {}
    if re.search(r"\buse cydonia\b|\bcydonia (writes|to write)\b|\blet cydonia\b", t):
        out["writer"] = "cydonia"
    elif re.search(r"\bqwen only\b|\buse qwen\b|\bonly qwen\b|\bqwen (writes|to write)\b", t):
        out["writer"] = "qwen"
    if re.search(r"\b(no|skip the|without a|don'?t need a) script\b", t):
        out["skip"] = True
    mode, _ = audio_plan.explicit(text)                       # 'it's instrumental', 'just the music' -> use the audio as is; 'replace the audio' -> write a script
    if mode:
        out["audio"] = mode
    return out


def state(p: Project) -> dict:
    w = p.data.setdefault("writing", {})
    w.setdefault("route", None)
    w.setdefault("status", "idle")
    w.setdefault("written_by_fallback", False)
    w.setdefault("notices", [])
    w.setdefault("levels", {})
    w.setdefault("log", [])
    return w


def script(p: Project) -> dict:
    return p.data.setdefault("script", {"title": "", "scenes": [], "flags": [], "rounds": [], "approved": None})


def lv(p: Project, name: str) -> dict:
    return state(p)["levels"].setdefault(name, {"reviews": 0, "revisions": 0})


def notice(app: "App", p: Project, msg: str) -> None:
    w = state(p)
    w["notices"].append({"t": now(), "msg": msg})
    del w["notices"][:-20]
    app.log(f"writing: {msg}", "warn")


def wlog(p: Project, kind: str, **kw) -> None:
    w = state(p)
    w["log"].append({"t": now(), "kind": kind, **kw})
    del w["log"][:-200]


def scene_dict(p: Project) -> dict[int, dict]:
    return {s["scene_id"]: s for s in script(p)["scenes"]}


def full_text(p: Project, ids: list[int] | None = None) -> str:
    return "\n\n".join(f"=== SCENE {s['scene_id']} ===\n{s['text']}" for s in sorted(script(p)["scenes"], key=lambda s: s["scene_id"]) if ids is None or s["scene_id"] in ids)


# ====================================================================== model calls
async def ask_qwen(app: "App", system: str, user: str, schema: dict | None = None, temp: float = 0.2, why: str = "") -> dict | str:
    """Orchestrator/critic calls. Structured output; invalid JSON is retried once with the schema repeated, then raises."""
    cfg = app.cfg
    await app.vram.to_planner(why)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    opts = {"num_ctx": cfg.planner_ctx, "temperature": temp, "num_predict": 8192}
    for attempt in range(2):
        m = await app.ollama.chat(cfg.planner_model, msgs, think=False, fmt=schema, options=opts, keep_alive=cfg.planner_keep_alive)
        if schema is None:
            return (m.get("content") or "").strip()
        try:
            return json.loads(m["content"])
        except Exception:
            msgs = msgs + [{"role": "assistant", "content": m.get("content", "")}, {"role": "user", "content": "That was not valid JSON for this schema. Answer again with ONLY JSON matching: " + json.dumps(schema)}]
    raise WritingError("Qwen returned invalid JSON twice")


async def ask_writer(app: "App", p: Project, system: str, user: str, temp: float = 0.85) -> str:
    """The prose writer. If it is not installed or fails twice, Qwen writes instead and the script is flagged written_by_fallback."""
    w = state(p)
    route = w["route"] or {}
    if route.get("writer", "qwen") != "qwen" and not w["written_by_fallback"]:
        last = None
        for attempt in range(2):
            try:
                rec = await textmodels.resolve(app, route["writer"])
                if not rec["installed"]:
                    raise WritingError(f"{rec['model']} is not installed in Ollama")
                await app.vram.to_llm(rec["model"], rec["run_ctx"], "writing")
                m = await app.ollama.chat(rec["model"], [{"role": "system", "content": system}, {"role": "user", "content": user}], think=False,
                                          options={"num_ctx": rec["run_ctx"], "temperature": temp, "top_p": 0.95, "repeat_penalty": 1.05, "num_predict": rec["max_output_tokens"]},
                                          keep_alive=app.cfg.planner_keep_alive)
                text = (m.get("content") or "").strip()
                if not text:
                    raise WritingError("the writer returned nothing")
                return text
            except Exception as e:  # noqa: BLE001
                last = e
        w["written_by_fallback"] = True
        notice(app, p, f"the writer model failed ({last}); Qwen is writing instead. The script is flagged written_by_fallback.")
    return await ask_qwen(app, system, user, None, temp, "writing (fallback)")


async def writer_limits(app: "App", p: Project) -> dict:
    route = state(p)["route"] or {}
    mid = "qwen" if route.get("writer", "qwen") == "qwen" or state(p)["written_by_fallback"] else route["writer"]
    try:
        return await textmodels.resolve(app, mid)
    except Exception:
        return {"max_chunk_tokens": 6000, "max_output_tokens": 4096}


# ====================================================================== routing
def decide_kind_defaults(kind: str, writer_installed: bool, override: str | None) -> dict:
    """Map a project kind to the routing record (writing spec: When the writing path is used). The user's override wins."""
    if kind == "structure_only":
        rec = {"writer": "qwen", "bible": "none", "review_rounds": 1}
    elif kind == "feature":
        rec = {"writer": "cydonia", "bible": "full", "review_rounds": 2}
    else:
        rec = {"writer": "cydonia", "bible": "light", "review_rounds": 2}
    if override in ("qwen", "cydonia"):
        rec["writer"] = override
    if rec["writer"] != "qwen" and not writer_installed:
        rec["writer"] = "qwen"
        rec["note"] = "the writer model is not installed, so Qwen writes"
    rec["fallback"] = "qwen"
    return rec


async def decide_route(app: "App", p: Project) -> dict:
    """The orchestrator decides per project and records the decision (like the image router's)."""
    w = state(p)
    over = w.get("override") or {}
    has_audio = any(a.get("kind") == "audio" for a in p.data.get("assets", []))
    j = await ask_qwen(app, "You classify a film project to decide how its script is written. Answer in JSON.",
                       f"Project brief:\n{brief_as_text(p)}\n\nSupplied files: {assets_text(p) or 'none'}\nThe user supplied audio: {has_audio}\n"
                       "Decide the project kind. A music video, ad, explainer or voiceover is structure_only. A short film or story where dialogue, voice or tone matter is short_narrative. "
                       "A feature-length film or any multi-act story is feature. needs_script is false only when a supplied song or recording drives the whole film.", ROUTE_SCHEMA, 0.1, "routing")
    kind = over.get("kind") or j["kind"]
    try:
        installed = (await textmodels.resolve(app, "cydonia"))["installed"]
    except Exception:
        installed = False
    rec = decide_kind_defaults(kind, installed, over.get("writer"))
    rec.update({"kind": kind, "needs_script": bool(j["needs_script"]) and not over.get("skip"), "reason": j["reason"] + (" (writer chosen by the user)" if over.get("writer") else ""), "overridden": bool(over)})
    w["route"] = rec
    p.save()
    return rec


def estimate(app: "App", p: Project, route: dict) -> dict:
    """A rough writing-time estimate shown before a long project starts (default budget: 2 review rounds per level, 12 sequences, one final review)."""
    target = float((p.data.get("brief") or {}).get("target_length_s") or 120)
    scenes = max(3, round(target / 60)) if route["kind"] != "feature" else max(12, round(target / 75))
    per_scene = 55 if route["writer"] != "qwen" else 40
    rounds = route["review_rounds"]
    secs = scenes * per_scene * (1 + 0.6 * rounds) + 60 * (2 * rounds + 3)
    if route["kind"] == "feature":
        secs += 12 * 240
    return {"scenes": scenes, "seconds": int(secs)}


# ====================================================================== brief, bible, plan
def _kv(items: list[dict]) -> dict:
    return {i["key"]: i["value"] for i in items if i.get("key")}


async def make_writing_brief(app: "App", p: Project) -> dict:
    j = await ask_qwen(app, "You are a story editor writing a one-page WRITING BRIEF for a screenwriter. Be concrete and specific; keep every constraint the user gave. Answer in JSON.",
                       f"Project brief:\n{brief_as_text(p)}\n\nSupplied files: {assets_text(p) or 'none'}\n\n"
                       "Produce: logline, tone and voice notes, characters (name, want, flaw, how they speak, an appearance written so an image model can draw them), locations (name, look, mood), "
                       "structure as acts and beats in order, the length target in seconds, and hard constraints (things that must or must not happen).", WBRIEF_SCHEMA, 0.3, "writing brief")
    state(p)["brief"] = j
    script(p)["title"] = script(p).get("title") or p.data["title"]
    p.save()
    return j


async def make_bible(app: "App", p: Project, level: str) -> dict:
    wb = state(p)["brief"]
    kinds = "characters, locations and tone notes" if level == "light" else "characters, locations, rules of the world, objects that move between scenes, a timeline, and tone and voice"
    j = await ask_qwen(app, "You build a story bible used to keep a script consistent. Answer in JSON.",
                       f"Writing brief:\n{json.dumps(wb)}\n\nBuild a {level} bible with {kinds}. For each entry give the name, aliases, trigger keywords (words that should pull this entry into the writer's prompt), "
                       "and `always` = true only for the tone entry and the timeline. Fields: character -> age, appearance (written so image models can use it), want, flaw, speech_style (with two sample lines), "
                       "relationships, secrets; location -> look, layout, mood, nearby; rule -> text; object -> text, location, owner; timeline -> text; tone -> genre, narration, avoid (phrases and habits to avoid).", BIBLE_SCHEMA, 0.3, "story bible")
    entries = []
    for i, e in enumerate(j["entries"]):
        entries.append({"id": f"{e['type']}_{re.sub(r'[^a-z0-9]+', '_', e['name'].lower()).strip('_')}", "type": e["type"], "name": e["name"], "aliases": e["aliases"], "keywords": e["keywords"],
                        "always": bool(e["always"]) or e["type"] in ("tone", "timeline"), "fields": _kv(e["fields"])})
    bible = {"level": level, "entries": entries, "updated": now()}
    p.data["bible"] = bible
    _write(p, "bible/bible.json", bible)
    p.save()
    return bible


async def make_scene_plan(app: "App", p: Project, scene_budget: int | None = None) -> list[dict]:
    wb, bible = state(p)["brief"], p.data.get("bible")
    target = float(wb.get("target_length_s") or (p.data["brief"].get("target_length_s") or 120))
    n = scene_budget or max(2, round(target / 60))
    j = await ask_qwen(app, "You plan the scenes of a script. Answer in JSON.",
                       f"Writing brief:\n{json.dumps(wb)}\n\nBible characters and locations: {[e['name'] for e in (bible or {}).get('entries', []) if e['type'] in ('character', 'location')]}\n\n"
                       f"Plan about {n} scenes (target {target:.0f} seconds in total, so each scene about {target / n:.0f} s). Number them from 1. Heading in capitals as 'INT. PLACE - TIME'. "
                       "For each: the characters present (use the bible names), the purpose, 2-4 beats, and the estimated duration. Every scene must be filmable by an image and video model: no crowds speaking, no more than 3 characters in frame.",
                       PLAN_SCHEMA, 0.3, "scene plan")
    plan = [{**s, "scene_id": i} for i, s in enumerate(sorted(j["scenes"], key=lambda s: s["scene_id"]), 1)]
    state(p)["plan"] = plan
    p.save()
    return plan


# ====================================================================== drafting
def _bible_block(p: Project, text: str) -> str:
    ents = sl.triggered(p.data.get("bible") or {}, text)
    return "\n".join("- " + (e.get("st_text") or sl.entry_text(e)) for e in ents) or "(none)"


def _voice(p: Project) -> str:
    wb = state(p).get("brief") or {}
    return f"Tone and voice: {wb.get('tone_voice', '')}\nMust: {'; '.join(wb.get('must', []))}\nMust not: {'; '.join(wb.get('must_not', []))}"


def _chunk_plan(plan: list[dict], max_out: int) -> list[list[dict]]:
    chunks, cur, tok = [], [], 0
    for s in plan:
        est = int(float(s.get("est_duration_s") or 60) * 6) + 150
        if cur and tok + est > max_out * 0.7:
            chunks.append(cur)
            cur, tok = [], 0
        cur.append(s)
        tok += est
    return chunks + ([cur] if cur else [])


async def _write_chunk(app: "App", p: Project, ids: list[int], user_body: str, names: set[str], attempts: int = 2) -> tuple[dict[int, str], dict[int, list[str]]]:
    """Ask the writer for `ids`, parse, format-check; mechanical failures go straight back (not a review round). Returns (good scenes, remaining problems)."""
    good: dict[int, str] = {}
    problems: dict[int, list[str]] = {}
    want = list(ids)
    body = user_body
    for attempt in range(attempts + 1):
        text = await ask_writer(app, p, WRITER_SYSTEM, body)
        got = sl.parse_scenes(text)
        problems = {}
        for sid in want:
            if sid not in got:
                problems[sid] = ["the scene is missing from your answer"]
                continue
            probs = sl.format_check(got[sid], names)
            if probs:
                problems[sid] = probs
            else:
                good[sid] = got[sid]
        want = [s for s in want if s not in good]
        if not want:
            return good, {}
        body = user_body + "\n\nFIX ONLY THESE (mechanical format problems), returning just these scenes in the same format:\n" + "\n".join(f"- scene {s}: {'; '.join(problems.get(s, ['missing']))}" for s in want)
    # out of tries: keep whatever came back for the failing scenes so nothing is lost, flagged by the caller
    for s in want:
        if s in got and s not in good:
            good.setdefault(s, got[s])
    return good, {s: problems.get(s, ["missing"]) for s in want}


async def draft_scenes(app: "App", p: Project, plan: list[dict], emit: Callable = lambda *a, **k: None) -> None:
    """Writer drafts the planned scenes chunk by chunk and the app splices them into one script."""
    lim = await writer_limits(app, p)
    names = sl.known_names(p.data.get("bible"))
    sc = script(p)
    done: dict[int, str] = {}
    summaries: dict[int, str] = {s["scene_id"]: sl.one_line(s["text"]) for s in sc["scenes"]}
    for chunk in _chunk_plan(plan, lim.get("max_output_tokens", 4096)):
        ids = [s["scene_id"] for s in chunk]
        plan_text = "\n".join(f"Scene {s['scene_id']}: {s['heading']} | characters: {', '.join(s['characters'])} | purpose: {s['purpose']} | beats: {'; '.join(s['beats'])} | about {s['est_duration_s']:.0f} s" for s in chunk)
        prev = "\n".join(f"- scene {k}: {v}" for k, v in sorted(summaries.items()) if k < ids[0])[-1800:]
        user = (f"{_voice(p)}\n\nLogline: {(state(p).get('brief') or {}).get('logline', '')}\n\nRelevant bible entries:\n{_bible_block(p, plan_text)}\n\n"
                f"Story so far (one line per scene):\n{prev or '(this is the start)'}\n\nWrite these scenes in full (ids {ids}); keep to the plan and the voice notes:\n{plan_text}")
        good, bad = await _write_chunk(app, p, ids, user, names)
        for sid, text in good.items():
            done[sid] = text
            summaries[sid] = sl.one_line(text)
        for sid, probs in bad.items():
            sc.setdefault("flags", []).append({"scenes": [sid], "severity": "major", "note": "format problems the writer did not fix: " + "; ".join(probs), "status": "needs_review", "kind": "format"})
        emit("script", state="drafted", scenes=sorted(done))
    by_plan = {s["scene_id"]: s for s in plan}
    sc["scenes"] = [{"scene_id": sid, "heading": by_plan[sid]["heading"], "text": done[sid], "status": "draft", "flags": [], "versions": []} for sid in sorted(done)]
    for sid in missing_after(done, plan):
        sc["flags"].append({"scenes": [sid], "severity": "blocker", "note": "this scene was never written", "status": "needs_review", "kind": "missing"})
    wlog(p, "drafted", scenes=sorted(done))
    p.save()


def missing_after(done: dict, plan: list[dict]) -> list[int]:
    return [s["scene_id"] for s in plan if s["scene_id"] not in done]


# ====================================================================== review loop
def _renumber(findings: list[dict], prefix: str, valid: set[int]) -> list[dict]:
    out = []
    for i, f in enumerate(findings, 1):
        f = dict(f)
        f["scenes"] = [s for s in f.get("scenes", []) if s in valid] or sorted(valid)[:1]
        f["id"] = f.get("id") or f"{prefix}{i:02d}"
        out.append(f)
    return out


async def review(app: "App", p: Project, level: str, round_no: int, scope: list[int] | None, prior: list[dict] | None = None) -> dict:
    """One narrow Qwen review of the script (or a scope of it): numbered findings with quotes, or the status of every earlier finding."""
    sc = scene_dict(p)
    valid = set(scope or sc)
    text = full_text(p, scope)
    base = (f"Writing brief:\n{json.dumps(state(p).get('brief'))}\n\nBible:\n" + "\n".join("- " + sl.entry_text(e) for e in (p.data.get("bible") or {}).get("entries", [])) + f"\n\nSCRIPT:\n{text}\n")
    cats = ", ".join(CATEGORIES)
    if round_no == 1 or not prior:
        j = await ask_qwen(app, "You are a script editor. Review one script against its brief and bible. Every finding must quote the script, name the scenes, and say exactly what to change; vague notes like 'pacing feels off' are useless. "
                                f"Categories: {cats}. Severity: blocker = breaks the story or violates the brief; major = a reader would notice; minor = polish. visual_feasibility = scenes an image/video model cannot film (e.g. a 40-person conversation). "
                                "Also say in `keep` what must be preserved when the scene is rewritten. `overall`: one paragraph on what works. Answer in JSON.", base + f"\nThis is review round {round_no}.", CRITIQUE_SCHEMA, 0.1, "review")
        fs = _renumber(j["findings"], "C", valid)
        return {"round": round_no, "findings": fs, "overall": j["overall"], "statuses": {}, "new_findings": []}
    j = await ask_qwen(app, "You are checking whether a revision fixed earlier findings. For EACH earlier finding, by id, give a status: fixed, partly, not_fixed, or regressed (the revision broke something that was fine). "
                            "Never restate an earlier finding as a new one. Add NEW findings only if they are blocker or major. Answer in JSON.",
                       base + f"\nEARLIER FINDINGS (round {round_no - 1}):\n{json.dumps([{k: f[k] for k in ('id', 'scenes', 'severity', 'problem', 'fix')} for f in prior])}\n\nThis is review round {round_no}.", ROUND2_SCHEMA, 0.1, "review")
    return {"round": round_no, "findings": [], "overall": j["overall"], "statuses": {s["id"]: s["status"] for s in j["statuses"]}, "status_notes": {s["id"]: s["note"] for s in j["statuses"]},
            "new_findings": _renumber([f for f in j["new_findings"] if f["id"] not in {x["id"] for x in prior}], "N", valid)}


async def revise(app: "App", p: Project, level: str, findings: list[dict], emit: Callable = lambda *a, **k: None) -> list[int]:
    """Hand findings to the writer in chunks (grouped by scene, sized to its limit), splice the rewritten scenes back by id. Returns the ids that changed."""
    lim = await writer_limits(app, p)
    names = sl.known_names(p.data.get("bible"))
    sc = script(p)
    texts = {s["scene_id"]: s["text"] for s in sc["scenes"]}
    summaries = {sid: sl.one_line(t) for sid, t in texts.items()}
    voice = _voice(p)

    def overhead(ids: list[int]) -> int:
        blk = _bible_block(p, " ".join(texts.get(i, "") for i in ids))
        return sl.est_tokens(blk) + sl.est_tokens(voice) + 120 + 80 * len(ids)

    changed: list[int] = []
    for chunk in sl.make_chunks(findings, texts, lim["max_chunk_tokens"], overhead):
        ids = chunk["scenes"]
        before = summaries.get(ids[0] - 1, "")
        after = summaries.get(ids[-1] + 1, "")
        scenes_txt = "\n\n".join(f"=== SCENE {i} ===\n{texts[i]}" for i in ids)
        fs = "\n".join(sl._finding_text(f) for f in chunk["findings"])
        user = (f"{voice}\n\nRelevant bible entries:\n{_bible_block(p, scenes_txt)}\n\nScene before (one line): {before or '(none)'}\nScene after (one line): {after or '(none)'}\n\n"
                f"Rewrite these scenes in full. Change only what the findings require. Preserve everything in the KEEP notes. Return the scenes in the same format, with the same ids. "
                f"Do not add or drop scenes unless a finding says to.\n\nFINDINGS:\n{fs}\n\nSCENES:\n{scenes_txt}")
        good, bad = await _write_chunk(app, p, ids, user, names, attempts=1)
        spliced, rejected = sl.splice(sc["scenes"], {k: v for k, v in good.items() if k not in bad}, names, set(ids))
        for sid in spliced:
            texts[sid] = scene_dict(p)[sid]["text"]
            summaries[sid] = sl.one_line(texts[sid])
        changed += spliced
        for sid in set(bad) | set(rejected):
            for f in chunk["findings"]:
                if sid in f["scenes"]:
                    f["unresolved_format"] = True
            sc["flags"].append({"scenes": [sid], "severity": "major", "note": "the writer could not return this scene in a valid format, so the earlier version was kept; findings: " + ", ".join(f["id"] for f in chunk["findings"] if sid in f["scenes"]),
                                "status": "needs_review", "kind": "unresolved_format"})
        emit("script", state="revised", scenes=sorted(set(changed)))
    return sorted(set(changed))


async def review_cycle(app: "App", p: Project, level: str, scope: list[int] | None, first_findings: list[dict] | None = None, emit: Callable = lambda *a, **k: None) -> None:
    """The capped loop: at most `review_rounds` reviews and as many revisions, then move on whether or not Qwen is satisfied.
    Fresh draft: review 1 -> revise -> review 2 -> final revision.  User feedback pass: revise -> review 1 -> revise -> review 2."""
    route = state(p)["route"]
    cap = route["review_rounds"]
    st = lv(p, level)
    st["reviews"], st["revisions"] = 0, 0           # a new pass has its own cap
    sc = script(p)
    findings, prior = first_findings, None
    last_review: dict | None = None
    if findings is None:
        last_review = await review(app, p, level, 1, scope)
        st["reviews"] = 1
        prior = last_review["findings"]
        sc["rounds"].append({"level": level, "kind": "review", "round": 1, "findings": [{k: f[k] for k in ("id", "scenes", "severity", "category", "problem")} for f in prior], "overall": last_review["overall"]})
        findings = sl.select_round1(prior)
        p.save()
    while st["revisions"] < cap and findings:
        changed = await revise(app, p, level, findings, emit)
        st["revisions"] += 1
        sc["rounds"].append({"level": level, "kind": "revision", "n": st["revisions"], "findings": [f["id"] for f in findings], "changed_scenes": changed})
        findings = []                      # handed to the writer: whether they landed is for the next review / the final check to say
        p.save()
        if st["reviews"] >= cap:
            break
        last_review = await review(app, p, level, st["reviews"] + 1, scope, prior or findings)
        st["reviews"] += 1
        stat = last_review["statuses"]
        sc["rounds"].append({"level": level, "kind": "review", "round": st["reviews"], "statuses": stat, "new": [{k: f[k] for k in ("id", "scenes", "severity", "problem")} for f in last_review["new_findings"]], "overall": last_review["overall"]})
        findings = sl.select_round2(prior or findings, stat, last_review["new_findings"])
        prior = (prior or []) + last_review["new_findings"]
        p.save()
    # findings the cap left no revision for are flagged, not looped (what the LAST revision did not fix is reported by final_check)
    for f in findings or []:
        sc["flags"].append({"scenes": f["scenes"], "severity": f["severity"], "note": f"{f['id']} still open after the last revision: {f['problem']}", "status": "needs_review", "kind": "open_finding", "finding": f["id"],
                            "disputed": True})
    wlog(p, "cycle", level=level, reviews=st["reviews"], revisions=st["revisions"], open=len(findings or []))
    p.save()


async def final_check(app: "App", p: Project, scope: list[int] | None) -> None:
    """One short Qwen pass with no loop: whatever is still wrong becomes a flag on the script."""
    text = full_text(p, scope)
    if sl.est_tokens(text) > app.cfg.planner_ctx * 0.55:       # feature length: the whole script does not fit, so check a compact form (heading, summary, opening lines)
        text = "\n\n".join(f"SCENE {s['scene_id']}: " + " / ".join(l.strip() for l in s["text"].splitlines()[:7] if l.strip())[:600] for s in sorted(script(p)["scenes"], key=lambda s: s["scene_id"]))
    j = await ask_qwen(app, "You do a last quick check of a finished script against its brief. List only problems a reader would still notice (blocker, major) or leave the list empty. Answer in JSON.",
                       f"Writing brief:\n{json.dumps(state(p).get('brief'))}\n\nSCRIPT:\n{text}", FINAL_SCHEMA, 0.1, "final check")
    sc = script(p)
    for r in j["remaining"]:
        if r["severity"] in ("blocker", "major"):
            sc["flags"].append({"scenes": r["scenes"], "severity": r["severity"], "note": r["note"], "status": "needs_review", "kind": "final_check"})
    sc["final_note"] = j["note"]
    p.save()


# ====================================================================== outputs
def _write(p: Project, rel: str, data) -> None:
    f = p.dir / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(data if isinstance(data, str) else json.dumps(data, indent=2))


async def build_scenes_json(app: "App", p: Project) -> list[dict]:
    """scenes.json is generated by Qwen from the script (not by the writer, so the writer is not distracted by format); counts and dialogue come from code."""
    bible = p.data.get("bible") or {}
    chars = {e["name"].upper(): e["id"] for e in bible.get("entries", []) if e["type"] == "character"}
    for e in bible.get("entries", []):
        if e["type"] == "character":
            for a in e.get("aliases", []):
                chars[a.upper()] = e["id"]
    locs = [e["id"] for e in bible.get("entries", []) if e["type"] == "location"]
    scenes = sorted(script(p)["scenes"], key=lambda s: s["scene_id"])
    meta: dict[int, dict] = {}
    for i in range(0, len(scenes), 4):
        batch = scenes[i:i + 4]
        j = await ask_qwen(app, "You summarise script scenes for a storyboard stage. Answer in JSON.",
                           f"Known location ids (use one of these when the scene is set there, otherwise invent a short snake_case id): {locs}\n\n" + full_text(p, [s["scene_id"] for s in batch]) +
                           "\n\nFor each scene give the location_id, a one-sentence summary, 2-5 visual_beats (things a camera can SEE: concrete images, no thoughts), and est_duration_s.", META_SCHEMA, 0.2, "scenes.json")
        meta.update({m["scene_id"]: m for m in j["scenes"]})
    out = []
    for s in scenes:
        m = meta.get(s["scene_id"], {})
        said = sl.dialogue_lines(s["text"])
        present = {chars[c.upper()] for c in sl.cues(s["text"]) if c.upper() in chars}
        present |= {e["id"] for e in sl.triggered(bible, s["text"]) if e["type"] == "character"}
        flags = [f for f in script(p)["flags"] if s["scene_id"] in f.get("scenes", [])]
        out.append({"scene_id": s["scene_id"], "heading": s["text"].splitlines()[0].strip(), "characters": sorted(present), "location_id": m.get("location_id") or re.sub(r"[^a-z0-9]+", "_", s["text"].splitlines()[0].lower()).strip("_")[:40],
                    "summary": m.get("summary", sl.one_line(s["text"])), "visual_beats": m.get("visual_beats", []), "dialogue_lines": len(said), "dialogue": said,
                    "est_duration_s": m.get("est_duration_s") or max(10, len(s["text"]) // 12), "status": "draft", "flags": [f["note"] for f in flags]})
    script(p)["meta"] = out
    return out


async def finalize(app: "App", p: Project) -> None:
    sc = script(p)
    await final_check(app, p, None)
    meta = await build_scenes_json(app, p)
    _write(p, "script/script.fountain", sl.to_fountain(sc["scenes"], sc.get("title", "")))
    _write(p, "script/scenes.json", meta)
    if p.data.get("bible"):
        _write(p, "bible/bible.json", p.data["bible"])
    w = state(p)
    w["status"] = "ready"
    sc["written_by_fallback"] = w["written_by_fallback"]
    wlog(p, "ready", flags=len(sc["flags"]))
    p.save()


# ====================================================================== entry points
async def start(app: "App", p: Project, emit: Callable = lambda *a, **k: None) -> str:
    """Route, write and review the script. Returns 'skipped' (no script needed), 'treatment' (feature: waiting for the treatment approval) or 'ready'."""
    w = state(p)
    sc = script(p)
    sc.update({"scenes": [], "flags": [], "rounds": [], "approved": None})
    w["status"], w["written_by_fallback"], w["levels"] = "routing", False, {}
    # 1) what is the supplied audio, and what do we do with it? (before anything is transcribed or written)
    plan = await audio_plan.decide(app, p, (w.get("override") or {}).get("audio"))
    p.data["audio_plan"] = plan
    for a in p.data["assets"]:                    # "write a script and make new audio" sets the supplied audio aside; any other plan uses it
        if a["kind"] == "audio":
            a["role"] = "ignore" if plan["mode"] == "script" else ("master" if a.get("role") == "ignore" else a.get("role"))
    if plan["mode"] in ("as_is", "transcribe"):
        kind = "audio_only" if plan["mode"] == "as_is" else "audio_driven"
        w["route"] = {"writer": "none", "bible": "none", "review_rounds": 0, "fallback": "qwen", "kind": kind, "needs_script": False, "reason": plan["reason"], "overridden": plan["by"] == "user", "audio": plan["mode"]}
        w["status"] = "as_is" if plan["mode"] == "as_is" else "audio"
        if plan["mode"] == "as_is":                # instrumental: no transcript, no script. Anything left from an earlier try is dropped
            p.data.pop("transcript", None)
        p.save()
        return "as_is" if plan["mode"] == "as_is" else "audio"
    # 2) a script has to be written (no audio, or the user asked for new audio): route it to the right writer
    route = await decide_route(app, p)
    if p.master_audio() is None and any(a["kind"] == "audio" for a in p.data["assets"]):
        route["needs_script"] = True               # the supplied audio was set aside on purpose
    if not route["needs_script"]:
        gates.skip_script(p, "no script needed")
        w["status"] = "skipped"
        p.save()
        return "skipped"
    w["estimate"] = estimate(app, p, route)
    if route["kind"] == "feature":
        return await start_feature(app, p, emit)
    w["status"] = "briefing"
    await make_writing_brief(app, p)
    if route["bible"] != "none":
        w["status"] = "bible"
        await make_bible(app, p, route["bible"])
    w["status"] = "planning"
    plan = await make_scene_plan(app, p)
    w["status"] = "drafting"
    await draft_scenes(app, p, plan, emit)
    w["status"] = "reviewing"
    await review_cycle(app, p, "script", None, None, emit)
    await finalize(app, p)
    return "ready"


async def feedback_to_findings(app: "App", p: Project, feedback: str, scene_ids: list[int] | None) -> list[dict]:
    """The user's free-text feedback becomes findings in the critique format, so the writer gets the same kind of instruction as from a review."""
    valid = set(scene_dict(p))
    j = await ask_qwen(app, "Turn a user's feedback on a script into critique findings: name the scenes it touches, quote the script, say what to change and what to keep. Severity major. Answer in JSON.",
                       f"Scenes available: {sorted(valid)}\nThe user asked about scenes: {scene_ids or 'any'}\n\nFEEDBACK: {feedback}\n\nSCRIPT:\n{full_text(p, scene_ids)}", CRITIQUE_SCHEMA, 0.1, "feedback")
    fs = _renumber(j["findings"], "H", set(scene_ids) if scene_ids else valid)
    for f in fs:
        f["severity"] = "major" if f["severity"] == "minor" else f["severity"]
    return fs


async def rewrite(app: "App", p: Project, feedback: str, scene_ids: list[int] | None = None, emit: Callable = lambda *a, **k: None) -> None:
    """The user asks for a rewrite with feedback: a new writer pass with the same two-round cap."""
    w = state(p)
    sc = script(p)
    sc["flags"] = [f for f in sc["flags"] if scene_ids and not set(f.get("scenes", [])) & set(scene_ids)] if scene_ids else []
    w["status"] = "revising"
    fs = await feedback_to_findings(app, p, feedback, scene_ids)
    wlog(p, "user_feedback", feedback=feedback, findings=[f["id"] for f in fs])
    await review_cycle(app, p, "script", None, fs, emit)
    await finalize(app, p)


LINK_SCHEMA = {"type": "object", "properties": {"assignments": {"type": "array", "items": {"type": "object", "properties": {"shot_id": {"type": "string"}, "scene_id": {"type": "integer"}},
                                                                                                "required": ["shot_id", "scene_id"]}}}, "required": ["assignments"]}


async def link_shots(app: "App", p: Project) -> int:
    """Every storyboard shot must say which script scene it covers (the stale-asset rule for script edits depends on it). The storyboard writer sometimes omits `scene_id`
    on later batches, so shots without a valid one are assigned here. Shots are in script order, so assignments never go backwards."""
    meta = script(p).get("meta") or []
    valid = {m["scene_id"] for m in meta}
    shots = p.data["shots"]
    missing = [s for s in shots if s.get("scene_id") not in valid]
    if not meta or not missing:
        return 0
    j = await ask_qwen(app, "You match storyboard shots to the script scenes they come from. Shots are listed in script order, so the scene numbers never go down from one shot to the next. Answer in JSON.",
                       "SCENES:\n" + json.dumps([{"scene_id": m["scene_id"], "summary": m["summary"], "visual_beats": m["visual_beats"]} for m in meta]) + "\n\nSHOTS (scene_id may be set already):\n" +
                       json.dumps([{"shot_id": s["id"], "scene_id": s.get("scene_id") if s.get("scene_id") in valid else None, "what": (s.get("keyframe_prompt") or "")[:220]} for s in shots]) +
                       "\n\nGive a scene_id for every shot whose scene_id is null.", LINK_SCHEMA, 0.0, "link shots to scenes")
    given = {a["shot_id"]: a["scene_id"] for a in j["assignments"] if a["scene_id"] in valid}
    last = min(valid)
    for s in shots:                                 # monotonic: keep known ids, fill gaps from the answer or the previous shot
        cur = s.get("scene_id") if s.get("scene_id") in valid else given.get(s["id"], last)
        s["scene_id"] = max(cur, last) if s.get("scene_id") not in valid else cur
        last = max(last, s["scene_id"])
    p.save()
    return len(missing)


def edit_scene(p: Project, scene_id: int, text: str) -> list[int]:
    """The user edits a scene by hand: it is saved as the current version (the old one is kept), format-checked, and the scene's meta is marked for refresh."""
    s = scene_dict(p).get(scene_id)
    if not s:
        raise KeyError(scene_id)
    probs = sl.format_check(text, None)
    if probs:
        raise ValueError("; ".join(probs))
    s.setdefault("versions", []).append({"text": s["text"], "by": "writer"})
    del s["versions"][:-4]
    s["text"] = text.strip()
    s["edited_by_user"] = True
    script(p)["flags"] = [f for f in script(p)["flags"] if scene_id not in f.get("scenes", [])]     # the human looked at it: its flags are resolved
    for m in script(p).get("meta", []):
        if m["scene_id"] == scene_id:
            m["dialogue"] = sl.dialogue_lines(text)
            m["dialogue_lines"] = len(m["dialogue"])
            m["heading"] = text.splitlines()[0].strip()
    _write(p, "script/script.fountain", sl.to_fountain(script(p)["scenes"], script(p).get("title", "")))
    _write(p, "script/scenes.json", script(p).get("meta", []))
    p.save()
    return [scene_id]


def approve_script(p: Project) -> str:
    """The human gate: approve the script (short) or the finished script (feature)."""
    sc = script(p)
    if not sc.get("scenes") and (p.data.get("audio_plan") or {}).get("mode") == "as_is" and not (p.data.get("transcript") or {}).get("lines"):
        return gates.approve_gate(p, "script")     # instrumental music used as is: there is no script or transcript to approve, only the plan (and the song structure)
    if not sc.get("scenes") and (p.data.get("transcript") or {}).get("lines"):
        transcripts.approve(p)                     # audio-driven project: the approved transcript is what later stages read
        return gates.approve_gate(p, "script")
    for m in sc.get("meta", []):
        m["status"] = "approved"
    sc["approved"] = now()
    _write(p, "script/scenes.json", sc.get("meta", []))
    return gates.approve_gate(p, "script")


# ====================================================================== feature-length handling
async def _text_level(app: "App", p: Project, level: str, writer: str, make: Callable, key: str, upstream: str) -> None:
    """Treatment / outline / scene list: draft once, then at most `review_rounds` Qwen reviews and as many revisions, checked against the level above and the bible."""
    w = state(p)
    cap = w["route"]["review_rounds"]
    st = lv(p, level)
    st["reviews"], st["revisions"] = 0, 0
    sc = script(p)
    await make(None)
    findings = None
    while st["reviews"] < cap:
        j = await ask_qwen(app, "You are a script editor reviewing one level of a feature script against the level above it and the bible. List findings with id, severity, problem, fix and keep. Answer in JSON.",
                           f"LEVEL ABOVE:\n{upstream}\n\nBIBLE:\n" + "\n".join("- " + sl.entry_text(e) for e in (p.data.get('bible') or {}).get('entries', [])) + f"\n\nTHIS LEVEL ({level}):\n{json.dumps(w['feature'][key]) if not isinstance(w['feature'][key], str) else w['feature'][key]}",
                           TEXT_FINDINGS_SCHEMA, 0.1, f"{level} review")
        st["reviews"] += 1
        findings = [f for f in j["findings"] if f["severity"] in ("blocker", "major")]
        sc["rounds"].append({"level": level, "kind": "review", "round": st["reviews"], "findings": [{k: f[k] for k in ("id", "severity", "problem")} for f in j["findings"]], "overall": j["overall"]})
        if not findings or st["revisions"] >= cap:
            break
        await make(findings)
        st["revisions"] += 1
        sc["rounds"].append({"level": level, "kind": "revision", "n": st["revisions"], "findings": [f["id"] for f in findings]})
        p.save()
    for f in (findings if st["reviews"] >= cap and findings else []):
        sc["flags"].append({"scenes": [], "level": level, "severity": f["severity"], "note": f"{level}: {f['id']} still open — {f['problem']}", "status": "needs_review", "kind": "open_finding"})
    p.save()


async def start_feature(app: "App", p: Project, emit: Callable) -> str:
    w = state(p)
    w["feature"] = {"stage": "treatment", "treatment": "", "outline": [], "scene_list": []}
    w["status"] = "briefing"
    await make_writing_brief(app, p)
    w["status"] = "bible"
    await make_bible(app, p, "full")
    w["status"] = "treatment"

    async def make(findings):
        wb = json.dumps(w["brief"])
        if findings is None:
            user = f"Writing brief:\n{wb}\n\nBible:\n" + "\n".join("- " + sl.entry_text(e) for e in p.data["bible"]["entries"]) + "\n\nWrite a TREATMENT: two to five pages of prose covering the whole story, present tense, no dialogue formatting."
        else:
            user = f"Writing brief:\n{wb}\n\nCURRENT TREATMENT:\n{w['feature']['treatment']}\n\nRewrite the whole treatment. Change only what the findings need; preserve KEEP notes.\n" + "\n".join(sl._finding_text({**f, "scenes": []}) for f in findings)
        w["feature"]["treatment"] = await ask_writer(app, p, "You are a screenwriter writing a film treatment in plain prose.", user)

    await _text_level(app, p, "treatment", "writer", make, "treatment", json.dumps(w["brief"]))
    w["feature"]["stage"] = "treatment_review"
    w["status"] = "awaiting_treatment"
    _write(p, "script/treatment.md", w["feature"]["treatment"])
    p.save()
    return "treatment"


async def continue_feature(app: "App", p: Project, emit: Callable) -> str:
    """After the treatment is approved: outline -> scene list -> scene drafts by sequence (each with its own capped loop) -> final whole-script pass."""
    w = state(p)
    f = w["feature"]
    sc = script(p)
    bible_txt = "\n".join("- " + sl.entry_text(e) for e in p.data["bible"]["entries"])
    # ---- outline (Qwen: structure)
    w["status"] = "outline"

    async def make_outline(findings):
        user = f"TREATMENT:\n{f['treatment']}\n\nBible:\n{bible_txt}\n\nSplit the story into acts and sequences of roughly 8 to 15 minutes (at most 12 sequences). For each: id from 1, title, goal, turn, characters, minutes."
        if findings:
            user += f"\n\nCURRENT OUTLINE: {json.dumps(f['outline'])}\nFix only these findings:\n" + "\n".join(sl._finding_text({**x, 'scenes': []}) for x in findings)
        f["outline"] = (await ask_qwen(app, "You structure feature films. Answer in JSON.", user, OUTLINE_SCHEMA, 0.3, "outline"))["sequences"][:12]

    await _text_level(app, p, "outline", "qwen", make_outline, "outline", f["treatment"])

    # ---- scene list (Qwen)
    w["status"] = "scene list"

    async def make_list(findings):
        user = f"OUTLINE: {json.dumps(f['outline'])}\n\nTREATMENT:\n{f['treatment']}\n\nBible:\n{bible_txt}\n\nList every scene: scene_id from 1 across the whole film, its sequence id, heading (INT./EXT. PLACE - TIME), characters (bible names), purpose, the one thing that changes, 2-3 beats, estimated seconds. Every scene must be filmable (no crowd conversations, at most 3 characters in frame)."
        if findings:
            user += f"\n\nCURRENT LIST: {json.dumps(f['scene_list'])}\nFix only these findings:\n" + "\n".join(sl._finding_text({**x, 'scenes': []}) for x in findings)
        j = await ask_qwen(app, "You break outlines into scene lists. Answer in JSON.", user, SCENELIST_SCHEMA, 0.3, "scene list")
        f["scene_list"] = [{**s, "scene_id": i} for i, s in enumerate(sorted(j["scenes"], key=lambda s: s["scene_id"]), 1)]

    await _text_level(app, p, "scene_list", "qwen", make_list, "scene_list", json.dumps(f["outline"]))

    # ---- scenes, one sequence at a time
    ledger = p.data.setdefault("ledger", [])
    for seq in f["outline"]:
        w["status"] = f"writing sequence {seq['id']}/{len(f['outline'])}"
        plan = [s for s in f["scene_list"] if s["sequence"] == seq["id"]]
        if not plan:
            continue
        lim = await writer_limits(app, p)
        names = sl.known_names(p.data.get("bible"))
        ids = [s["scene_id"] for s in plan]
        recent = ledger[-3:]
        older = " ".join(e["summary"].split(".")[0] + "." for e in ledger[:-3])[-1500:]
        threads = [t for e in ledger for t in e.get("open_threads", [])][-12:]
        done_txt: dict[int, str] = {}
        for chunk in _chunk_plan(plan, lim.get("max_output_tokens", 4096)):
            cids = [s["scene_id"] for s in chunk]
            plan_text = "\n".join(f"Scene {s['scene_id']}: {s['heading']} | characters: {', '.join(s['characters'])} | purpose: {s['purpose']} | what changes: {s['change']} | beats: {'; '.join(s['beats'])}" for s in chunk)
            user = (f"{_voice(p)}\n\nSequence {seq['id']}: {seq['title']} — goal: {seq['goal']}; turn: {seq['turn']}\n\nRelevant bible entries:\n{_bible_block(p, plan_text)}\n\n"
                    f"Earlier in the film: {older or '(nothing yet)'}\nLast scenes in full detail: {json.dumps(recent)}\nOpen threads to pay off: {threads or 'none'}\n\nWrite these scenes in full (ids {cids}):\n{plan_text}")
            good, bad = await _write_chunk(app, p, cids, user, names)
            done_txt.update(good)
            for sid, probs in bad.items():
                sc["flags"].append({"scenes": [sid], "severity": "major", "note": "format problems the writer did not fix: " + "; ".join(probs), "status": "needs_review", "kind": "format"})
        by = {s["scene_id"]: s for s in plan}
        sc["scenes"] += [{"scene_id": sid, "heading": by[sid]["heading"], "text": t, "status": "draft", "flags": [], "versions": []} for sid, t in sorted(done_txt.items())]
        await review_cycle(app, p, f"sequence_{seq['id']}", ids, None, emit)
        for sid in ids:                                                # the continuity ledger: one entry per accepted scene
            s = scene_dict(p).get(sid)
            if not s:
                continue
            e = await ask_qwen(app, "You keep a continuity ledger of a film script. Answer in JSON.", f"Scene {sid}:\n{s['text']}\n\nWrite: a two-sentence summary, facts established (who learned what), state changes (injuries, objects moved, relationships, time of day, where each character is), and open threads (set-ups that need a payoff).", LEDGER_SCHEMA, 0.2, "ledger")
            ledger.append({"scene_id": sid, **e})
        _write(p, "bible/ledger.json", ledger)
        p.save()
    # ---- one final whole-script pass (flags only: no loop)
    w["status"] = "final pass"
    await finalize(app, p)
    f["stage"] = "done"
    return "ready"
