"""Gate 2: the reference board.

Every main character, recurring location and key prop gets 3 candidate images made in the approved look (look bible). Candidates are
critic-screened (anatomy + technical) and silently regenerated, so the user sees clean options. Per reference the user can:
  choose one of the 3 (it becomes the canonical reference) · regenerate with free-text feedback (3 new options; the feedback is added to that
  asset's prompt history so later rounds keep it) · keep and vary (3 small variations of the chosen one) · edit (one specific change, edit model).
Approve-all stays disabled until every reference has a chosen image. A character that needs several looks is simply several references.
The approved reference is what every keyframe containing it is generated from and checked against.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, TYPE_CHECKING

from . import gates, imagegen
from .store import Project, entity_prompt, now, ENTITY_CANVAS
from .styles import _ask

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

REVISE_SCHEMA = {"type": "object", "properties": {"prompt": {"type": "string"}, "negative": {"type": "string"}}, "required": ["prompt", "negative"]}
EDIT_SCHEMA = {"type": "object", "properties": {"instruction": {"type": "string", "description": "imperative edit instruction applying ONLY the requested change"}}, "required": ["instruction"]}


def candidates(entity: dict) -> list[dict]:
    return entity.setdefault("candidates", [])


def look_words(p: Project) -> tuple[str, str, str]:
    lb = p.data.get("look_bible") or p.data.get("look") or {}
    return lb.get("prefix", ""), lb.get("suffix", ""), lb.get("negative", "")


def ref_prompt(p: Project, entity: dict) -> str:
    """Neutral reference-sheet prompt for this asset in the approved look (+ the user's accumulated feedback)."""
    prefix, suffix, _ = look_words(p)
    base = entity.get("ref_prompt") or entity_prompt(entity["entity_type"], entity["visual"], "")
    fb = entity.get("feedback") or []
    return " ".join(x for x in (prefix, base, ("Requirements from the user: " + "; ".join(fb)) if fb else "", suffix) if x and x.strip())


def _specs(p: Project, entity: dict, kind: str, n: int, **extra) -> list[dict]:
    out = []
    for i in range(n):
        k = len(candidates(entity)) + 1 + i
        out.append({"id": f"{entity['id']}_c{k}", "entity": entity["id"], "kind": kind, "prompt": extra.get("prompt") or ref_prompt(p, entity), "negative": look_words(p)[2],
                    "attempts": [], "status": None, "cand_n": k, **{k_: v for k_, v in extra.items() if k_ != "prompt"}})
    return out


async def _run(app: "App", p: Project, specs: list[dict], emit: Callable, round_id: str, note: str = "") -> None:
    reg = app.router.registry()["models"]
    look = p.data["look"]
    entry = reg[look["model"]]
    ents = {e["id"]: e for e in p.data["entities"]}
    await app.vram.to_planner("reference prompts")
    for s in specs:   # prompts in the model's native style while the LLM is loaded
        if s["kind"] == "t2i":
            ad = await app.router.adapt_prompt(entry, s["prompt"], {"art_direction": look.get("project_look"), "references": "none"})
            s["send_prompt"], s["send_negative"] = ad["prompt"], ", ".join(x for x in (ad.get("negative", ""), s["negative"]) if x)

    async def render(s, seed, n):
        e = ents[s["entity"]]
        dest = f"entities/{e['id']}/cand_{s['cand_n']}_a{n}.png"
        (p.dir / dest).parent.mkdir(parents=True, exist_ok=True)
        prog = lambda pr: emit("progress", shot=e["id"], stage="keyframe", value=pr.get("value", 0), max=pr.get("max", 0))
        canvas = ENTITY_CANVAS.get(e["entity_type"]) or p.canvas()
        if s["kind"] in ("edit", "vary"):
            return await imagegen.render_edit(app, p, s["edit_instruction"], [s["source_file"]], seed, canvas, dest, prog)
        return await imagegen.render_t2i(app, p, entry, s.get("send_prompt") or s["prompt"], s.get("send_negative", ""), look.get("loras", []), look.get("settings", {}), seed, canvas, dest, prog)

    async def screen(s, rel):
        e = ents[s["entity"]]
        return await imagegen.screen_image(app, p, rel, e.get("description", ""), s["prompt"])

    async def revise(s, v):
        if s["kind"] in ("edit", "vary"):
            s["edit_instruction"] += f" Also: {v['fix']}" if v.get("fix") else ""
            return
        wf = app.workflows.items.get(entry["workflows"]["t2i"])
        s["prompt"], s["negative"] = await app.critic.merge_fixes("keyframe", s["prompt"], s.get("negative", ""), [v["fix"]], bool(wf and "negative" in wf.meta.get("params", {})))
        ad = await app.router.adapt_prompt(entry, s["prompt"], {"art_direction": look.get("project_look"), "references": "none"})
        s["send_prompt"], s["send_negative"] = ad["prompt"], ", ".join(x for x in (ad.get("negative", ""), s["negative"]) if x)

    def upsert(e, rec):
        cs = candidates(e)
        i = next((k for k, c in enumerate(cs) if c["id"] == rec["id"]), None)
        if i is None:
            cs.append(rec)
        else:
            cs[i] = rec

    def on_rendered(s, att):
        # every picture is shown the moment it exists; the critic then looks at them one by one (they were ALL rendered first, in one go)
        e = ents[s["entity"]]
        upsert(e, {"id": s["id"], "n": s["cand_n"], "round": s.get("round") or round_id, "kind": s["kind"], "file": att["file"], "thumb": att.get("thumb"), "prompt": att["prompt"], "seed": att["seed"],
                   "pending": True, "attempts": len(s["attempts"]), "note": note, "t": now(), "parent": s.get("parent_id")})
        p.save()
        emit("reference_candidate", entity=e["id"], candidate=s["id"], pending=True)

    def on_ready(s, att, flagged):
        e = ents[s["entity"]]
        rec = {"id": s["id"], "n": s["cand_n"], "round": s.get("round") or round_id, "kind": s["kind"], "file": att["file"], "thumb": att.get("thumb"), "prompt": att["prompt"], "seed": att["seed"],
               "model": look["model"] if s["kind"] == "t2i" else "qwen_image_edit_2511_fp8mixed", "loras": look.get("loras", []) if s["kind"] == "t2i" else [],
               "review": att.get("review"), "flagged": flagged, "attempts": len(s["attempts"]), "note": note, "t": now(), "parent": s.get("parent_id")}
        upsert(e, rec)
        e["stages"]["keyframe"]["status"] = "done" if gates.reference_chosen(e) else "generated"   # awaiting the user's choice unless one is already chosen
        p.save()
        emit("reference_candidate", entity=e["id"], candidate=s["id"], flagged=flagged)

    batch = imagegen.ScreenedBatch(app, p, render, screen, revise, on_ready, max_attempts=app.cfg.max_attempts, log=lambda m: app.log(m), on_rendered=on_rendered)
    await batch.run(specs)
    for e in ents.values():                             # nothing stays "being checked" after the run (a spec that never settled keeps its last picture)
        for c in candidates(e):
            c.pop("pending", None)
    p.save()
    emit("references", round=round_id, state="done")


def _round_id(entity: dict) -> str:
    return f"{entity['id']}_r{len({c.get('round') for c in candidates(entity)}) + 1}"


async def generate_all(app: "App", p: Project, entity_ids: list[str] | None = None, n: int = 3, emit: Callable = lambda *a, **k: None) -> None:
    """3 options for every reference that has none yet (or just the given ones)."""
    todo = [e for e in p.data["entities"] if not e.get("user_asset") and (entity_ids is None or e["id"] in entity_ids) and (entity_ids is not None or not candidates(e))]
    specs, rid = [], {}
    for e in todo:
        rid[e["id"]] = _round_id(e)
        for s in _specs(p, e, "t2i", n):
            s["round"] = rid[e["id"]]
            specs.append(s)
    if not specs:
        return
    emit("references", state="started", count=len(specs))
    await _run(app, p, specs, emit, "initial")


async def regenerate_with_feedback(app: "App", p: Project, eid: str, feedback: str, n: int = 3, emit: Callable = lambda *a, **k: None) -> None:
    e = p.entity(eid)
    await app.vram.to_planner("reference feedback")
    e.setdefault("feedback", []).append(feedback)         # the feedback joins this asset's prompt history so later rounds keep it
    hist = e.setdefault("prompt_history", [])
    j = await _ask(app, "You revise an image prompt for a reference image of a character/location/prop by applying the user's comment while keeping every earlier requirement. Answer in JSON.",
                   f"Subject ({e['entity_type']} '{e['name']}'): {e['visual']}\nCurrent prompt: {ref_prompt(p, e)}\nEarlier requirements: {e['feedback'][:-1]}\nNew comment: \"{feedback}\"",
                   REVISE_SCHEMA, 0.3)
    hist.append({"t": now(), "feedback": feedback, "prompt": j["prompt"]})
    e["ref_prompt"] = j["prompt"]
    specs = _specs(p, e, "t2i", n, prompt=ref_prompt(p, e))
    for s in specs:
        s["negative"] = ", ".join(x for x in (look_words(p)[2], j.get("negative", "")) if x)
    rid = _round_id(e)
    emit("references", state="started", entity=eid)
    await _run(app, p, specs, emit, rid, feedback)


async def keep_and_vary(app: "App", p: Project, eid: str, candidate_id: str | None = None, n: int = 3, emit: Callable = lambda *a, **k: None) -> None:
    e = p.entity(eid)
    src = _pick(e, candidate_id)
    inst = (f"Create a subtle variation of this {e['entity_type']}: a slightly different pose/angle/expression/lighting. Keep the identity, outfit, colours, proportions and the exact art style unchanged.")
    specs = _specs(p, e, "vary", n, edit_instruction=inst, source_file=src["file"], parent_id=src["id"])
    emit("references", state="started", entity=eid)
    await _run(app, p, specs, emit, _round_id(e), "keep and vary")


async def edit_candidate(app: "App", p: Project, eid: str, candidate_id: str, text: str, emit: Callable = lambda *a, **k: None) -> None:
    e = p.entity(eid)
    src = _pick(e, candidate_id)
    await app.vram.to_planner("reference edit")
    j = await _ask(app, "Translate the user's comment into ONE imperative instruction for an image-edit model that changes only what was asked and keeps everything else identical. Answer in JSON.",
                   f"Subject: {e['entity_type']} '{e['name']}'. Comment: \"{text}\"", EDIT_SCHEMA, 0.2)
    specs = _specs(p, e, "edit", 1, edit_instruction=j["instruction"], source_file=src["file"], parent_id=src["id"])
    emit("references", state="started", entity=eid)
    await _run(app, p, specs, emit, _round_id(e), text)


def _pick(e: dict, cid: str | None) -> dict:
    cs = [c for c in candidates(e) if c.get("file")]
    if not cs:
        raise ValueError("no candidates yet")
    if cid:
        c = next((c for c in cs if c["id"] == cid), None)
        if not c:
            raise KeyError(cid)
        return c
    chosen = e.get("chosen")
    return next((c for c in cs if c["id"] == chosen), cs[-1])


def best_candidate(e: dict) -> dict | None:
    """The option to use when nobody picks: one the critic passed over one it flagged, then the newest round."""
    cs = [c for c in candidates(e) if c.get("file")]
    return max(cs, key=lambda c: (not c.get("pending"), not c.get("flagged"), c.get("t") or "", c.get("n") or 0), default=None)


def shown_attempt(e: dict) -> int | None:
    """Index of the newest rendered attempt (what the older one-button flow showed as the reference), if any."""
    return next((i for i in range(len(e["stages"]["keyframe"]["attempts"]) - 1, -1, -1) if e["stages"]["keyframe"]["attempts"][i].get("file")), None)


def adopt_attempt(p: Project, e: dict) -> None:
    """Make the image already shown for this reference the chosen one."""
    st = e["stages"]["keyframe"]
    st["selected"] = shown_attempt(e)
    st["status"] = "done"
    p.save()


def choose(p: Project, eid: str, candidate_id: str) -> dict:
    """'Choose one of the 3': that image becomes the canonical reference (stored with its prompt, seed, model and LoRAs)."""
    e = p.entity(eid)
    c = _pick(e, candidate_id)
    st = e["stages"]["keyframe"]
    att = {"n": len(st["attempts"]) + 1, "file": c["file"], "thumb": c.get("thumb"), "prompt": c["prompt"], "seed": c.get("seed"), "model_id": c.get("model"), "loras": c.get("loras"),
           "review": c.get("review"), "candidate": c["id"], "human": {"decision": "approve", "feedback": ""}, "t": now()}
    st["attempts"].append(att)
    st["selected"] = len(st["attempts"]) - 1
    st["status"] = "done"
    st["unresolved"] = bool(c.get("flagged"))
    e["chosen"] = c["id"]
    p.save()
    return c


def is_complete(p: Project) -> dict:
    """Per-reference state for the board + whether Approve-all is enabled."""
    rows = []
    for e in p.data.get("entities", []):
        rows.append({"id": e["id"], "name": e["name"], "type": e["entity_type"], "chosen": gates.reference_chosen(e), "candidates": len([c for c in candidates(e) if c.get("file")]),
                     "user_asset": e.get("user_asset")})
    return {"rows": rows, "can_approve": bool(rows) and all(r["chosen"] for r in rows)}
