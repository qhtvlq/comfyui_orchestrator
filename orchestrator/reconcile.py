"""After the references are approved: make each shot's keyframe prompt match what the approved reference images actually show.

The storyboard is drafted as text BEFORE any image exists, so it can describe things the approved images do not have (a 'low back door' when the
approved bakery has a glass double door). The critic and the image model then work against each other. This step lets the planner look at the chosen
references of each shot and rewrite only the parts of the keyframe prompt that contradict them. What changed is recorded and shown to the user."""
from __future__ import annotations

from typing import Callable, TYPE_CHECKING

from . import media
from .store import Project, now
from .styles import _ask

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

SCHEMA = {"type": "object", "properties": {
    "visible_facts": {"type": "array", "items": {"type": "string"}, "description": "what the reference images actually show: for a location its doors (kind, count), windows, counters, shelves, materials, colours, lighting; for a character its face, build, colours, outfit; for a prop its shape and colour"},
    "conflicts": {"type": "array", "items": {"type": "string"}, "description": "each thing the keyframe prompt names as part of what a reference IS that the images do not show or contradict"},
    "keyframe_prompt": {"type": "string", "description": "the prompt with ONLY those words changed"},
    "motion_prompt": {"type": "string", "description": "the motion prompt, changed only if it names a feature the images do not have"},
    "description": {"type": "string", "description": "the one-line shot description, changed only if it names a feature the images do not have"}},
    "required": ["visible_facts", "conflicts", "keyframe_prompt", "motion_prompt", "description"]}

SYSTEM = ("You check a film shot's text against the approved reference images of what appears in it. Images are given in order and labelled. "
          "The images are neutral reference sheets: a character standing plainly, a location shown on its own, a prop alone. "
          "Step 1: list visible_facts, what each image really shows (be specific: 'tall arched glass double doors', not 'a door'). "
          "Step 2: compare the prompt with those facts. A conflict is a feature the prompt names as part of the location, character or prop that the images do not show or that differs "
          "(the prompt says 'a low wooden back door' but the only door shown is a tall glass double door; 'round window' but it is an arch; a different colour or material). "
          "Features that are simply not visible in the sheet because of the camera angle are NOT conflicts, but a named feature of a room's layout (door, window, counter) that is missing from the whole room is. "
          "The images say NOTHING about what the shot does, so NEVER treat pose, position, facing, action, what is held, framing, camera angle, how many characters are present, or whether the room is empty as a conflict, and never change them. "
          "Step 3: rewrite ONLY the conflicting words so they name the real feature (e.g. 'a low wooden back door' -> 'the tall glass double doors'), keeping every other word exactly as written. "
          "Do not add style or medium words. If nothing conflicts, return the prompts unchanged and an empty conflicts list. Answer in JSON.")


async def reconcile_shot(app: "App", p: Project, shot: dict) -> dict:
    ents = [p.entity(e) for e in shot.get("entities", []) if p.entity(e)]
    imgs, labels = [], []
    for e in ents:
        rel = p.final_file(e, "keyframe")
        if rel:
            imgs.append(media.encode_image(p.abs(rel), app.cfg.review_max_side))
            labels.append(f"{e['entity_type']} '{e['name']}'")
    if not imgs:
        return {"conflicts": [], "changed": False}
    user = (f"Images, in order: {'; '.join(labels)}.\nShot description: {shot.get('description', '')}\nKeyframe prompt: {shot['keyframe_prompt']}\nMotion prompt: {shot['motion_prompt']}")
    cfg = app.cfg
    import json
    m = await app.ollama.chat(cfg.planner_model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user, "images": imgs}], think=False, fmt=SCHEMA,
                              options={"num_ctx": cfg.planner_ctx, "temperature": 0.1}, keep_alive=cfg.planner_keep_alive)
    j = json.loads(m["content"])
    changed = bool(j["conflicts"]) and any(j.get(k, "").strip() and j[k].strip() != (shot.get(k) or "").strip() for k in ("keyframe_prompt", "motion_prompt", "description"))
    rec = {"t": now(), "shot": shot["id"], "conflicts": j["conflicts"], "visible_facts": j.get("visible_facts", [])[:12], "before": shot["keyframe_prompt"], "after": j["keyframe_prompt"] if changed else shot["keyframe_prompt"]}
    if changed:
        shot["keyframe_prompt"] = j["keyframe_prompt"].strip()
        if j["motion_prompt"].strip():
            shot["motion_prompt"] = j["motion_prompt"].strip()
        if j.get("description", "").strip():
            shot["description"] = j["description"].strip()    # the critic reads this too, so it must not contradict the approved room
    p.data.setdefault("reconcile_log", []).append(rec)
    return {"conflicts": j["conflicts"], "changed": changed}


async def reconcile_all(app: "App", p: Project, emit: Callable = lambda *a, **k: None) -> list[dict]:
    await app.vram.to_planner("reconcile storyboard with references")
    out = []
    for s in p.data["shots"]:
        if s["stages"]["keyframe"]["status"] == "done":
            continue                       # never rewrite a shot whose keyframe is already settled
        r = await reconcile_shot(app, p, s)
        out.append({"shot": s["id"], **r})
        if r["changed"]:
            app.log(f"{s['id']}: prompt adjusted to match the approved references — {'; '.join(r['conflicts'])[:200]}")
        p.save()
    emit("workflow")
    return out
