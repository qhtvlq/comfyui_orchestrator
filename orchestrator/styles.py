"""Gate 1: style exploration.

  1. pick ONE representative scene from the brief (all samples depict it, so the user compares styles, not content)
  2. 3-5 clearly different styles; the model router picks the best model + LoRAs FOR EACH style (samples may use different models)
  3. every sample is critic-screened (anatomy + technical) and silently regenerated; the user only sees clean candidates
  4. the user: choose · "like this but change X" (edit with Qwen Image Edit — default for small changes — or regenerate from a revised prompt)
     · regenerate all (optionally with a note) · combine ("palette from #2, lighting from #4") — unlimited rounds
  5. choosing writes look_bible.json and locks the look for the whole project
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import time
import shutil
from pathlib import Path
from typing import Callable, TYPE_CHECKING

from . import gates, imagegen, imagemeta, media
from .brief import brief_as_text
from .store import Project, now

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

NAT = "natural_language_detailed"

STYLES_SCHEMA = {"type": "object", "properties": {"styles": {"type": "array", "items": {"type": "object", "properties": {
    "name": {"type": "string", "description": "2-4 word style name"},
    "description": {"type": "string", "description": "ONE line describing the look"},
    "category": {"type": "string", "enum": ["photoreal", "cinematic", "illustration", "text_poster", "lineart", "sticker", "surreal", "product"]},
    "medium": {"type": "string", "enum": ["photo", "illustration", "painting", "3d", "line_art", "mixed"]},
    "style_tags": {"type": "array", "items": {"type": "string"}},
    "prefix": {"type": "string", "description": "words placed BEFORE any scene description to carry the HOW of the style: medium, rendering, texture, palette, lighting quality, mood, camera look. NEVER the WHAT: no subjects, creatures, plants, places, objects or weather from the sample scene, and no 'no X' phrases"},
    "suffix": {"type": "string", "description": "words placed AFTER the scene description: film stock / lens / brushwork / quality words. Same rule: how it looks, never what is in it"},
    "negative": {"type": "string", "description": "things this style must avoid (comma separated); put every 'no X' / 'avoid X' here, never in prefix or suffix"}},
    "required": ["name", "description", "category", "medium", "style_tags", "prefix", "suffix", "negative"]}}}, "required": ["styles"]}

STYLE_ONLY_RULE = ("The style words are applied to EVERY image of the film, whatever it shows (a forest, a desert, an interior, underwater), so they may describe only HOW things look "
                   "(medium, rendering, texture, palette, lighting quality, mood, camera look) and never WHAT is in the picture: no subjects, creatures, plants, places, objects, landscape or weather "
                   "taken from the sample scene, and no 'no X' phrases (put those in the negative list).")
CLEAN_SCHEMA = {"type": "object", "properties": {"prefix": {"type": "array", "items": {"type": "string"}}, "suffix": {"type": "array", "items": {"type": "string"}},
                                                 "removed": {"type": "array", "items": {"type": "string"}, "description": "the scene content you took out, as it was written"}},
                "required": ["prefix", "suffix", "removed"]}

FEEDBACK_SCHEMA = {"type": "object", "properties": {
    "edit_instruction": {"type": "string", "description": "imperative instruction for an image-edit model that applies ONLY the requested change and keeps everything else"},
    "name": {"type": "string"}, "description": {"type": "string"},
    "prefix": {"type": "string"}, "suffix": {"type": "string"}, "negative": {"type": "string"},
    "needs_different_model": {"type": "boolean", "description": "true only if the change cannot be achieved with the same model and LoRAs (e.g. photoreal -> anime)"},
    "category": {"type": "string", "enum": ["photoreal", "cinematic", "illustration", "text_poster", "lineart", "sticker", "surreal", "product"]},
    "style_tags": {"type": "array", "items": {"type": "string"}}},
    "required": ["edit_instruction", "name", "description", "prefix", "suffix", "negative", "needs_different_model"]}

SCENE_SCHEMA = {"type": "object", "properties": {"scene": {"type": "string", "description": "2-3 sentences: ONE concrete scene with a subject, a setting and some action/mood"}}, "required": ["scene"]}


async def _ask(app: "App", system: str, user: str, schema: dict, temp: float = 0.4, images: list[str] | None = None) -> dict:
    cfg = app.cfg
    um = {"role": "user", "content": user, **({"images": images} if images else {})}
    m = await app.ollama.chat(cfg.planner_model, [{"role": "system", "content": system}, um], think=False, fmt=schema,
                              options={"num_ctx": cfg.planner_ctx, "temperature": temp}, keep_alive=cfg.planner_keep_alive)
    return json.loads(m["content"])


# ====================================================================== a style reference: work out how to reproduce its look
ANALYSIS_SCHEMA = {"type": "object", "properties": {
    "name": {"type": "string", "description": "2-4 word name for this look"},
    "description": {"type": "string", "description": "2-3 sentences: what the look is (medium, rendering, colour, light, mood), as an art director would brief an illustrator"},
    "medium": {"type": "string", "enum": ["photo", "illustration", "painting", "3d", "line_art", "mixed"]},
    "category": {"type": "string", "enum": ["photoreal", "cinematic", "illustration", "text_poster", "lineart", "sticker", "surreal", "product"]},
    "rendering": {"type": "string", "description": "how surfaces are drawn: shading, outlines, textures, brushwork, grain, glossiness, level of detail"},
    "palette": {"type": "string"}, "lighting": {"type": "string"}, "composition": {"type": "string", "description": "camera and framing habits of the picture"},
    "distinctive": {"type": "array", "items": {"type": "string"}, "description": "the 3-6 things that make this look THIS look and not a generic one"},
    "style_tags": {"type": "array", "items": {"type": "string"}},
    "prefix": {"type": "string", "description": "words placed BEFORE any scene description that reproduce the look: medium, rendering, texture, palette, lighting, camera look"},
    "suffix": {"type": "string", "description": "words placed AFTER the scene description: finish, grain, lens, quality words"},
    "negative": {"type": "string", "description": "what this look is NOT (comma separated), so a model does not drift to the generic version"}},
    "required": ["name", "description", "medium", "category", "rendering", "palette", "lighting", "distinctive", "style_tags", "prefix", "suffix", "negative"]}


async def analyze_style_reference(app: "App", p: Project, force: bool = False) -> dict | None:
    """Qwen studies the user's style reference picture(s) and reverse-engineers the look: what it is, and the words / model type that would reproduce it. Kept per set of pictures."""
    refs = style_refs(p)
    st = p.data["styles"]
    if not refs:
        st.pop("reference_analysis", None)
        return None
    key = "|".join(f"{a['id']}:{a['path']}:{a.get('created')}" for a in refs)
    cur = st.get("reference_analysis")
    if cur and cur.get("key") == key and not force:
        return cur
    imgs = _encoded(app, p, refs)
    recipes = [(a, imagemeta.of_asset(p, a)) for a in refs]
    rec_txt = "\n".join(f"Picture {i} ({a['name']}): {imagemeta.summary(m, 1500)}" for i, (a, m) in enumerate(recipes, 1) if m)
    j = await _ask(app, "You are an art director. Study the picture(s): they are the STYLE REFERENCE for a film, which must look like this. Work out exactly how to reproduce this look with an AI image model: "
                        "name it, describe it, say what makes it distinctive, and write the prompt words that carry it (and what it is NOT). Describe the LOOK only, never the subject matter of the picture(s) "
                        "(who or what is in them). " + STYLE_ONLY_RULE + " Answer in JSON.", f"Project brief (for context only; the film's subject is not the reference's subject):\n{brief_as_text(p)}"
                   + (f"\n\nThe picture file(s) carry the recipe they were made with (read from the file, so it is exact):\n{rec_txt}\nUse it: the prompt's STYLE words (not its subject) and the model and LoRAs show what produced this look; "
                      "write the prefix / suffix from them, keeping only how things look." if rec_txt else ""),
                   ANALYSIS_SCHEMA, 0.2, imgs)
    first = next((m for _, m in recipes if m and (m.get("model") or m.get("positive"))), None)
    out = {**j, "key": key, "assets": [a["id"] for a in refs], "made": now(),
           "source": ({"recipe": imagemeta.summary(first, 1500), "model": first.get("model"), "loras": first.get("loras"), "sampler": first.get("sampler"), "tool": first.get("tool"),
                       "matched": imagemeta.match_installed(first, app.router.registry()["models"])} if first else None)}
    st["reference_analysis"] = out
    return out


# ====================================================================== the user's own pictures (a product, a character, a prop)
REFS_SCHEMA = {"type": "object", "properties": {
    "uses": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "label": {"type": "string", "description": "what the item is, e.g. 'the Trash Cereal box'"}}, "required": ["id", "label"]}},
    "reason": {"type": "string"}}, "required": ["uses", "reason"]}
MAX_REFS = 2          # the image-edit model takes the scene plus two reference pictures


def user_images(p: Project) -> list[dict]:
    """The pictures the user uploaded to APPEAR in the film (a product, a character, a prop): not set aside, not style references, and on disk."""
    return [a for a in p.data["assets"] if a["kind"] == "image" and a.get("role") not in ("ignore", "style") and a.get("path") and p.abs(a["path"]).exists()]


STYLE_REF_INTENT = re.compile(r"\b(style|look|aesthetic|visual)[ -]*(ref(erence)?s?|guide|example|inspiration)\b|\b(in|with) (this|the same|that) (style|look)\b|\bsame (look|style|aesthetic) as\b|"
                              r"\bmake it (look )?(like|similar to) (this|these|the)\b|\b(as|for) (a|the) style\b|\bstyle (of|from) (this|the|these) (image|picture|photo|pic)s?\b", re.I)


def says_style_reference(text: str) -> bool:
    return bool(STYLE_REF_INTENT.search(text or ""))


def style_refs(p: Project) -> list[dict]:
    """The pictures the user uploaded as a STYLE REFERENCE: the film should look like these."""
    return [a for a in p.data["assets"] if a["kind"] == "image" and a.get("role") == "style" and a.get("path") and p.abs(a["path"]).exists()][:3]


def _encoded(app: "App", p: Project, assets: list[dict]) -> list[str]:
    from . import media
    return [media.encode_image(p.abs(a["path"]), 640) for a in assets]


def _asset_lines(assets: list[dict]) -> str:
    return "\n".join(f"- {a['id']}: \"{a['name']}\"" + (f" (note: {a['note']})" if a.get("note") else "") for a in assets)


async def decide_scene_refs(app: "App", p: Project, scene: str) -> list[dict]:
    """Which of the user's uploaded pictures show something that appears in this scene? Those are used to draw the samples, so the product / character / prop in them looks like
    the real one in every style. Returns [{id, label, file}] (also stored as styles.scene_refs)."""
    assets = user_images(p)
    st = p.data["styles"]
    if not assets:
        st["scene_refs"] = []
        return []
    imgs: list[str] | None = None
    try:
        if await app.ollama.has_vision(app.cfg.planner_model):
            imgs = _encoded(app, p, assets[:6])
    except Exception:  # noqa: BLE001
        imgs = None
    j = await _ask(app, "A user uploaded pictures for a film project. Decide which of them show an item (a product, a character, an object, a place) that APPEARS in the scene below, so that item can be drawn exactly like "
                        "the picture. List a picture only if its item is actually in the scene; ignore pictures of things that are not (a logo sheet, a mood image, a different item). Give each a short label. Answer in JSON.",
                   f"Scene: {scene}\n\nProject brief:\n{brief_as_text(p)}\n\nUploaded pictures{' (shown in this order)' if imgs else ''}:\n{_asset_lines(assets[:6])}", REFS_SCHEMA, 0.1, imgs)
    by_id = {a["id"]: a for a in assets}
    out = []
    for u in j.get("uses", []):
        a = by_id.get(u.get("id"))
        if a and all(r["id"] != a["id"] for r in out):
            out.append({"id": a["id"], "label": (u.get("label") or a["name"]).strip()[:80], "file": a["path"]})
    st["scene_refs"] = out[:MAX_REFS]
    st["scene_refs_reason"] = j.get("reason", "")
    return st["scene_refs"]


def _act(app: "App", msg: str) -> None:
    """Tell the status line what Qwen is doing now (no-op where there is no status line, as in tests)."""
    fn = getattr(app, "set_activity", None)
    if fn:
        fn(None, "Qwen: " + msg)


# ====================================================================== LLM steps
async def pick_scene(app: "App", p: Project) -> str:
    assets = user_images(p)
    extra = ("\n\nThe user also uploaded these pictures (name and note only): \n" + _asset_lines(assets[:6]) + "\nIf one of them shows the main item of the project (a product, a character), build the scene around that item.") if assets else ""
    j = await _ask(app, "From a project brief pick ONE representative scene that shows the world, a subject and some action or mood. All style samples will depict exactly this scene. "
                        "Describe only WHAT is in the picture (subject, setting, action, time of day). Use NO style words: no medium or technique (photorealistic, painting, anime, 3D, cinematic), no film grain, "
                        "era look, colour palette or lighting treatment, even if the brief asks for them: the look is chosen separately and must be free to differ for every sample. Answer in JSON.",
                   brief_as_text(p) + extra, SCENE_SCHEMA, 0.5)
    return j["scene"].strip()


def _style_words(s: dict) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", f"{s.get('prefix', '')} {s.get('suffix', '')}".lower()))


def fill_words(spec: dict) -> dict:
    """A style with no prefix and no suffix would render as the bare scene (and look like every other such style): build the words from its tags, then its description."""
    if (spec.get("prefix") or "").strip() or (spec.get("suffix") or "").strip():
        return spec
    tags = [t.strip() for t in spec.get("style_tags", []) if t and t.strip()]
    spec["prefix"] = ", ".join(tags[:5]) if tags else (spec.get("description") or "").strip().rstrip(".")
    spec["suffix"] = ", ".join(tags[5:9])
    spec["words_from_tags"] = True
    return spec


def too_similar(a: dict, b: dict, limit: float = 0.7) -> bool:
    """Two styles whose words overlap this much (Jaccard) would give practically the same picture."""
    wa, wb = _style_words(a), _style_words(b)
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= limit


async def propose_styles(app: "App", p: Project, n: int, note: str = "", avoid: list[str] | None = None) -> list[dict]:
    """Free style options: n CLEARLY DIFFERENT looks that fit the brief (used when there is no style reference, or when the user asks for other styles instead of recreating their reference).
    Styles with blank words are repaired from their tags; near-duplicates are dropped and asked for again (once)."""
    base = (f"Project brief:\n{brief_as_text(p)}\n\nRepresentative scene (all samples depict it):\n{p.data['styles']['scene']}\n\n"
            f"Propose exactly {n} CLEARLY DIFFERENT visual styles (for example photoreal, painterly, anime, stylized 3D, graphic illustration — whichever fit the brief; honour the brief's "
            f"tone, audience and 'avoid' list). The scene is only a sample subject: do not copy its look into every style. EVERY style must have a non-empty prefix and suffix, and the prefix/suffix words "
            f"of any two styles must be clearly different (a different medium and rendering, not the same words reshuffled)." + (f"\nUser note for this set: {note}" if note else ""))
    system = "You are an art director proposing style options for an AI film. Each style needs a name, a one-line description and prompt words that carry the style. " + STYLE_ONLY_RULE + " Answer in JSON."
    out: list[dict] = []
    skip = list(avoid or [])
    for attempt in range(2):
        want = n - len(out)
        user = base if not out else base.replace(f"exactly {n}", f"exactly {want}") + "\nKeep these already accepted styles in mind and make the new ones different from them: " + "; ".join(f"{x['name']} ({x['description']})" for x in out)
        if skip:
            user += f"\nDo not repeat these earlier styles: {', '.join(skip)}"
        j = await _ask(app, system, user, STYLES_SCHEMA, 0.8)
        app.log(f"style proposals (try {attempt + 1}): " + json.dumps([{k: x.get(k) for k in ("name", "prefix", "suffix")} for x in j.get("styles", [])])[:1500], "info")
        for x in j.get("styles", []):
            if not x.get("name"):
                continue
            blank = not ((x.get("prefix") or "").strip() or (x.get("suffix") or "").strip())
            if blank:
                app.log(f"style '{x['name']}' came back with no prefix/suffix; building the words from its tags", "warn")
            x = fill_words(x)
            if not (x.get("prefix") or "").strip():
                continue
            if any(too_similar(x, o) for o in out):
                app.log(f"style '{x['name']}' dropped: its words are nearly the same as an earlier style", "warn")
                continue
            out.append(x)
            skip.append(x["name"])
        if len(out) >= n:
            break
    out = out[:n]
    if len(out) < 3:
        raise RuntimeError(f"the model proposed only {len(out)} usable, distinct styles")
    return out


# ---- the user's style reference decides what the Style step shows
def reference_mode(p: Project) -> tuple[str, dict | None]:
    """'recipe': a style reference whose own recipe could be read AND whose model is installed here -> one sample drawn with that workflow.
    'attempts': a style reference with no usable recipe -> several different attempts at recreating it. 'none': no style reference -> free style options."""
    ana = p.data["styles"].get("reference_analysis") if style_refs(p) else None
    if not ana:
        return "none", None
    matched = ((ana.get("source") or {}).get("matched") or {})
    return ("recipe" if matched.get("model_id") else "attempts"), ana


def faithful_spec(ana: dict) -> dict:
    """The look of the reference, in the words worked out from the picture (and its recipe)."""
    return {"name": ana["name"][:40], "description": ana["description"].split(". ")[0][:200], "category": ana["category"], "medium": ana["medium"], "style_tags": ana["style_tags"],
            "prefix": ana["prefix"], "suffix": ana["suffix"], "negative": ana["negative"], "from_reference": True}


async def propose_attempts(app: "App", p: Project, n: int, note: str, ana: dict) -> list[dict]:
    """The recipe could not be read, so recreate the look by eye: n DIFFERENT attempts (different wording strategies) at the same look; the user picks the one closest to what they want."""
    user = (f"Project brief:\n{brief_as_text(p)}\n\nRepresentative scene (all samples depict it):\n{p.data['styles']['scene']}\n\n"
            f"The user's STYLE REFERENCE picture is shown. Analysis of it: {ana['name']}: {ana['description']} Rendering: {ana['rendering']}. Palette: {ana['palette']}. Lighting: {ana['lighting']}. "
            f"Distinctive: {'; '.join(ana['distinctive'])}. Words first worked out from it: {ana['prefix']} ... {ana['suffix']} (not: {ana['negative']}).\n\n"
            f"We cannot see how the reference was made, so we will try to RECREATE its look with different image models. Write exactly {n} DIFFERENT attempts at the prompt words, all aiming at the SAME look as the "
            f"reference (do not change the look into another style). Make them differ in how they put it into words: attempt 1 the most literal description of what the picture shows in its look; attempt 2 stresses the "
            f"rendering and material qualities (surface, texture, grain, finish); attempt 3 stresses lighting, colour grade and camera; attempt 4 (if asked) a looser reading in the terms an image model "
            f"knows best (named media, film stock, render engines, photographic terms). Name each 'Attempt N' plus 2-3 words." + (f"\nUser note for this set: {note}" if note else ""))
    j = await _ask(app, "You are an art director and prompt engineer recreating a reference look with AI image models. " + STYLE_ONLY_RULE + " Answer in JSON.", user, STYLES_SCHEMA, 0.6, _encoded(app, p, style_refs(p)))
    out = [fill_words(x) for x in j["styles"] if x.get("name")][:n]
    if not out:
        raise RuntimeError("no usable attempts were proposed")
    for x in out:                                  # every attempt keeps the reference's own category / medium (the look must not drift to another family)
        x.update(category=ana["category"], medium=ana["medium"], style_tags=list(dict.fromkeys(ana["style_tags"] + x.get("style_tags", [])))[:8], from_reference=True)
    return out


async def attempt_models(app: "App", p: Project, attrs: dict, n: int) -> list[str | None]:
    """The n best-ranked DIFFERENT image models for this look (a different base each where possible): different attempts at recreating the same picture."""
    try:
        from .vram import gpu_usage
        r = app.router.registry()
        g = await gpu_usage()
        cands, _ = app.router.filter_candidates(r, attrs, (g["total_mb"] / 1024) if g else 32.0)
        ranked = [x["id"] for x in app.router.rank(cands, attrs, r)]
        by = {e["id"]: e for e in cands}
        out, bases = [], set()
        for i in ranked:
            if by[i]["base"] not in bases:
                out.append(i)
                bases.add(by[i]["base"])
        out += [i for i in ranked if i not in out]
        return (out + [None] * n)[:n]
    except Exception as e:  # noqa: BLE001 - the router then picks for each
        app.log(f"style attempts: could not rank models ({e})", "warn")
        return [None] * n


def _combo(sample_or_dec: dict) -> tuple:
    return (sample_or_dec.get("model"), tuple(sorted(l.get("id") or l.get("name") for l in sample_or_dec.get("loras") or [])))


async def _diversify(app: "App", p: Project, attrs: dict, sp: dict, dec: dict, done: list[dict]) -> dict:
    """Free style options must not share the same model AND LoRAs with an earlier one (they would look alike whatever the words say): take the next-best model not used yet;
    if every model is taken, keep it (the distinct style words must carry the difference)."""
    used_models = {d.get("model") for d in done}
    if dec.get("model") not in used_models:
        return dec
    if _combo(dec) not in {_combo(d) for d in done}:
        return dec                                                              # same model but different LoRAs: different enough
    try:
        from .vram import gpu_usage
        r = app.router.registry()
        g = await gpu_usage()
        cands, _ = app.router.filter_candidates(r, attrs, (g["total_mb"] / 1024) if g else 32.0)
        for x in app.router.rank(cands, attrs, r):
            if x["id"] not in used_models:
                app.log(f"style '{sp['name']}': model {dec.get('model')} already used by another style; trying {x['id']}", "info")
                return await app.router.decide(p, attrs, sp["description"], force_model=x["id"], persist=False)
    except Exception as e:  # noqa: BLE001
        app.log(f"style diversity: could not pick another model ({e})", "warn")
    app.log(f"style '{sp['name']}': same model and LoRAs as another style and no other model is available; only its words will set it apart", "warn")
    return dec


async def interpret_feedback(app: "App", p: Project, sample: dict, text: str) -> dict:
    user = (f"Current style: {sample['name']} — {sample['description']}\nPrefix: {sample['prefix']}\nSuffix: {sample['suffix']}\nNegative: {sample.get('negative', '')}\n"
            f"Model: {sample['model']} (category {sample.get('category')})\n\nUser feedback: \"{text}\"\n\n"
            "Write (1) an edit instruction that applies only this change to the picture, and (2) the revised style words (prefix/suffix/negative) that reproduce the changed look when the "
            "style is used to generate NEW images. Keep the same model unless the change is impossible with it.")
    return await _ask(app, "You translate a non-technical art-direction comment into image-model instructions. " + STYLE_ONLY_RULE + " Answer in JSON.", user, FEEDBACK_SCHEMA, 0.3)


async def combine_specs(app: "App", p: Project, instruction: str, picked: list[dict]) -> dict:
    desc = "\n".join(f"#{i + 1} {s['name']}: {s['description']} | prefix: {s['prefix']} | suffix: {s['suffix']} | model {s['model']}" for i, s in enumerate(picked))
    user = f"Styles the user refers to (numbered as shown to them):\n{desc}\n\nInstruction: \"{instruction}\"\nBuild ONE new style that follows the instruction."
    j = await _ask(app, "You merge visual styles exactly as the user instructs (e.g. palette from one, lighting from another). " + STYLE_ONLY_RULE + " Answer in JSON.", user,
                   {**FEEDBACK_SCHEMA, "required": ["edit_instruction", "name", "description", "prefix", "suffix", "negative", "needs_different_model"]}, 0.4)
    return j


async def describe_palette(app: "App", p: Project, rel: str) -> str:
    try:
        from . import media
        enc = media.encode_image(p.abs(rel), app.cfg.review_max_side)
        m = await app.ollama.chat(app.cfg.planner_model, [{"role": "user", "content": "Describe this image's colour palette and lighting in one short sentence (dominant colours, contrast, light direction/quality).", "images": [enc]}],
                                  think=False, options={"num_ctx": app.cfg.planner_ctx, "temperature": 0.2}, keep_alive=app.cfg.planner_keep_alive)
        return (m.get("content") or "").strip()
    except Exception:
        return ""


# ====================================================================== sample construction
def _next_id(p: Project, idx: int = 0) -> str:
    """Sample ids are unique across rounds; `idx` offsets samples of the round being built (they are not stored yet)."""
    return f"st{sum(len(r['samples']) for r in p.data['styles']['rounds']) + 1 + idx}"


def sample_from_spec(p: Project, spec: dict, decision: dict | None, idx: int = 0, **extra) -> dict:
    d = decision or {}
    s = {"id": _next_id(p, idx), "name": spec["name"], "description": spec["description"], "category": spec.get("category"), "medium": spec.get("medium"),
         "style_tags": spec.get("style_tags", []), "prefix": spec.get("prefix", ""), "suffix": spec.get("suffix", ""), "negative": spec.get("negative", ""),
         "model": d.get("model") or extra.get("model"), "loras": d.get("loras", extra.get("loras", [])), "settings": d.get("settings", extra.get("settings", {})),
         "decision": d or extra.get("decision"), "attempts": [], "status": None, "best": None, "kind": "t2i", **{k: v for k, v in extra.items() if k not in ("model", "loras", "settings", "decision")}}
    s["prompt"] = natural_prompt(s, p.data["styles"]["scene"])
    if spec.get("from_reference"):
        s["from_reference"] = True                        # this sample is the faithful reproduction of the user's style reference
    if s["kind"] == "t2i" and "refs" not in extra:
        s["refs"] = [dict(r) for r in p.data["styles"].get("scene_refs", [])]          # drawn with the user's own pictures swapped in (run_round)
    return s


def natural_prompt(s: dict, scene: str) -> str:
    return " ".join(x.strip() for x in (s["prefix"], scene, s["suffix"]) if x and x.strip())


def sample_best_attempt(s: dict) -> dict | None:
    if s.get("best") is not None and s["attempts"]:
        return s["attempts"][s["best"]]
    ok = [a for a in s["attempts"] if a.get("file")]
    return ok[-1] if ok else None


# ====================================================================== does a sample show the scene?
ELEMENTS_SCHEMA = {"type": "object", "properties": {"elements": {"type": "array", "items": {"type": "object", "properties": {
    "name": {"type": "string", "description": "a short noun phrase as it would be recognised in a picture, e.g. 'a raccoon', 'a boy', 'a cereal box'"},
    "kind": {"type": "string", "enum": ["character", "object", "place"]}}, "required": ["name", "kind"]}}}, "required": ["elements"]}
PRESENT_SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {
    "name": {"type": "string"}, "present": {"type": "boolean"}}, "required": ["name", "present"]}}}, "required": ["items"]}


async def scene_elements(app: "App", p: Project, scene: str) -> list[dict]:
    """The few things that must be visible for a picture to BE this scene (the characters and the key objects). Worked out once per scene."""
    st = p.data["styles"]
    if st.get("scene_elements_for") == scene and st.get("scene_elements") is not None:
        return st["scene_elements"]
    try:
        j = await _ask(app, "List the things that must be VISIBLE in a picture of this scene for it to be this scene: every character, and the one or two objects the scene is about. "
                            "2 to 5 items, each a short noun phrase. Do not list lighting, mood, style, or the setting unless the scene is about the place. Answer in JSON.", scene, ELEMENTS_SCHEMA, 0.1)
        els = [{"name": str(e["name"]).strip()[:60], "kind": e.get("kind", "object")} for e in j.get("elements", []) if str(e.get("name", "")).strip()][:5]
    except Exception as e:  # noqa: BLE001
        app.log(f"style scene elements: {e}", "warn")
        els = []
    st["scene_elements"], st["scene_elements_for"] = els, scene
    return els


def multi_subject(elements: list[dict]) -> bool:
    """Two or more characters, or three or more things in all: a scene that needs a model which follows a described scene, not a tag list."""
    return sum(1 for e in elements if e.get("kind") == "character") >= 2 or len(elements) >= 3


async def missing_elements(app: "App", p: Project, rel: str, elements: list[dict]) -> list[str]:
    """Which of the scene's elements the picture does NOT show. [] when all are there, or when it cannot be checked (no vision model): never a false failure."""
    names = [e["name"] for e in elements]
    if not names:
        return []
    try:
        if not await app.ollama.has_vision(app.cfg.planner_model):
            return []
        from . import media
        v = await app.critic._call("Look at this picture. For each item say whether it is clearly visible in it (present=true) or not (present=false). Judge only presence, not quality or style; "
                                   "an item that is tiny, cut off beyond recognition or only hinted at counts as not present. Answer in JSON with exactly these item names:\n"
                                   + "\n".join(f"- {n}" for n in names), [media.encode_image(p.abs(rel), 896)], PRESENT_SCHEMA)
        got = {str(i.get("name", "")).strip().lower(): bool(i.get("present")) for i in (v or {}).get("items", [])}
        return [n for n in names if got.get(n.lower()) is False]
    except Exception as e:  # noqa: BLE001
        app.log(f"style scene check skipped: {e}", "warn")
        return []


def swap_instruction(refs: list[dict]) -> str:
    parts = [f"In image 1, replace only the {r['label'].removeprefix('the ').removeprefix('The ')} with the one shown in image {i}: the same design, colours, logo and text as image {i}, "
             f"but at the SAME position, size and angle it already has in image 1" for i, r in enumerate(refs, 2)]
    return ". ".join(parts) + ". Do not enlarge it, do not move it, and do not cover, remove or change any character or anything else in image 1. Redraw it in the art style of image 1 (same rendering, lighting and colour treatment)."


_STOP = {"the", "a", "an", "of", "and", "box", "with", "from", "that", "this", "for"}


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", (text or "").lower().replace("\u2019", "'")) if len(w) >= 4 and w not in _STOP}


def stands_in_for(element: str, refs: list[dict]) -> bool:
    """The scene's required item IS (the stand-in for) one of the user's own pictures: they share a distinctive word ('trash', 'cereal'). After the swap that item is checked as the user's own item,
    not by the stand-in's description (the stand-in said 'Schmellog's', the user's real box does not)."""
    w = _words(element)
    return any(w & _words(r["label"]) or (_words(r["label"]) and _words(r["label"]) <= w) for r in refs) or any(r["label"].lower() in element.lower() or element.lower() in r["label"].lower() for r in refs)


async def swap_refs(app: "App", p: Project, specs: list[dict], canvas: tuple[int, int], elements: list[dict], emit: Callable) -> None:
    """After the samples are settled: where the user uploaded a picture of something in the scene, draw THAT one in place of the sample's stand-in. Three steps so each model loads once:
    (look) is the stand-in there to be replaced?  (draw) the edit model swaps it, same place and size  (look) is the scene still all there? if not, the un-swapped picture is kept."""
    jobs = []
    for s in specs:
        refs = [r for r in (s.get("refs") or []) if (p.dir / r["file"]).exists()]
        att = sample_best_attempt(s) if s.get("kind") == "t2i" else None
        if refs and att and att.get("file"):
            jobs.append({"s": s, "att": att, "refs": refs})
    if not jobs:
        return
    for j in jobs:                                    # 1. only an item that is already in the picture can be replaced (otherwise the edit model pastes the whole product shot over the scene)
        known = (j["s"].get("ref_missing") or {}).get(j["att"]["file"])
        if known is None:                              # not asked while screening (an older sample): ask now
            await app.vram.to_planner("reference check")
            known = await missing_elements(app, p, j["att"]["file"], [{"name": r["label"]} for r in j["refs"]])
        gone = known
        j["refs"] = [r for r in j["refs"] if r["label"] not in gone]
        if gone:
            j["att"]["swap_skipped"] = "not in the picture, so it could not be replaced with yours: " + ", ".join(gone)
    todo = [j for j in jobs if j["refs"]]
    if todo:
        await app.vram.to_comfy()
        for j in todo:                                # 2. swap
            s, att = j["s"], j["att"]
            dest = str(Path(att["file"]).with_name(Path(att["file"]).stem + "_ref.png"))
            inst = swap_instruction(j["refs"])
            try:
                j["out"] = await imagegen.render_edit(app, p, inst, [att["file"]] + [r["file"] for r in j["refs"]], att.get("seed") or 0, canvas, dest,
                                                      lambda pr, s=s: emit("progress", shot=s["id"], stage="style", value=pr.get("value", 0), max=pr.get("max", 0)))
                j["inst"] = inst
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                att["swap_error"] = str(e)[:200]
        await app.vram.to_planner("reference check")
        for j in todo:                                # 3. keep the swap only if nothing else was lost
            if not j.get("out"):
                continue
            s, att = j["s"], j["att"]
            others = [e for e in elements if not stands_in_for(e["name"], j["refs"])]
            lost = await missing_elements(app, p, j["out"], others + [{"name": r["label"]} for r in j["refs"]])      # the rest of the scene is still there, and the user's own item is in it
            if lost:
                att["swap_rejected"] = "the swap lost " + ", ".join(lost) + ", so the original picture was kept"
                att["swap_candidate"] = j["out"]                                       # still there to look at
                continue
            from . import media
            att.update(scene_file=att["file"], file=j["out"], swapped=[r["label"] for r in j["refs"]], swap_instruction=j["inst"], ref_files=[r["file"] for r in j["refs"]])
            try:
                th = await media.make_thumb(p.dir / j["out"], (p.dir / j["out"]).with_name(Path(j["out"]).stem + "_thumb.jpg"))
                att["thumb"] = str(Path(j["out"]).with_name(Path(j["out"]).stem + "_thumb.jpg")) if th else att.get("thumb")
            except Exception:  # noqa: BLE001
                pass
            emit("style_sample", sample=s["id"], flagged=s.get("status") == "needs_review")


# ====================================================================== best of several takes
PICK_SCHEMA = {"type": "object", "properties": {
    "pictures": {"type": "array", "items": {"type": "object", "properties": {
        "n": {"type": "integer", "description": "the picture's number"},
        "missing": {"type": "array", "items": {"type": "string"}, "description": "items from the scene that are NOT clearly visible in it"},
        "style_match": {"type": "integer", "description": "0-10: how closely the picture's LOOK matches the style reference (only when one is shown; otherwise 0)"},
        "defects": {"type": "array", "items": {"type": "string"}, "description": "visible flaws: garbled or misspelled text, extra or missing limbs, tails or fingers, melted shapes"}},
        "required": ["n", "missing", "defects"]}},
    "best": {"type": "integer", "description": "the number of the best picture"}, "reason": {"type": "string", "description": "one sentence"}}, "required": ["pictures", "best", "reason"]}


async def pick_best_take(app: "App", p: Project, s: dict, atts: list[dict], elements: list[dict]) -> tuple[dict, str]:
    """Qwen looks at the takes of one sample side by side and says which is best: the one that shows the whole scene first, then the fewest visible flaws, then the one that best has the sample's look.
    Without a vision model (or if it fails) the first take is used."""
    atts = [a for a in atts if a.get("file")]
    if len(atts) <= 1:
        return atts[0], "only one take"
    try:
        if not await app.ollama.has_vision(app.cfg.planner_model):
            return atts[0], "first take (no vision model to compare them)"
        from . import media
        names = [e["name"] for e in elements] + [r["label"] for r in (s.get("refs") or []) if r["label"].lower() not in {e["name"].lower() for e in elements}]
        refs = style_refs(p)
        enc = ([media.encode_image(p.abs(r["path"]), 768) for r in refs] if refs else []) + [media.encode_image(p.abs(a["file"]), 768) for a in atts]
        ref_note = (f"The FIRST {len(refs)} image(s) are the user's STYLE REFERENCE, not takes: judge how closely each take's LOOK (medium, rendering, palette, light) matches it and give each a style_match 0-10; the takes are the images after them, "
                    "numbered from 1. ") if refs else ""
        prompt = (ref_note + f"These {len(atts)} pictures are takes of the SAME prompt (numbered 1 to {len(atts)} in the order shown). They are meant to show this scene in the look \"{s['name']}\": {s['description']}\n"
                  f"Scene: {p.data['styles']['scene']}\nItems that must be clearly visible: {', '.join(names) or '(none listed)'}.\n"
                  "For each picture list which required items are missing and any visible flaws. Then pick the best one: first the one showing the whole scene, then the one with the fewest flaws, "
                  + ("then the one whose look is closest to the style reference. " if refs else "then the one that best has the described look. ") + "Answer in JSON.")
        v = await app.critic._call(prompt, enc, PICK_SCHEMA)
        if v and 1 <= int(v.get("best", 0)) <= len(atts):
            for it in v.get("pictures", []):
                if 1 <= int(it.get("n", 0)) <= len(atts):
                    atts[int(it["n"]) - 1]["compare"] = {"missing": it.get("missing", []), "defects": it.get("defects", []), **({"style_match": int(it["style_match"])} if refs and it.get("style_match") is not None else {})}
            return atts[int(v["best"]) - 1], str(v.get("reason", ""))[:300]
    except Exception as e:  # noqa: BLE001 - never lose the round over the comparison
        app.log(f"style take comparison failed ({e}); using the first take", "warn")
    return atts[0], "first take (the comparison failed)"


# ====================================================================== rounds
async def takes_loop(app: "App", p: Project, rnd: dict, specs: list[dict], variants: int, render: Callable, screen: Callable, revise: Callable, elements: list[dict], emit: Callable) -> None:
    """Round 1: ComfyUI draws every sample `variants` times (the same prompt, a different seed each) -> Qwen compares each sample's takes, picks the best, and checks that one for the scene and flaws.
    A sample whose best take still leaves out part of the scene gets one more batch of takes (`style_attempts` rounds in all), compared together with the previous best."""
    rounds = max(1, int(getattr(app.cfg, "style_attempts", 2)))
    todo = list(specs)
    for r_i in range(rounds):
        if not todo:
            break
        await app.vram.to_comfy()
        for s in todo:
            keep = [sample_best_attempt(s)] if s.get("attempts") and sample_best_attempt(s) else []
            fresh = []
            for _ in range(variants):
                n = len(s["attempts"]) + 1
                seed = random.randint(0, 2**48)
                t0 = time.time()
                try:
                    rel = await render(s, seed, n)
                    thumb = None
                    try:
                        th = await media.make_thumb(p.dir / rel, (p.dir / rel).with_name(Path(rel).stem + "_thumb.jpg"))
                        thumb = str(Path(rel).with_name(Path(rel).stem + "_thumb.jpg")) if th else None
                    except Exception:  # noqa: BLE001
                        pass
                    att = {"n": n, "seed": seed, "file": rel, "thumb": thumb, "prompt": s["prompt"], "negative": s.get("negative") or None, "render_s": round(time.time() - t0, 1), "t": now(), "review": None, "error": None, "take": len(fresh) + 1}
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001 - a failed take is just one fewer to choose from
                    att = {"n": n, "seed": seed, "file": None, "thumb": None, "prompt": s["prompt"], "render_s": round(time.time() - t0, 1), "t": now(), "review": None, "error": str(e)[:300]}
                s["attempts"].append(att)
                if att["file"]:
                    fresh.append(att)
                    if s.get("best") is None:
                        s["best"] = len(s["attempts"]) - 1                       # something to show right away: the first take, until Qwen has compared them
                    p.save()
                    emit("style_sample", sample=s["id"], round=rnd["id"], pending=True)
            s["_pool"] = keep + fresh
        await app.vram.to_planner("choosing the best take")
        nxt = []
        for s in todo:
            pool = s.pop("_pool", [])
            if not pool:
                s["status"] = "failed"
                continue
            best, why = await pick_best_take(app, p, s, pool, elements)
            s["best"] = s["attempts"].index(best)
            s["pick_reason"] = why
            s["takes"] = len([a for a in s["attempts"] if a.get("file")])
            v = await screen(s, best["file"])                                    # does the best take show the whole scene (and the user's item)? any flaws to note?
            best["review"] = {k: v.get(k) for k in ("verdict", "critical", "minor", "issues", "checks", "failed_check", "score")}
            if v["pass"]:
                s["status"] = "passed"
                p.save()
                emit("style_sample", sample=s["id"], round=rnd["id"], flagged=bool(v.get("flagged")))
            elif r_i + 1 < rounds:
                await revise(s, v)                                               # the missing part goes into the next takes' prompt
                nxt.append(s)
            else:
                s["status"] = "needs_review"
                p.save()
                emit("style_sample", sample=s["id"], round=rnd["id"], flagged=True)
        todo = nxt


async def run_round(app: "App", p: Project, kind: str, specs: list[dict], note: str = "", parent: str | None = None, emit: Callable = lambda *a, **k: None, route: str | None = None,
                    variants: int = 1) -> dict:
    """Render + screen a set of samples. specs are sample dicts (see sample_from_spec). variants > 1: each t2i sample is drawn that many times (same prompt, different seeds) in one go and Qwen picks the
    best take to show; the others are kept in the sample's attempts."""
    st = p.data["styles"]
    reg = app.router.registry()["models"]
    rnd = {"id": f"r{len(st['rounds']) + 1}", "kind": kind, "note": note, "parent": parent, "route": route, "t": now(), "samples": specs}
    st["rounds"].append(rnd)
    p.save()
    emit("styles", round=rnd["id"], state="started")
    # prompts in each model's native style while the LLM is loaded
    await app.vram.to_planner("style prompts")
    for s in specs:
        if s["kind"] == "t2i" and s.get("model") in reg:
            s["send_prompt"], s["send_negative"] = s["prompt"], s.get("negative", "")
            ad = await app.router.adapt_prompt(reg[s["model"]], s["prompt"], {"art_direction": s["description"], "references": "none"})
            s["send_prompt"] = ad["prompt"]
            s["send_negative"] = ", ".join(x for x in (ad.get("negative", ""), s.get("negative", "")) if x)
    canvas = p.canvas()

    async def render(s, seed, n):
        dest = f"assets/styles/{s['id']}/a{n}.png"
        (p.dir / dest).parent.mkdir(parents=True, exist_ok=True)
        prog = lambda pr: emit("progress", shot=s["id"], stage="style", value=pr.get("value", 0), max=pr.get("max", 0))
        if s["kind"] == "edit":
            return await imagegen.render_edit(app, p, s["edit_instruction"], [s["source_file"]], seed, canvas, dest, prog)
        return await imagegen.render_t2i(app, p, reg[s["model"]], s.get("send_prompt") or s["prompt"], s.get("send_negative", ""), s.get("loras", []), s.get("settings", {}), seed, canvas, dest, prog)

    elements = st.get("scene_elements") or []

    async def screen(s, rel):
        # Style samples are for choosing a LOOK. They are drawn once; the only thing worth a second drawing is a picture that leaves out part of the scene (it cannot be compared with the others).
        # Flaws the critic finds (a garbled word on a bandana, a finger count) are noted on the card, never a reason to load the image model again.
        want = elements + [{"name": r["label"]} for r in (s.get("refs") or []) if r["label"].lower() not in {e["name"].lower() for e in elements}]
        miss = await missing_elements(app, p, rel, want)
        ref_gone = [m for m in miss if m in {r["label"] for r in (s.get("refs") or [])}]
        s.setdefault("ref_missing", {})[rel] = ref_gone          # asked now, while the vision model is loaded: the swap pass needs it
        miss = [m for m in miss if m not in ref_gone]
        if miss:
            return {"pass": False, "verdict": "fail", "failed_check": "scene_coverage", "critical": 10 * len(miss), "minor": 0, "checks": [], "score": None,
                    "issues": [f"[scene] missing: {m}" for m in miss],
                    "fix": "The picture must clearly show " + " and ".join(miss) + " (left out of the last attempt), together with everything else in the scene."}
        v = await imagegen.screen_image(app, p, rel, s["description"], s["prompt"])
        return {**v, "pass": True, "flagged": not v.get("pass")}

    async def revise(s, v):
        if s["kind"] == "edit":
            s["edit_instruction"] += f" Also: {v['fix']}" if v.get("fix") else ""
            return
        supports_neg = bool(app.workflows.items.get(reg[s["model"]]["workflows"]["t2i"]) and "negative" in app.workflows.items[reg[s["model"]]["workflows"]["t2i"]].meta.get("params", {}))
        s["prompt"], s["negative"] = await app.critic.merge_fixes("keyframe", s["prompt"], s.get("negative", ""), [v["fix"]], supports_neg)
        ad = await app.router.adapt_prompt(reg[s["model"]], s["prompt"], {"art_direction": s["description"], "references": "none"})
        s["send_prompt"], s["send_negative"] = ad["prompt"], ", ".join(x for x in (ad.get("negative", ""), s["negative"]) if x)

    def on_ready(s, att, flagged):
        s["best"] = s["attempts"].index(att)
        p.save()
        emit("style_sample", sample=s["id"], round=rnd["id"], flagged=flagged)

    if variants > 1 and all(s_["kind"] == "t2i" for s_ in specs):
        await takes_loop(app, p, rnd, specs, variants, render, screen, revise, elements, emit)
    else:
        batch = imagegen.ScreenedBatch(app, p, render, screen, revise, on_ready, max_attempts=max(1, int(getattr(app.cfg, "style_attempts", 2))), log=lambda m: app.log(m),
                                      on_rendered=lambda s_, a_: (p.save(), emit("style_sample", sample=s_["id"], round=rnd["id"], pending=True)) and None)
        await batch.run(specs)
    for s_ in specs:                                    # a sample with flaws is shown with a flag instead of being redrawn
        a_ = sample_best_attempt(s_)
        if s_.get("status") == "passed" and a_ and (a_.get("review") or {}).get("verdict") == "fail":
            s_["status"] = "needs_review"
    p.save()
    await swap_refs(app, p, specs, canvas, elements, emit)        # the user's own product / character / prop, drawn into each sample in place of its stand-in
    p.save()
    emit("styles", round=rnd["id"], state="done")
    return rnd


def apply_source_recipe(dec: dict, source: dict, matched: dict) -> None:
    """The faithful sample uses the reference's own LoRAs (those installed here for this model's base, at its strengths) and its sampler settings (steps, cfg / guidance, sampler, scheduler)."""
    loras = [{"name": l["name"], "id": l["id"], "strength": round(float(l["strength"]), 2)} for l in matched.get("loras", []) if l.get("base") == matched.get("model_base")][:3]
    if loras:
        dec["loras"] = loras
    sm = source.get("sampler") or {}
    st = dict(dec.get("settings") or {})
    for src_k, k in (("steps", "steps"), ("cfg", "cfg"), ("guidance", "guidance"), ("sampler_name", "sampler"), ("scheduler", "scheduler")):
        v = sm.get(src_k)
        if v is not None and (isinstance(v, str) or isinstance(v, (int, float))) and (k in ("sampler", "scheduler") or float(v) > 0):
            st[k] = v
    dec["settings"] = st
    dec["from_reference_recipe"] = True


async def initial_round(app: "App", p: Project, n: int = 4, note: str = "", emit: Callable = lambda *a, **k: None, free: bool = False) -> dict:
    """Pick the scene (once) and generate the Style step's samples:
       no style reference           n (3-5) clearly different styles
       reference WITH a usable recipe   ONE sample, drawn with the reference's own model / LoRAs / settings (a new scene in the look of the picture)
       reference, recipe unusable   4 different attempts at recreating it (different models and wordings) to choose the closest from
       free=True                    the user asked for other styles instead: the reference is ignored"""
    await app.vram.to_planner("styles")
    st = p.data["styles"]
    if not st.get("scene"):
        _act(app, "choosing the scene all the styles will show")
        st["scene"] = await pick_scene(app, p)
        p.save()
    if style_refs(p):
        _act(app, "studying your style reference and reading its recipe")
    await analyze_style_reference(app, p)              # a style reference picture: reverse-engineer its look (and read its recipe) before anything is proposed
    _act(app, "finding your pictures in the scene")
    await decide_scene_refs(app, p, st["scene"])      # every round: new uploads count, removed ones stop counting
    _act(app, "listing what must be visible in the scene")
    els = await scene_elements(app, p, st["scene"])
    mode, ana = ("none", None) if free else reference_mode(p)
    st["mode"] = mode
    words_note = "" if note.strip().lower() == "regenerate" else note           # "Regenerate all" with no comment passes the word "regenerate": that is not an instruction
    if mode == "none" and not 3 <= n <= 5:
        raise ValueError("3 to 5 style samples")
    p.save()
    avoid = [s["name"] for r in st["rounds"] for s in r["samples"]] if note else []
    forced: list[str | None] = []
    matched = ((ana or {}).get("source") or {}).get("matched") or {}
    if mode == "recipe":
        spec = faithful_spec(ana)
        if words_note:                                 # "like this but warmer": the words change, the recipe stays
            try:
                fb = await interpret_feedback(app, p, {**spec, "model": matched["model_id"]}, words_note)
                spec.update(prefix=fb["prefix"], suffix=fb["suffix"], negative=fb["negative"], description=fb.get("description") or spec["description"])
            except Exception as e:  # noqa: BLE001
                app.log(f"style note could not be applied to the reference's words ({e})", "warn")
        specs_in, forced = [spec], [matched["model_id"]]
    elif mode == "attempts":
        _act(app, "planning the attempts at recreating your reference")
        specs_in = await propose_attempts(app, p, max(3, min(5, n)), words_note, ana)
        attrs0 = {"category": ana["category"], "medium": ana["medium"], "style_tags": ana["style_tags"], "needs_readable_text": False, "mode": "new", "has_reference_images": False,
                  "priority": "quality", "destination": "video_keyframe", "commercial_use": False, "multi_subject": multi_subject(els)}
        forced = await attempt_models(app, p, attrs0, len(specs_in))
    else:
        _act(app, f"planning {n} different styles")
        specs_in, forced = await propose_styles(app, p, n, note, avoid), []
    specs = []
    for idx, sp in enumerate(specs_in):
        attrs = {"look_name": sp["name"], "medium": sp["medium"], "category": sp["category"], "style_tags": sp["style_tags"], "needs_readable_text": False, "mode": "new",
                 "has_reference_images": False, "priority": "quality", "destination": "video_keyframe", "commercial_use": False, "multi_subject": multi_subject(els)}
        force = forced[idx] if idx < len(forced) else None
        _act(app, f"choosing the image model and LoRAs for style {idx + 1} of {len(specs_in)}")
        dec = await app.router.decide(p, attrs, sp["description"], force_model=force, persist=False)
        if mode == "none":
            dec = await _diversify(app, p, attrs, sp, dec, specs)
        if mode == "recipe" and force and dec.get("model") == force:
            apply_source_recipe(dec, ana["source"], matched)                           # the reference's own LoRAs and sampler settings
        elif mode == "attempts" and matched.get("loras"):                              # the reference's LoRAs, where one exists here for this attempt's model family
            base = app.router.registry()["models"].get(dec.get("model"), {}).get("base")
            ls = [l for l in matched["loras"] if l.get("base") == base]
            if ls:
                dec["loras"] = [{"name": l["name"], "id": l["id"], "strength": round(float(l["strength"]), 2)} for l in ls][:3]
        specs.append(sample_from_spec(p, sp, dec, idx))
    kind = "initial" if not note else "regenerate_all"
    return await run_round(app, p, kind, specs, note, emit=emit, variants=max(1, int(getattr(app.cfg, "style_variants", 1))))


async def regenerate_all(app: "App", p: Project, note: str = "", n: int = 4, emit: Callable = lambda *a, **k: None, free: bool = False) -> dict:
    return await initial_round(app, p, n, note or "regenerate", emit, free)


async def revise_round(app: "App", p: Project, sample_id: str, feedback: str, route: str = "edit", n: int = 3, emit: Callable = lambda *a, **k: None) -> dict:
    """'Like this, but change X'. route='edit' applies the change to the chosen image with an edit model (keeps what the user liked);
    route='regenerate' makes new images from a revised prompt (explores more widely). Same model + LoRAs unless the change needs different ones."""
    parent = find_sample(p, sample_id)
    if not parent:
        raise KeyError(sample_id)
    best = sample_best_attempt(parent)
    if route == "edit" and not (best and best.get("file")):
        raise ValueError("the chosen sample has no image to edit")
    await app.vram.to_planner("style feedback")
    fb = await interpret_feedback(app, p, parent, feedback)
    spec = {**parent, "name": fb["name"] or parent["name"], "description": fb["description"] or parent["description"], "prefix": fb["prefix"], "suffix": fb["suffix"],
            "negative": fb["negative"], "category": fb.get("category") or parent.get("category"), "style_tags": fb.get("style_tags") or parent.get("style_tags", [])}
    dec = parent.get("decision")
    if fb.get("needs_different_model") and route == "regenerate":
        attrs = {"look_name": spec["name"], "medium": parent.get("medium") or "illustration", "category": spec["category"], "style_tags": spec["style_tags"], "needs_readable_text": False,
                 "mode": "new", "has_reference_images": False, "priority": "quality", "destination": "video_keyframe", "commercial_use": False}
        dec = await app.router.decide(p, attrs, feedback, persist=False)
    specs = []
    for i in range(n):
        s = sample_from_spec(p, spec, dec, i, feedback=(parent.get("feedback", []) + [feedback]), lineage=(parent.get("lineage", []) + [parent["id"]]))
        if route == "edit":
            # the edit result is judged by what it looks like; later images are generated from the revised words (prefix/suffix/negative)
            s.update(kind="edit", refs=[], edit_instruction=fb["edit_instruction"], source_file=best["file"], model=parent["model"], loras=parent.get("loras", []), settings=parent.get("settings", {}),
                     decision=parent.get("decision"))
        specs.append(s)
    return await run_round(app, p, "revise", specs, feedback, parent=sample_id, emit=emit, route=route)


async def combine_round(app: "App", p: Project, instruction: str, sample_ids: list[str], n: int = 3, emit: Callable = lambda *a, **k: None) -> dict:
    """'Palette from #2, lighting from #4': builds a new style from the instruction (model + LoRAs of the first sample referenced)."""
    picked = [find_sample(p, i) for i in sample_ids]
    if not picked or any(x is None for x in picked):
        raise KeyError("unknown sample")
    await app.vram.to_planner("combine styles")
    j = await combine_specs(app, p, instruction, picked)
    base = picked[0]
    spec = {**base, "name": j["name"], "description": j["description"], "prefix": j["prefix"], "suffix": j["suffix"], "negative": j["negative"]}
    specs = []
    for i in range(n):
        s = sample_from_spec(p, spec, base.get("decision"), i, feedback=[f"combine: {instruction}"] + base.get("feedback", []), lineage=[x["id"] for x in picked])
        specs.append(s)
    return await run_round(app, p, "combine", specs, instruction, parent=base["id"], emit=emit)


# ====================================================================== lookups + approval
def find_sample(p: Project, sid: str) -> dict | None:
    for r in p.data["styles"]["rounds"]:
        for s in r["samples"]:
            if s["id"] == sid:
                return s
    return None


_ORD = {"first": 1, "1st": 1, "one": 1, "second": 2, "2nd": 2, "two": 2, "third": 3, "3rd": 3, "three": 3, "fourth": 4, "4th": 4, "four": 4, "fifth": 5, "5th": 5, "five": 5}
_NEG = re.compile(r"n't|\b(not|no|never|hate|dislike|ugly|worse|worst|avoid|instead of|rather than|anything but|other than)\b", re.I)


def stated_preference(p: Project) -> dict | None:
    """The style the user NAMED in the chat (the newest message that names exactly one of the samples on screen, without a 'not'/'don't'): {sample_id, name, quote}. A safety net behind the
    assistant's own choose_style tool, so the timer never picks a different style than the one the user asked for. Names and 'style 2' / 'the second one' are understood."""
    rounds = p.data.get("styles", {}).get("rounds", [])
    if not rounds:
        return None
    since = rounds[-1].get("t", 0) - 1
    shown = [s for s in rounds[-1]["samples"] if sample_best_attempt(s)]
    allsamples = [s for r in rounds for s in r["samples"] if sample_best_attempt(s)]
    for m in reversed(p.data.get("messages", [])):
        if m.get("role") != "user" or m.get("hidden") or m.get("t", 0) < since:
            continue
        text = m.get("content") or ""
        low = text.lower()
        hits = [s for s in allsamples if s["name"].lower() in low]
        for n_word in re.findall(r"\b(?:style|option|sample|number|#)\s*(\d|one|two|three|four|five)\b|\b(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)\b(?:\s+(?:one|style|option|sample))", low):
            n = _ORD.get(next(x for x in n_word if x) if isinstance(n_word, tuple) else n_word) or (int(n_word[0]) if isinstance(n_word, tuple) and n_word[0].isdigit() else None)
            if n and 1 <= n <= len(shown) and shown[n - 1] not in hits:
                hits.append(shown[n - 1])
        if len(hits) == 1 and not _NEG.search(low):
            return {"sample_id": hits[0]["id"], "name": hits[0]["name"], "quote": text[:200]}
        if hits:
            return None                               # several styles named, or a 'not': do not guess
    return None


async def choose(app: "App", p: Project, sample_id: str, attempt: int | None = None) -> dict:
    """'Choose this one': approves the style (Gate 1). Writes look_bible.json and locks the look for the whole project."""
    s = find_sample(p, sample_id)
    if not s:
        raise KeyError(sample_id)
    att = s["attempts"][attempt] if attempt is not None else sample_best_attempt(s)
    if not att or not att.get("file"):
        raise ValueError("this sample has no image")
    ref = f"assets/styles/approved{Path(att['file']).suffix}"
    shutil.copy(p.dir / att["file"], p.dir / ref)
    palette = await describe_palette(app, p, ref)
    dec = dict(s.get("decision") or {})
    history = list(dict.fromkeys(s.get("feedback", [])))
    bible = {
        "name": s["name"], "description": s["description"], "approved": now(), "source_sample": s["id"], "category": s.get("category"), "style_tags": s.get("style_tags", []),
        "model": s["model"], "edit_model": dec.get("edit_model"), "text_model": dec.get("text_model"), "fallbacks": dec.get("fallbacks", []),
        "loras": s.get("loras", []), "prefix": s["prefix"], "suffix": s["suffix"], "negative": s.get("negative", ""), "style_reference": ref, "palette": palette,
        "feedback_history": history, "settings": s.get("settings", {}), "prompt_style": dec.get("prompt_style", NAT), "scene": p.data["styles"].get("scene", ""),
        "reason": dec.get("reason", ""),
    }
    (p.dir / "look_bible.json").write_text(json.dumps(bible, indent=2))
    p.data["look_bible"] = bible
    # the pipeline reads p.data["look"]: same fields plus the style words
    look = {**dec, "project_look": s["name"], "model": s["model"], "loras": s.get("loras", []), "settings": s.get("settings", {}), "locked": True, "manual": False, "from_look_bible": True,
            "prefix": s["prefix"], "suffix": s["suffix"], "negative": s.get("negative", ""), "style_reference": ref, "palette": palette, "feedback_history": history,
            "attributes": {**(dec.get("attributes") or {}), "category": s.get("category") or "cinematic"}, "post": dec.get("post", [])}
    look.setdefault("fallbacks", [])
    p.data["look"] = look
    p.data["plan"]["style"] = f"{s['description']} ({s['prefix']})"[:300]
    p.data["styles"]["chosen"] = s["id"]
    s["chosen_attempt"] = s["attempts"].index(att)
    p.save()
    await clean_look(app, p)                       # the style words may carry the sample scene's content (a forest, a deer): keep only HOW things look
    gates.approve_gate(p, "style")
    return bible


# ====================================================================== style words must not carry scene content
NEGATION = re.compile(r"^(?:no|not|without|avoid|never|don'?t(?: show)?)\s+(.+)$", re.I)


def phrases(text: str) -> list[str]:
    return [x.strip(" .;") for x in re.split(r"[,;\n]", text or "") if x.strip(" .;")]


def move_negations(prefix: str, suffix: str, negative: str) -> tuple[list[str], list[str], str]:
    """'no gore', 'no human faces' inside a positive prompt make image models DRAW those things. Move them to the negative list ('gore', 'human faces'). Pure code."""
    keep: list[list[str]] = [[], []]
    neg = phrases(negative)
    for i, text in enumerate((prefix, suffix)):
        for ph in phrases(text):
            m = NEGATION.match(ph)
            if m:
                if m.group(1).lower() not in {x.lower() for x in neg}:
                    neg.append(m.group(1))
            elif ph.lower() not in {x.lower() for x in keep[0] + keep[1]}:
                keep[i].append(ph)
    return keep[0], keep[1], ", ".join(neg)


async def clean_words(app: "App", prefix: list[str], suffix: list[str], scene: str, description: str, places: list[str]) -> dict:
    """Ask Qwen to separate HOW from WHAT in the style words. Phrases that name what the sample scene shows are removed; phrases that mix both are rewritten to keep only the
    how ('dark fantasy forest' -> 'dark fantasy')."""
    user = (f"Style: {description}\nThe sample scene these words were first used with: {scene}\n"
            f"Other places the film also needs to look right in: {', '.join(places) if places else 'any other place (a desert, an interior, underwater, a city)'}\n\n"
            f"PREFIX phrases: {json.dumps(prefix)}\nSUFFIX phrases: {json.dumps(suffix)}\n\n"
            "Return the prefix and suffix phrases cleaned for use in ANY of those places: KEEP phrases about medium, rendering, texture, palette, lighting quality, mood, camera / framing look "
            "('stylized 3d render', 'soft lighting', 'moonlit teal and silver palette', 'cinematic', 'first-person POV'). REMOVE phrases that name what the sample scene contains "
            "(landscape, plants, creatures, objects, weather, places). REWRITE a phrase that mixes both so only the how remains. List what you removed in `removed`.")
    return await _ask(app, "You separate the STYLE of an image prompt from its CONTENT. " + STYLE_ONLY_RULE + " Answer in JSON.", user, CLEAN_SCHEMA, 0.0)


async def clean_look(app: "App", p: Project, force: bool = False) -> dict:
    """Make the approved look's prefix/suffix style-only. The originals are kept (`prefix_raw` / `suffix_raw`) so the user can restore them. Idempotent: done once per look
    (a look that is already `scene_free` is left alone unless `force`). Returns {changed, removed, moved_to_negative}."""
    lb = p.data.get("look_bible")
    look = p.data.get("look")
    if not lb or not look or (lb.get("scene_free") and not force):
        return {"changed": False, "removed": [], "moved_to_negative": []}
    raw_p, raw_s = lb.get("prefix_raw", lb["prefix"]), lb.get("suffix_raw", lb["suffix"])
    pre, suf, neg = move_negations(raw_p, raw_s, lb.get("negative", ""))
    moved = [x for x in phrases(neg) if x.lower() not in {y.lower() for y in phrases(lb.get("negative", ""))}]
    removed: list[str] = []
    scene_free = False
    try:
        places = [e["name"] for e in p.data.get("entities", []) if e["entity_type"] == "location"]
        j = await clean_words(app, pre, suf, lb.get("scene") or p.data.get("styles", {}).get("scene", ""), lb.get("description", ""), places)
        if j["prefix"] or j["suffix"]:                                   # never leave a look with no style words at all
            pre, suf, removed, scene_free = [x for x in j["prefix"] if x.strip()], [x for x in j["suffix"] if x.strip()], j["removed"], True
    except Exception as e:  # noqa: BLE001 - keep the deterministic part; try the model part again at the next generation
        app.log(f"could not clean the style words with the model ({e}); only 'no X' phrases were moved to the negative list", "warn")
    new_p, new_s = ", ".join(pre), ", ".join(suf)
    changed = (new_p, new_s) != (lb["prefix"], lb["suffix"]) or neg != lb.get("negative", "")
    lb.update(prefix_raw=raw_p, suffix_raw=raw_s, prefix=new_p, suffix=new_s, negative=neg, scene_free=scene_free, cleaned=now(), removed_scene_words=removed)
    look.update(prefix=new_p, suffix=new_s, negative=neg)
    p.data["plan"]["style"] = f"{lb.get('description', '')} ({new_p})"[:300]
    (p.dir / "look_bible.json").write_text(json.dumps(lb, indent=2))
    p.save()
    return {"changed": changed, "removed": removed, "moved_to_negative": moved}


def set_words(p: Project, prefix: str | None = None, suffix: str | None = None, negative: str | None = None, restore: bool = False) -> dict:
    """The user edits (or restores) the style words applied to every image."""
    lb, look = p.data["look_bible"], p.data["look"]
    if restore:
        prefix, suffix = lb.get("prefix_raw", lb["prefix"]), lb.get("suffix_raw", lb["suffix"])
    for k, v in (("prefix", prefix), ("suffix", suffix), ("negative", negative)):
        if v is not None:
            lb[k] = look[k] = v.strip()
    lb["scene_free"] = True                          # a manual edit (or restore) is the user's decision: never "clean" it again behind their back
    p.data["plan"]["style"] = f"{lb.get('description', '')} ({lb['prefix']})"[:300]
    (p.dir / "look_bible.json").write_text(json.dumps(lb, indent=2))
    p.save()
    return {"prefix": lb["prefix"], "suffix": lb["suffix"], "negative": lb["negative"]}
