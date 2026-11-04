"""The image-model router.

For each project it decides ONE look (a base model + up to 3 compatible LoRAs + settings) from the model registry, locks it, and
records the decision. Flow (see img_gen_models.md):

  1. brief -> attributes (LLM call)             medium, category, style tags, text needed, refs, aspect, count, speed/quality, destination
  2. capability filter (code)                   drops models that cannot do the job (text rendering, VRAM, not ready ...)
  3. rank (code)                                style fit -> measured quality (bake-off + critic results) -> speed; priors until measured
  4. LoRAs (LLM picks, code validates)          only if the LoRA's base matches the model in the registry; <= 3; strength 0.6-0.8
  5. prompt style + sampler settings            from the registry entry (rewrite happens per shot in `adapt_prompt`)
  6. decision record saved with the project
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING

from . import registry as reg_mod
from .model_kb import CATEGORIES
from .store import Project, now

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

ATTR_SCHEMA = {
    "type": "object",
    "properties": {
        "look_name": {"type": "string", "description": "2-5 word name of the visual look, e.g. 'soft watercolor storybook'"},
        "medium": {"type": "string", "enum": ["photo", "illustration", "painting", "3d", "line_art", "mixed"]},
        "category": {"type": "string", "enum": CATEGORIES, "description": (
            "closest style category: photoreal = photographs of people/lifestyle/places; cinematic = complex film-like scenes with many elements; "
            "illustration = painted, anime, storybook, cartoon or watercolor art; text_poster = posters/title cards/logos with readable words; "
            "lineart = black-and-white outlines, ink drawings, coloring pages, stencils; sticker = isolated cut-out assets / print-on-demand; "
            "surreal = dreamlike or abstract imagery; product = product/packshot photography")},
        "style_tags": {"type": "array", "items": {"type": "string"}, "description": "short style words: anime, watercolor, ink, noir, surreal, retro, ..."},
        "subject": {"type": "string"},
        "needs_readable_text": {"type": "boolean", "description": "must legible words appear INSIDE the images (titles, signs, captions drawn in the picture)?"},
        "mode": {"type": "string", "enum": ["new", "edit"]},
        "has_reference_images": {"type": "boolean"},
        "image_count": {"type": "integer"},
        "priority": {"type": "string", "enum": ["speed", "balanced", "quality"]},
        "destination": {"type": "string", "enum": ["video_keyframe", "print", "sticker", "product", "poster", "storyboard", "other"]},
        "commercial_use": {"type": "boolean"},
    },
    "required": ["look_name", "medium", "category", "style_tags", "needs_readable_text", "mode", "has_reference_images", "priority", "destination"],
}

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "model": {"type": "string", "description": "id of ONE candidate model"},
        "loras": {"type": "array", "maxItems": 3, "items": {"type": "object", "properties": {"name": {"type": "string"}, "strength": {"type": "number"}}, "required": ["name", "strength"]}},
        "edit_model": {"type": "string", "description": "id of the edit-capable model to use when a shot has reference images"},
        "reason": {"type": "string", "description": "1-3 sentences: why this model and these LoRAs fit the brief"},
        "fallbacks": {"type": "array", "items": {"type": "string"}, "description": "ids of up to 2 other candidates to try if the critic keeps failing this one"},
        "post": {"type": "array", "items": {"type": "string"}, "description": "post steps for the final stills, from: upscale (print / large output), remove_background (stickers, cut-outs). Only if the destination needs them."},
    },
    "required": ["model", "loras", "reason", "fallbacks"],
}

ADAPT_SCHEMA = {"type": "object", "properties": {"prompt": {"type": "string"}, "negative_prompt": {"type": "string"}}, "required": ["prompt", "negative_prompt"]}

SKIP_LORA_TAGS = {"speedup", "head_swap", "style_reference"}
# which LoRA style tags are relevant for which category / medium (a LoRA is attached only if one of its tags matches the brief)
RELEVANT_TAGS = {
    "photoreal": {"photoreal", "skin_detail", "film", "detail"}, "cinematic": {"film", "dark", "detail"},
    "illustration": {"illustration", "painterly", "anime", "ink", "chalk", "vector", "fantasy", "3d_cartoon", "relief"},
    "text_poster": {"vector", "illustration", "relief"}, "lineart": {"ink", "stencil", "chalk", "vector", "relief"},
    "sticker": {"sticker", "vector", "stencil"}, "surreal": {"surreal", "dark", "fantasy", "sewn_doll", "skeleton"}, "product": {"detail", "photoreal"},
}
MEDIUM_TAGS = {"painting": {"painterly"}, "line_art": {"ink", "stencil"}, "3d": {"3d", "3d_cartoon", "voxel"}, "illustration": {"illustration"}, "photo": {"photoreal", "film"}}
RESERVE_GB = 2.0


def fit_resolution(canvas: tuple[int, int], preferred: str, mult: int = 16) -> tuple[int, int]:
    """Keep the project's aspect ratio but use the model's preferred pixel budget (SDXL ~1 MP, Flux ~0.9 MP ...)."""
    pw, ph = [int(x) for x in preferred.lower().split("x")]
    cw, ch = canvas
    k = ((pw * ph) / (cw * ch)) ** 0.5
    w, h = max(256, round(cw * k / mult) * mult), max(256, round(ch * k / mult) * mult)
    return w, h


def lora_name(entry: dict) -> str:
    """Name as ComfyUI's LoraLoader expects it: path relative to the loras folder."""
    p = entry["path"]
    return p.split("/", 1)[1] if p.startswith("loras/") else p


class Router:
    def __init__(self, app: "App"):
        self.app = app

    # ------------------------------------------------------------------ registry access
    def registry(self) -> dict:
        r = reg_mod.load_registry()
        if r is None:
            r, _ = reg_mod.rescan(self.app.cfg.models_dir)
        return r

    # ------------------------------------------------------------------ 1. brief -> attributes
    async def analyze_brief(self, p: Project, hint: str = "") -> dict:
        cfg = self.app.cfg
        user_text = "\n---\n".join(m["content"] for m in p.data["messages"] if m["role"] == "user" and not m.get("hidden"))[:5000]
        ents = "; ".join(f"{e['name']} ({e['entity_type']}): {e['visual'][:90]}" for e in p.data.get("entities", []))[:900]
        shots = p.data["shots"]
        ctx = (f"User's requests:\n{user_text}\n\nPlan title: {p.data['plan'].get('title')}\nLogline: {p.data['plan'].get('logline')}\n"
               f"Art direction: {p.data['plan'].get('style') or '(none)'}\nEntities: {ents or '(none)'}\nShots: {len(shots)} "
               f"({', '.join(sorted({s['kind'] for s in shots}))}); canvas {p.data['settings']['aspect']}\n"
               f"Reference images supplied by the user: {sum(1 for a in p.data['assets'] if a['kind'] == 'image')}\n"
               + (f"Extra instruction about the look from the user: {hint}\n" if hint else ""))
        msg = [{"role": "system", "content": "You analyse a creative brief for an AI image pipeline and describe what kind of images are needed. Answer in JSON only. "
                "The images are keyframes for video clips unless the brief says otherwise. `needs_readable_text` is true only if legible words must be drawn INSIDE the pictures."},
               {"role": "user", "content": ctx}]
        try:
            m = await self.app.ollama.chat(cfg.planner_model, msg, think=False, fmt=ATTR_SCHEMA, options={"num_ctx": cfg.planner_ctx, "temperature": 0.1},
                                           keep_alive=cfg.planner_keep_alive)
            a = json.loads(m["content"])
        except Exception as e:
            self.app.log(f"router: brief analysis failed ({e}); using neutral attributes", "warn")
            a = {"look_name": "default look", "medium": "photo", "category": "cinematic", "style_tags": [], "needs_readable_text": False, "mode": "new",
                 "has_reference_images": False, "priority": "balanced", "destination": "video_keyframe"}
        a = self.keyword_overrides(user_text + " " + (p.data["plan"].get("style") or "") + " " + hint, a)
        a["image_count"] = int(a.get("image_count") or len(shots) or 1)
        a.setdefault("commercial_use", False)
        return a

    @staticmethod
    def keyword_overrides(text: str, a: dict) -> dict:
        """Deterministic safety net for clear-cut categories the LLM sometimes blurs together."""
        t = text.lower()
        if re.search(r"line.?art|lineart|coloring page|colouring page|stencil|ink (drawing|outline|line)|outline drawing|black and white ink", t):
            a.update(category="lineart", medium="line_art")
            a["style_tags"] = sorted(set(a.get("style_tags", [])) | {"ink"})
        elif re.search(r"\bstickers?\b|die.?cut|print.on.demand", t):
            a.update(category="sticker", destination="sticker")
        elif a.get("needs_readable_text") and re.search(r"poster|title card|logo|headline|typograph|book cover|flyer", t):
            a.update(category="text_poster")
        return a

    # ------------------------------------------------------------------ 2. capability filter
    def filter_candidates(self, r: dict, attrs: dict, vram_total_gb: float) -> tuple[list[dict], list[str]]:
        out, dropped = [], []
        for e in r["models"].values():
            if e.get("kind") not in ("t2i", "edit") or "t2i" not in e.get("kinds", [e.get("kind")]):
                continue
            why = None
            wfs = e.get("workflows", {})
            if not e.get("ready"):
                why = f"missing files: {', '.join(e.get('missing', []))}"
            elif not wfs.get("t2i") or not (self.app.workflows.items.get(wfs["t2i"]) and not self.app.workflows.items[wfs["t2i"]].problems):
                why = "no usable workflow (check the Workflows tab)"
            elif attrs.get("needs_readable_text") and e["capabilities"].get("text_rendering") in ("poor", "none"):
                why = "cannot render readable text"
            elif e.get("vram_gb", 0) > vram_total_gb - RESERVE_GB:
                why = f"needs ~{e['vram_gb']} GB VRAM"
            elif e.get("variant_of") and e["variant_of"] in r["models"]:
                why = f"variant of {e['variant_of']} (kept as an alternative file, not ranked separately)"
            if why:
                dropped.append(f"{e['id']}: {why}")
            else:
                out.append(e)
        return out, dropped

    # ------------------------------------------------------------------ 3. rank
    @staticmethod
    def category_baseline(r: dict, category: str) -> float | None:
        """The pass rate of ALL measured models in this category. The critic is strict, so most attempts of every model fail: a model must be judged against that average,
        not against the untested models' default scores (which is how the most-used, best models once ended up ranked below checkpoints that had never been tried)."""
        n = p = 0
        for e in r.get("models", {}).values():
            m = (e.get("measured") or {}).get(category)
            if m and m.get("n"):
                n += m["n"]
                p += m["pass"]
        return (p / n) if n >= 8 else None

    @staticmethod
    def _measured_quality(e: dict, category: str, prior: float, baseline: float | None = None) -> tuple[float, str]:
        m = (e.get("measured") or {}).get(category)
        if not m or not m.get("n"):
            return prior, "prior"
        if baseline is None:      # too little data anywhere to know what "average" is: trust the prior
            return prior, f"prior (measured {m['pass']}/{m['n']}, no average to compare with yet)"
        g = max(0.02, baseline)
        w = 10.0                  # pseudo-count at the average rate: a handful of results moves the score only a little
        rate = (m["pass"] + w * g) / (m["n"] + w)
        ratio = max(0.6, min(1.2, rate / g))         # better or worse than the average model, bounded
        return min(1.0, prior * ratio), f"measured {m['pass']}/{m['n']} vs {g:.0%} average"

    def rank(self, cands: list[dict], attrs: dict, r: dict) -> list[dict]:
        cat = attrs.get("category", "cinematic")
        tags = {t.lower() for t in attrs.get("style_tags", [])}
        speed_w = {"speed": 0.35, "balanced": 0.12, "quality": 0.04}.get(attrs.get("priority", "balanced"), 0.12)
        ranked = []
        baseline = self.category_baseline(r, cat)
        for e in cands:
            prior = e["strengths"].get(cat, 0.5)
            fit, src = self._measured_quality(e, cat, prior, baseline)
            pref = (e.get("user_preference") or {}).get(cat)
            style_bonus = 0.0
            loras = [r["models"][i] for i in e.get("loras", []) if i in r["models"]]
            n_match = sum(1 for l in loras if (set(l.get("style_tags", [])) & tags) and l["base_confidence"] == "high")
            style_bonus = min(0.10, 0.04 * n_match)  # a matching style LoRA is a real asset
            weak = e.get("weak_spots") or {}
            runs = sum(int(m.get("n") or 0) for m in (e.get("measured") or {}).values())
            # a weak spot is a defect that keeps coming back for THIS model (a fifth of its runs or more), not one that merely added up because the model is used a lot
            penalty = min(0.15, 0.03 * sum(1 for k, v in weak.items() if v >= 3 and v >= 0.2 * max(runs, 1)))
            speed = min(1.0, e.get("speed_prior", 0.5))
            if e.get("speed_s_per_image"):
                speed = max(0.0, min(1.0, 1.0 - e["speed_s_per_image"] / 60.0))
            score = fit * (1 - speed_w) + speed * speed_w + style_bonus - penalty + (0.25 if pref else 0.0)
            if e.get("low_priority"):
                score -= 0.2
            if attrs.get("multi_subject") and e.get("prompt_style") == "tags_with_negative":
                score -= 0.2          # tag-prompt models (SDXL, SD 1.5) cannot keep two subjects and an action apart: they draw one and drop the rest
            ranked.append({"id": e["id"], "score": round(score, 3), "fit": round(fit, 3), "fit_source": src, "speed": round(speed, 2),
                           "style_bonus": round(style_bonus, 2), "penalty": round(penalty, 2), "user_pick": bool(pref)})
        ranked.sort(key=lambda x: -x["score"])
        return ranked

    # ------------------------------------------------------------------ 4. LoRA eligibility
    def eligible_loras(self, e: dict, attrs: dict, r: dict, limit: int = 18) -> list[dict]:
        tags = self.wanted_tags(attrs)
        out = []
        for lid in e.get("loras", []):
            l = r["models"].get(lid)
            if not l or l.get("domain") != "image" or l["base"] != e["base"]:
                continue
            if not (l["base_confidence"] == "high" or l.get("verified")):
                continue  # inferred-only bases must be test-loaded first
            if set(l.get("style_tags", [])) & SKIP_LORA_TAGS:
                continue
            if not (set(l.get("style_tags", [])) & tags):
                continue  # untagged or unrelated LoRAs are never attached automatically
            out.append(l)
        out.sort(key=lambda l: -len(set(l.get("style_tags", [])) & tags))
        return out[:limit]

    @staticmethod
    def wanted_tags(attrs: dict) -> set[str]:
        """Style tags a LoRA must share with the brief: the brief's own words plus tags implied by its category/medium."""
        words = {w for t in attrs.get("style_tags", []) for w in re.split(r"[\s,/_-]+", t.lower()) if w}
        from .model_kb import STYLE_TOKENS
        mapped = {tag for tok, tag in STYLE_TOKENS.items() if any(tok in w or w in tok for w in words if len(w) > 3)}
        return mapped | words | RELEVANT_TAGS.get(attrs.get("category", ""), set()) | MEDIUM_TAGS.get(attrs.get("medium", ""), set())

    # ------------------------------------------------------------------ the whole flow
    async def route(self, p: Project, hint: str = "", force_model: str | None = None) -> dict:
        attrs = await self.analyze_brief(p, hint)
        return await self.decide(p, attrs, hint, force_model, persist=True)

    async def decide(self, p: Project, attrs: dict, hint: str = "", force_model: str | None = None, persist: bool = False) -> dict:
        """Filter -> rank -> LoRAs -> decision record for GIVEN attributes. persist=False returns the record without locking it into the project
        (used to pick the model + LoRAs for each style sample)."""
        from .vram import gpu_usage
        r = self.registry()
        g = await gpu_usage()
        vram_total = (g["total_mb"] / 1024) if g else 32.0
        cands, dropped = self.filter_candidates(r, attrs, vram_total)
        if not cands:
            raise RuntimeError("no image model passes the capability filter; check Models → flags")
        ranked = self.rank(cands, attrs, r)
        by_id = {e["id"]: e for e in cands}
        top = ranked[:5]
        lines = []
        for i, c in enumerate(top, 1):
            e = by_id[c["id"]]
            lo = self.eligible_loras(e, attrs, r)
            lines.append(f"{i}. id={e['id']} — {e['name']} [{e['prompt_style']}] score {c['score']} (style fit {c['fit']} {c['fit_source']}; speed {c['speed']}; "
                         f"text {e['capabilities']['text_rendering']}; refs {e['capabilities'].get('reference_images')}; ~{e['vram_gb']} GB)\n"
                         f"   eligible LoRAs (verified for this base): " + ("; ".join(f"{lora_name(l)} [{','.join(l.get('style_tags', [])) or 'untagged'}]" for l in lo) or "none"))
        edit_opts = [e for e in r["models"].values() if "edit" in e.get("kinds", []) and e.get("ready") and e.get("workflows", {}).get("edit")]
        edit_txt = "\n".join(f"- {e['id']}: {e['name']} — {e.get('capabilities', {}).get('max_refs')} refs; strengths: identity/edit "
                             f"({'shares the Klein base, so Klein LoRAs apply' if e['base'] == 'flux2_klein_9b' else 'separate base'})" for e in edit_opts)
        prompt = (f"Brief attributes: {json.dumps(attrs)}\nUser hint about the look: {hint or '(none)'}\n"
                  f"Locked-look rule: choose the model and LoRAs ONCE for the whole project; do not mix models inside a sequence.\n\n"
                  f"Ranked candidates (already filtered for capability; scores combine style fit, measured results and speed):\n" + "\n".join(lines) +
                  f"\n\nEdit-capable models for shots that carry reference images:\n{edit_txt}\n\n"
                  "Pick the model (normally the top-ranked one unless the brief clearly favours another), at most 3 LoRAs from ITS eligible list (use the exact names), "
                  "start strengths at 0.6-0.8, an edit_model for reference-conditioned shots, up to 2 fallbacks from the candidates, and any post steps "
                  "(upscale / remove_background) the destination needs.")
        cfg = self.app.cfg
        dec: dict = {}
        try:
            m = await self.app.ollama.chat(cfg.planner_model, [{"role": "system", "content": "You are the model router of a local image pipeline. Answer in JSON only."},
                                                              {"role": "user", "content": prompt}],
                                           think=False, fmt=DECISION_SCHEMA, options={"num_ctx": cfg.planner_ctx, "temperature": 0.2}, keep_alive=cfg.planner_keep_alive)
            dec = json.loads(m["content"])
        except Exception as e:
            self.app.log(f"router: LLM decision failed ({e}); using the top-ranked model", "warn")
        return self.finalize(p, r, attrs, ranked, by_id, dec, dropped, force_model, persist)

    # ------------------------------------------------------------------ validation (the LLM suggests, code decides)
    def finalize(self, p: Project, r: dict, attrs: dict, ranked: list[dict], by_id: dict, dec: dict, dropped: list[str], force_model: str | None = None, persist: bool = True) -> dict:
        ids = [c["id"] for c in ranked]
        model = force_model if force_model in by_id else (dec.get("model") if dec.get("model") in by_id else ids[0])
        e = by_id[model]
        el = {lora_name(l): l for l in self.eligible_loras(e, attrs, r, limit=200)}
        loras, seen = [], set()
        for l in dec.get("loras", []) if not force_model else []:
            n = str(l.get("name", ""))
            n = n if n in el else next((k for k in el if k.lower().startswith(n.lower().rsplit(".", 1)[0]) or n.lower() in k.lower()), None)
            if n and n in el and n not in seen and len(loras) < 3:
                seen.add(n)
                loras.append({"name": n, "id": el[n]["id"], "strength": round(max(0.6, min(0.8, float(l.get("strength", 0.7)))), 2)})
        fb = [f for f in dec.get("fallbacks", []) if f in by_id and f != model][:2] or [i for i in ids if i != model][:2]
        edit = dec.get("edit_model")
        edit_ok = {x["id"] for x in r["models"].values() if "edit" in x.get("kinds", []) and x.get("ready") and x.get("workflows", {}).get("edit")}
        if "flux3-image-klein-bf16" in edit_ok:      # app default: the best reference-conditioned model installed (the others stay as fallbacks)
            edit = "flux3-image-klein-bf16"
        elif edit not in edit_ok:
            edit = "flux-2-klein-9b-fp8" if "flux-2-klein-9b-fp8" in edit_ok else (sorted(edit_ok)[0] if edit_ok else None)
        text_models = [x["id"] for x in by_id.values() if x["capabilities"].get("text_rendering") == "excellent"]
        if attrs.get("priority") == "speed" and e.get("fast") and not force_model:  # e.g. Qwen Image 2512 + Lightning LoRA: a 4-step draft model
            fl = r["models"].get(e["fast"]["lora_id"])
            if fl and not any(l["id"] == fl["id"] for l in loras):
                loras = loras + [{"name": lora_name(fl), "id": fl["id"], "strength": 1.0}]
                e = {**e, "defaults": {**e["defaults"], "steps": e["fast"]["steps"], "cfg": e["fast"]["cfg"]}}
        if (e["base"] == "qwen_image") and "qwen_image_edit_2511_fp8mixed" in edit_ok and not (dec.get("edit_model") in edit_ok and dec.get("edit_model") != "flux-2-klein-9b-fp8"):
            edit = "qwen_image_edit_2511_fp8mixed"  # same base as the look model: LoRAs and style carry over to reference-conditioned shots
        canvas = p.canvas()
        w, h = fit_resolution(canvas, e["defaults"].get("resolution", "1280x704"))
        post = [x for x in dec.get("post", []) if x in ("upscale", "remove_background")]
        if attrs.get("destination") == "sticker" and "remove_background" not in post:
            post.append("remove_background")
        lic = [f"{x}: {r['models'][x]['license_note']}" for x in dict.fromkeys([model] + fb[:1]) if x in r["models"]]
        look = {
            "project_look": attrs.get("look_name", "project look"), "model": model, "edit_model": edit, "text_model": text_models[0] if text_models else None,
            "loras": loras, "settings": {"steps": e["defaults"].get("steps"), "cfg": e["defaults"].get("cfg"), "guidance": e["defaults"].get("guidance"),
                                         "sampler": e["defaults"].get("sampler"), "scheduler": e["defaults"].get("scheduler"), "resolution": f"{w}x{h}"},
            "prompt_style": e["prompt_style"], "reason": dec.get("reason") or f"Highest-ranked model for '{attrs.get('category')}' ({ranked[0]['fit_source']} scores).",
            "fallbacks": fb, "post": post, "attributes": attrs, "ranking": ranked[:6], "dropped": dropped[:12],
            "license_notes": lic if attrs.get("commercial_use") else [], "decided_at": now(), "locked": True,
            "manual": bool(force_model), "registry_scan": r.get("scanned"),
        }
        if attrs.get("commercial_use"):
            look["license_warning"] = "This project is marked commercial: check the license terms of the chosen model(s) before selling the output."
        if persist:
            p.data["look"] = look
            p.save()
        return look

    def legacy_look(self, p: Project) -> dict:
        """Projects that already have rendered images keep the model they were made with (Flux 2 Klein) instead of being silently re-routed."""
        r = self.registry()
        m = r["models"].get("flux-2-klein-9b-fp8")
        res = fit_resolution(p.canvas(), (m or {}).get("defaults", {}).get("resolution", "1280x704"))
        look = {"project_look": "existing project (Flux 2 Klein)", "model": "flux-2-klein-9b-fp8", "edit_model": "flux-2-klein-9b-fp8", "text_model": None, "loras": [],
                "settings": {"steps": 4, "cfg": 1.0, "guidance": None, "sampler": "euler", "scheduler": None, "resolution": f"{res[0]}x{res[1]}"},
                "prompt_style": "natural_language_detailed", "reason": "Images were already rendered with Flux 2 Klein before model routing existed; the look is kept so the project stays consistent. Use Re-route to choose a new look.",
                "fallbacks": [], "post": [], "attributes": {"category": "cinematic"}, "ranking": [], "dropped": [], "license_notes": [], "decided_at": now(), "locked": True, "manual": False, "legacy": True}
        p.data["look"] = look
        p.save()
        return look

    # ------------------------------------------------------------------ resolve what a given shot should use
    def chain(self, look: dict, n_refs: int, graphic: bool) -> list[str]:
        """Models to try, in order: the look's choice first, then the fallbacks (alternate edit models when references are involved)."""
        models = self.registry()["models"]
        if n_refs > 0:
            edits = [i for i, e in models.items() if "edit" in e.get("kinds", []) and e.get("ready") and e.get("workflows", {}).get("edit")]
            first = look.get("edit_model") if look.get("edit_model") in edits else (edits[0] if edits else None)
            return [x for x in [first] + [i for i in edits if i != first] if x]
        if graphic and look.get("text_model"):
            return [look["text_model"], look["model"]]
        return [look["model"]] + [f for f in look.get("fallbacks", []) if f in models]

    def workflow_for(self, look: dict, shot: dict, n_refs: int, graphic: bool, override_model: str | None = None) -> tuple[str, dict]:
        """-> (workflow name, model entry) for a keyframe given the locked look."""
        r = self.registry()
        models = r["models"]
        if n_refs > 0:
            e = models.get(override_model or "") or models.get(look.get("edit_model") or "")
            wfs = (e or {}).get("workflows", {}).get("edit", {})
            if e and wfs:
                k = str(min(n_refs, max(int(x) for x in wfs)))
                return wfs[k], e
        mid = override_model or (look.get("text_model") if graphic and look.get("text_model") else look["model"])
        e = models.get(mid) or models[look["model"]]
        return e["workflows"]["t2i"], e

    def loras_for(self, look: dict, e: dict) -> list[dict]:
        """The look's LoRAs, but only those whose base matches the model actually used."""
        r = self.registry()
        out = []
        for l in look.get("loras", []):
            ent = r["models"].get(l.get("id", ""))
            if ent and ent["base"] == e["base"]:
                out.append({"name": l["name"], "strength": l["strength"]})
        return out

    # ------------------------------------------------------------------ prompt rewriting in the model's own style
    async def adapt_prompt(self, e: dict, prompt: str, ctx: dict) -> dict:
        """Return {'prompt', 'negative'} for this model; natural-language models pass through unchanged."""
        style = e["prompt_style"]
        if style == "natural_language_detailed":
            return {"prompt": prompt, "negative": ""}
        cfg = self.app.cfg
        if style == "tags_with_negative":
            sys_p = ("Rewrite the image description for a Stable Diffusion XL / 1.5 model: a comma-separated list of weighted tags and short phrases "
                     "(subject, action, setting, lighting, medium, style, quality words like 'masterpiece, best quality') followed by a NEGATIVE prompt of unwanted things "
                     "(e.g. 'blurry, deformed, extra limbs, bad hands, text, watermark'). Use (word:1.2) weighting sparingly. Keep identity details (names are not understood: describe appearance).")
        elif style == "structured_json":
            ex = (json.loads(self._ideogram_example()) if self._ideogram_example() else {})
            sys_p = ("Rewrite the request as an Ideogram 4 structured JSON prompt. Schema: {\"high_level_description\": str, \"style_description\": {\"aesthetics\": str, \"lighting\": str, "
                     "\"photo\" or \"art_style\": str, \"medium\": str, \"color_palette\": [up to 16 hex colors]}, \"compositional_deconstruction\": {\"background\": str, \"elements\": [ "
                     "{\"type\": \"text\"|\"object\"|\"person\", \"text\": exact words for type text, \"description\": str, \"bbox\": [x1,y1,x2,y2] on a 0-1000 grid} ]}}. "
                     "The context gives the project's ART DIRECTION: reflect it in style_description (aesthetics, medium, color_palette) so the picture matches the rest of the film. Put EVERY word that must be readable in a type=text element with the exact spelling. Make the artwork full-bleed (fills the whole frame, no border, no transparent canvas). "
                     "Return the JSON document as a STRING in `prompt`; leave negative_prompt empty. Example of the shape: " + json.dumps(ex)[:1500])
        else:  # edit instruction
            sys_p = ("Rewrite the scene as an EDIT INSTRUCTION for Qwen Image Edit. Refer to the reference images as 'image 1', 'image 2', 'image 3' using the mapping given, say what to "
                     "create/change AND what to keep exactly the same (face, hair, clothing, layout). Imperative, 1-3 sentences. Leave negative_prompt empty.")
        user = f"Request:\n{prompt}\n\nContext: {json.dumps(ctx)[:900]}"
        try:
            m = await self.app.ollama.chat(cfg.planner_model, [{"role": "system", "content": sys_p + " Answer in JSON with keys prompt and negative_prompt."},
                                                              {"role": "user", "content": user}],
                                           think=False, fmt=ADAPT_SCHEMA, options={"num_ctx": cfg.planner_ctx, "temperature": 0.3}, keep_alive=cfg.planner_keep_alive)
            j = json.loads(m["content"])
            return {"prompt": j["prompt"].strip() or prompt, "negative": (j.get("negative_prompt") or "").strip()}
        except Exception as ex:
            self.app.log(f"prompt adaptation for {e['id']} failed ({ex}); using the original prompt", "warn")
            return {"prompt": prompt, "negative": ""}

    async def plan_replace(self, shot: dict, base_entry: dict, replace_refs: list[dict], locations: list[dict], art_direction: str) -> dict:
        """LLM step for the 'replace' reference strategy -> {'scene_prompt', 'instruction'}.
        scene_prompt: what the LOOK model draws (generic stand-ins instead of names); instruction: what Qwen Image Edit then does with the references."""
        cfg = self.app.cfg
        refs_txt = "\n".join(f"- image {i + 2} = {r['label']} ({r['kind']}): {r.get('visual', '')}" for i, r in enumerate(replace_refs))
        locs = "\n".join(f"- {l['name']}: {l['visual']}" for l in locations) or "(none)"
        sys_p = ("You plan a two-step image composition. STEP 1: an image model draws the whole scene WITHOUT knowing the named characters/objects, so write a complete scene prompt "
                 "that uses a generic STAND-IN for each referenced subject (e.g. 'a small red fox', 'a brass lantern') in the right pose, framing, lighting and setting, and "
                 "describes the location from its description if one is given. No names. STEP 2: Qwen Image Edit receives the step-1 picture as image 1 and the references as image 2 "
                 "(and image 3). For EACH reference write one short imperative sentence TEMPLATE that replaces its stand-in with the referenced subject, using the literal placeholder {img} for the "
                 "reference's image number (e.g. 'Replace the small fox in image 1 with the fox from {img}'). The app will fill in the numbers and add a sentence saying to keep everything "
                 "else (pose, composition, lighting, background, art style) unchanged. Answer in JSON with keys scene_prompt and swaps (a list of {label, template}).")
        user = (f"Shot: {shot.get('title')} — {shot.get('description')}\nOriginal keyframe prompt (uses names): {shot['keyframe_prompt']}\nArt direction: {art_direction or 'match the shot'}\n"
                f"References to swap in:\n{refs_txt}\nLocations (describe in the scene, do not swap):\n{locs}")
        schema = {"type": "object", "properties": {"scene_prompt": {"type": "string"}, "swaps": {"type": "array", "items": {"type": "object", "properties": {
            "label": {"type": "string"}, "template": {"type": "string"}}, "required": ["label", "template"]}}}, "required": ["scene_prompt", "swaps"]}
        try:
            m = await self.app.ollama.chat(cfg.planner_model, [{"role": "system", "content": sys_p}, {"role": "user", "content": user}], think=False, fmt=schema,
                                           options={"num_ctx": cfg.planner_ctx, "temperature": 0.3}, keep_alive=cfg.planner_keep_alive)
            j = json.loads(m["content"])
            swaps = {s_["label"]: s_["template"] for s_ in j.get("swaps", []) if "{img}" in s_.get("template", "")}
            for r in replace_refs:  # every reference needs a template, whatever the LLM returned
                swaps.setdefault(r["label"], "Replace the corresponding subject in image 1 with " + r["label"] + " from {img}")
            return {"scene_prompt": j["scene_prompt"].strip(), "swaps": swaps}
        except Exception as ex:
            self.app.log(f"replace planning failed ({ex}); using a generic plan", "warn")
            names = ", ".join(r["label"] for r in replace_refs)
            return {"scene_prompt": shot["keyframe_prompt"], "swaps": {r["label"]: "Replace the corresponding subject in image 1 with " + r["label"] + " from {img}" for r in replace_refs}}

    @staticmethod
    def _ideogram_example() -> str:
        from .config import ROOT
        f = ROOT / "prompts" / "ideogram4_example.json"
        return f.read_text() if f.exists() else ""

    @staticmethod
    def adapt_key(model_id: str, prompt: str) -> str:
        return model_id + ":" + hashlib.sha1(prompt.encode()).hexdigest()[:10]
