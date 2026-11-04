"""How was this picture made? Many generated images carry their recipe inside the file:

  ComfyUI            PNG text chunks `prompt` (the graph that ran) and `workflow` (the editor's copy): the model, LoRAs, positive / negative text, sampler settings, size and anything else in the graph
  A1111 / Forge / SD.Next    PNG `parameters`, or a JPEG / WebP EXIF UserComment: "prompt / Negative prompt: ... / Steps: 20, Sampler: ..., CFG scale: ..., Model: ..."
  InvokeAI           PNG `invokeai_metadata` / `sd-metadata` (JSON)
  anything else      a PNG `Comment` / `Description` text is passed on as it is (another tool's notes)

`read(path)` returns a small normalised dict (or None when the file carries nothing of the kind) that Qwen can read and the app can match against the models and LoRAs installed here.
The data exists only while the file has not been re-saved, screenshotted or uploaded to a site that strips it."""
from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image

MAX_TEXT = 4000
LORA_TAG = re.compile(r"<lora:([^:>]+)(?::([\d.]+))?[^>]*>", re.I)
TEXT_KEYS = ("text", "prompt", "text_g", "string", "value", "positive_prompt", "caption")
EXTRA_KINDS = (("controlnet", "ControlNet"), ("ipadapter", "IP-Adapter"), ("upscale", "an upscaler"), ("inpaint", "inpainting"), ("detailer", "a detailer"), ("faceswap", "face swap"), ("reactor", "face swap"),
               ("refiner", "a refiner"), ("referencelatent", "reference images (edit)"), ("loadimage", "an input image (img2img / edit)"), ("vaeencode", "an input image (img2img / edit)"))


def _stem(name: str) -> str:
    return re.sub(r"\.(safetensors|ckpt|pt|pth|gguf|bin)$", "", str(name).replace("\\", "/").rsplit("/", 1)[-1], flags=re.I)


def _clip(t: str, n: int = MAX_TEXT) -> str:
    t = (t or "").strip()
    return t if len(t) <= n else t[:n] + "…"


# ---------------------------------------------------------------------- ComfyUI
def _resolve(g: dict, v, depth: int = 0):
    """A value in a graph: a literal, or a link [node id, slot] to a node that holds it (a primitive / string node)."""
    if isinstance(v, list) and len(v) == 2 and str(v[0]) in g and depth < 6:
        node = g[str(v[0])]
        ins = node.get("inputs", {})
        for k in TEXT_KEYS:
            if k in ins and not (isinstance(ins[k], list) and str(ins[k][0]) == str(v[0])):
                return _resolve(g, ins[k], depth + 1)
        return None
    return v


def _text_of(g: dict, ref, depth: int = 0) -> str:
    """Follow a conditioning link back to the text that produced it (through guidance, combine, reference nodes...)."""
    if depth > 12 or not (isinstance(ref, list) and str(ref[0]) in g):
        return ""
    node = g[str(ref[0])]
    ins = node.get("inputs", {})
    for k in ("text", "prompt", "text_g", "positive_prompt"):
        if k in ins:
            t = _resolve(g, ins[k])
            if isinstance(t, str) and t.strip():
                t2 = _resolve(g, ins.get("text_l")) if "text_l" in ins else ""
                return t.strip() + (", " + t2.strip() if isinstance(t2, str) and t2.strip() and t2.strip() != t.strip() else "")
    out = []
    for k, v in ins.items():
        if isinstance(v, list) and (k.startswith("conditioning") or k in ("positive", "negative", "cond", "conditioning")):
            t = _text_of(g, v, depth + 1)
            if t and t not in out:
                out.append(t)
    return " ".join(out)


def _comfy_graph(g: dict) -> dict:
    out: dict = {"tool": "ComfyUI", "positive": "", "negative": "", "model": None, "loras": [], "sampler": {}, "size": None, "vae": None, "clip": [], "extra": []}
    kinds = set()
    pos = neg = None
    for nid, n in g.items():
        ct, ins = str(n.get("class_type", "")), n.get("inputs", {})
        low = ct.lower()
        for key, label in EXTRA_KINDS:
            if key in low:
                kinds.add(label)
        for key, label in (("control_net_name", "ControlNet"), ("ipadapter_file", "IP-Adapter")):
            if key in ins:
                kinds.add(f"{label}: {_stem(_resolve(g, ins[key]) or '')}")
        # models
        for k in ("ckpt_name", "unet_name", "diffusion_model_name", "model_path"):
            v = _resolve(g, ins.get(k)) if k in ins else None
            if isinstance(v, str) and v and out["model"] is None and "lora" not in low:
                out["model"] = _stem(v)
        v = _resolve(g, ins.get("vae_name")) if "vae_name" in ins else None
        if isinstance(v, str) and v and not out["vae"]:
            out["vae"] = _stem(v)
        v = _resolve(g, ins.get("clip_name")) if "clip_name" in ins else None
        if isinstance(v, str) and v:
            out["clip"].append(_stem(v))
        for k in ("clip_name1", "clip_name2"):
            v = _resolve(g, ins.get(k)) if k in ins else None
            if isinstance(v, str) and v:
                out["clip"].append(_stem(v))
        # LoRAs: the standard loaders, and "power" loaders that keep a dict per LoRA
        if "lora_name" in ins:
            nm = _resolve(g, ins["lora_name"])
            st = _resolve(g, ins.get("strength_model", ins.get("strength", 1.0)))
            if isinstance(nm, str) and nm and nm.lower() != "none":
                out["loras"].append({"name": _stem(nm), "strength": st if isinstance(st, (int, float)) else 1.0})
        for k, v in ins.items():
            if isinstance(v, dict) and k.lower().startswith("lora") and v.get("lora") and v.get("on", True):
                out["loras"].append({"name": _stem(v["lora"]), "strength": v.get("strength", 1.0)})
        # sampler settings (the first sampler found; later ones are usually refiners / upscale passes)
        if not out["sampler"] and any(k in ins for k in ("steps", "sampler_name", "cfg")):
            s = {}
            for k in ("seed", "noise_seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"):
                v = _resolve(g, ins.get(k)) if k in ins else None
                if v is not None and not isinstance(v, list):
                    s["seed" if k == "noise_seed" else k] = v
            out["sampler"] = s
        for k in ("sampler_name",):
            if k in ins and "sampler_name" not in out["sampler"] and isinstance(ins[k], str):
                out["sampler"]["sampler_name"] = ins[k]
        if "guidance" in ins and isinstance(ins["guidance"], (int, float)):
            out["sampler"].setdefault("guidance", ins["guidance"])
        if "scheduler" in ins and isinstance(ins["scheduler"], str):
            out["sampler"].setdefault("scheduler", ins["scheduler"])
        if "steps" in ins and not isinstance(ins["steps"], list):
            out["sampler"].setdefault("steps", ins["steps"])
        if out["size"] is None and "width" in ins and "height" in ins and "latent" in low:
            w, h = _resolve(g, ins["width"]), _resolve(g, ins["height"])
            if isinstance(w, int) and isinstance(h, int):
                out["size"] = [w, h]
        if "positive" in ins and "negative" in ins and pos is None:
            pos, neg = ins["positive"], ins["negative"]
    if pos is None:                                          # guider-based graphs: the sampler points at a guider that holds the conditioning
        for nid, n in g.items():
            ins = n.get("inputs", {})
            if "guider" in ins and isinstance(ins["guider"], list) and str(ins["guider"][0]) in g:
                gi = g[str(ins["guider"][0])].get("inputs", {})
                pos, neg = gi.get("positive", gi.get("conditioning")), gi.get("negative")
                break
    if pos is not None:
        out["positive"] = _text_of(g, pos)
        out["negative"] = _text_of(g, neg) if neg is not None else ""
    if not out["positive"]:                                  # last resort: the longest text encode is the prompt
        texts = [(_resolve(g, n.get("inputs", {}).get("text")) or "") for n in g.values() if "textencode" in str(n.get("class_type", "")).lower()]
        texts = [t for t in texts if isinstance(t, str) and t.strip()]
        if texts:
            out["positive"] = max(texts, key=len)
    seen = set()
    out["loras"] = [l for l in out["loras"] if not (l["name"] in seen or seen.add(l["name"]))]
    out["clip"] = list(dict.fromkeys(out["clip"]))
    out["extra"] = sorted(kinds)
    return out


def _from_workflow(wf: dict) -> dict | None:
    """Only the editor's copy is present (no `prompt`): read what its widgets say."""
    nodes = wf.get("nodes") if isinstance(wf, dict) else None
    if not nodes:
        return None
    g = {}
    for n in nodes:
        t, w = n.get("type", ""), n.get("widgets_values") or []
        ins: dict = {}
        if t == "CLIPTextEncode" and w:
            ins["text"] = w[0]
        elif t in ("CheckpointLoaderSimple",) and w:
            ins["ckpt_name"] = w[0]
        elif t in ("UNETLoader", "UnetLoaderGGUF") and w:
            ins["unet_name"] = w[0]
        elif t in ("LoraLoader", "LoraLoaderModelOnly") and w:
            ins["lora_name"], ins["strength_model"] = w[0], (w[1] if len(w) > 1 else 1.0)
        elif t == "KSampler" and len(w) >= 6:
            ins.update(seed=w[0], steps=w[2], cfg=w[3], sampler_name=w[4], scheduler=w[5])
        g[str(n.get("id"))] = {"class_type": t, "inputs": ins}
    return _comfy_graph(g) if g else None


# ---------------------------------------------------------------------- A1111 / Forge style text
def _a1111(text: str) -> dict | None:
    if not text or ("Steps:" not in text and "Negative prompt:" not in text):
        return None
    lines = text.strip().split("\n")
    settings = lines[-1] if re.search(r"\bSteps:\s*\d+", lines[-1]) else ""
    body = "\n".join(lines[:-1] if settings else lines)
    pos, _, neg = body.partition("Negative prompt:")
    kv = dict((m.group(1).strip(), m.group(2).strip()) for m in re.finditer(r"([A-Za-z][A-Za-z0-9 ]*?):\s*([^,]+(?:\([^)]*\))?[^,]*)", settings)) if settings else {}
    size = re.match(r"(\d+)x(\d+)", kv.get("Size", ""))
    loras = [{"name": m.group(1), "strength": float(m.group(2) or 1)} for m in LORA_TAG.finditer(pos)]
    return {"tool": "A1111-style (A1111 / Forge / SD.Next)", "positive": LORA_TAG.sub("", pos).strip(), "negative": neg.strip(), "model": _stem(kv["Model"]) if kv.get("Model") else None, "loras": loras,
            "sampler": {k: kv[k] for k in ("Steps", "Sampler", "Schedule type", "CFG scale", "Seed", "Denoising strength") if k in kv}, "size": [int(size.group(1)), int(size.group(2))] if size else None,
            "vae": kv.get("VAE"), "clip": [], "extra": [x for x in ("Hires upscale", "ControlNet 0", "ADetailer model") if x in kv or any(x in k for k in kv)]}


def _invoke(d: dict) -> dict | None:
    if not isinstance(d, dict) or not (d.get("positive_prompt") or d.get("model") or d.get("prompt")):
        return None
    m = d.get("model") if isinstance(d.get("model"), dict) else {"name": d.get("model")}
    return {"tool": "InvokeAI", "positive": str(d.get("positive_prompt") or d.get("prompt") or ""), "negative": str(d.get("negative_prompt") or ""), "model": _stem(m.get("name") or m.get("model_name") or "") or None,
            "loras": [{"name": _stem((l.get("lora") or l).get("model_name", l.get("name", ""))), "strength": l.get("weight", 1.0)} for l in d.get("loras", []) if isinstance(l, dict)],
            "sampler": {k: d[k] for k in ("steps", "cfg_scale", "scheduler", "seed") if k in d}, "size": [d["width"], d["height"]] if d.get("width") and d.get("height") else None, "vae": None, "clip": [], "extra": []}


# ---------------------------------------------------------------------- entry point
def read(path: str | Path) -> dict | None:
    try:
        im = Image.open(path)
        info = dict(im.info or {})
        exif_text = ""
        try:
            ex = im.getexif()
            uc = ex.get_ifd(0x8769).get(0x9286) if hasattr(ex, "get_ifd") else None
            if isinstance(uc, bytes):
                uc = uc[8:].decode("utf-16-le", "ignore") if uc[:8].startswith(b"UNICODE") else uc.decode("utf-8", "ignore")
            exif_text = uc or ""
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        return None
    meta = None
    if isinstance(info.get("prompt"), str):
        try:
            g = json.loads(info["prompt"])
            if isinstance(g, dict) and any(isinstance(v, dict) and "class_type" in v for v in g.values()):
                meta = _comfy_graph(g)
        except Exception:  # noqa: BLE001
            pass
    if meta is None and isinstance(info.get("workflow"), str):
        try:
            meta = _from_workflow(json.loads(info["workflow"]))
        except Exception:  # noqa: BLE001
            pass
    if meta is None:
        meta = _a1111(info.get("parameters") or exif_text or "")
    if meta is None:
        for k in ("invokeai_metadata", "sd-metadata"):
            if isinstance(info.get(k), str):
                try:
                    meta = _invoke(json.loads(info[k]))
                except Exception:  # noqa: BLE001
                    meta = None
                if meta:
                    break
    notes = [str(info[k]) for k in ("Comment", "Description", "Software") if isinstance(info.get(k), str) and info[k].strip()]
    if meta is None and not notes:
        return None
    meta = meta or {"tool": None, "positive": "", "negative": "", "model": None, "loras": [], "sampler": {}, "size": None, "vae": None, "clip": [], "extra": []}
    meta["positive"], meta["negative"] = _clip(meta["positive"]), _clip(meta["negative"])
    meta["notes"] = [_clip(n, 1500) for n in notes]
    if not meta["size"]:
        meta["size"] = list(im.size)
    return meta


def summary(meta: dict | None, max_chars: int = 1200) -> str:
    """The recipe as text for Qwen."""
    if not meta:
        return ""
    bits = []
    if meta.get("tool"):
        bits.append(f"made with {meta['tool']}")
    if meta.get("model"):
        bits.append(f"model: {meta['model']}")
    if meta.get("loras"):
        bits.append("LoRAs: " + ", ".join(f"{l['name']} ({l['strength']})" for l in meta["loras"]))
    s = meta.get("sampler") or {}
    if s:
        bits.append("settings: " + ", ".join(f"{k} {v}" for k, v in s.items() if k.lower() not in ("seed",)))
    if meta.get("extra"):
        bits.append("also used: " + ", ".join(meta["extra"]))
    if meta.get("positive"):
        bits.append(f"prompt: \"{_clip(meta['positive'], 700)}\"")
    if meta.get("negative"):
        bits.append(f"negative prompt: \"{_clip(meta['negative'], 300)}\"")
    for n in meta.get("notes") or []:
        bits.append(f"embedded note: {_clip(n, 400)}")
    return _clip("; ".join(bits), max_chars)


# ---------------------------------------------------------------------- what of it is installed here
def match_installed(meta: dict | None, registry_models: dict) -> dict:
    """Which of the picture's model and LoRAs exist in the registry of installed models. {'model_id': id|None, 'loras': [{id,name,strength,base}], 'missing': [names]}"""
    out: dict = {"model_id": None, "model_base": None, "loras": [], "missing": []}
    if not meta:
        return out
    by_stem: dict[str, dict] = {}
    for e in registry_models.values():
        for key in (e.get("id"), _stem(e.get("path") or "")):
            if key:
                by_stem.setdefault(str(key).lower(), e)
    m = (meta.get("model") or "")
    e = by_stem.get(m.lower()) if m else None
    if e and e.get("kind") in ("t2i", "edit") and e.get("ready"):
        out["model_id"], out["model_base"] = e["id"], e.get("base")
    elif m:
        out["missing"].append(m)
    for l in meta.get("loras") or []:
        le = by_stem.get(str(l["name"]).lower())
        if le and le.get("kind") == "lora":
            out["loras"].append({"id": le["id"], "name": _stem(le.get("path") or le["id"]) + ".safetensors" if not str(le.get("path", "")).endswith(".safetensors") else Path(le["path"]).name,
                                 "strength": l["strength"], "base": le.get("base")})
        else:
            out["missing"].append(str(l["name"]))
    return out


def of_asset(p, a: dict) -> dict | None:
    """The recipe of an uploaded picture: kept on the asset when it was uploaded; read now (and kept) for pictures uploaded before this existed."""
    if "meta" not in a:
        try:
            a["meta"] = read(p.abs(a["path"])) if a.get("kind") == "image" else None
        except Exception:  # noqa: BLE001
            a["meta"] = None
    return a.get("meta") or None
