"""Model registry: scans the ComfyUI models folder (file HEADERS only, never the weights) and writes model_registry.json.

* safetensors: 8-byte length + JSON header (tensor names, shapes, optional __metadata__).  GGUF: key/value block + tensor infos.
* Architecture is classified from tensor-name signatures and dimensions; `base_confidence` says how sure we are.
* A LoRA is only eligible for a base model when its MODULE NAMES and INPUT DIMENSIONS match that model's tensors
  (fraction of LoRA modules that exist in the base) — file names are only a fallback and mark the entry low-confidence.
* Rescans diff against the previous registry so new files are announced.
"""
from __future__ import annotations

import json
import re
import struct
import time
from pathlib import Path

from .config import ROOT
from .model_kb import HELPERS, KB, STYLE_TOKENS, VIDEO_TOKENS, CATEGORIES

REGISTRY_PATH = ROOT / "model_registry.json"
SCAN_DIRS = ["diffusion_models", "unet", "checkpoints", "loras", "text_encoders", "vae", "ipadapter", "clip_vision", "model_patches",
             "upscale_models", "background_removal", "ultralytics", "geometry_estimation", "RMBG", "latent_upscale_models"]
IGNORE_DIRS = {".cache", "configs", "qwen-tts", "video", "audio_encoders", ".git"}
IGNORE_SUFFIX = (".lock", ".metadata", ".incomplete", ".py", ".json", ".txt", ".md", ".yaml")
WEIGHT_SUFFIX = (".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".bin")

# files each base family needs next to its diffusion model (stem, folder)
NEEDS = {
    "flux2_klein_9b": [("text_encoders", "qwen_3_8b_fp8mixed"), ("vae", "flux2-vae")],
    "flux2_dev": [("text_encoders", "mistral_3_small_flux2_bf16"), ("vae", "flux2-vae")],
    "flux1": [("text_encoders", "clip_l"), ("text_encoders", "t5xxl_fp16"), ("vae", "ae")],
    "z_image": [("text_encoders", "qwen_3_4b"), ("vae", "z_image_turbo_ae")],
    "krea2": [("text_encoders", "qwen3vl_4b_fp8_scaled"), ("vae", "qwen_image_vae")],
    "ideogram4": [("text_encoders", "qwen3vl_8b_fp8_scaled|qwen3vl_8b_nvfp4"), ("vae", "flux2-vae"), ("diffusion_models", "ideogram4_unconditional_fp8_scaled|ideogram4_unconditional_nvfp4_mixed")],
    "qwen_image": [("text_encoders", "qwen_2.5_vl_7b_fp8_scaled"), ("vae", "qwen_image_vae")],
}


# ====================================================================== header readers
def read_safetensors_header(path: Path) -> dict | None:
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n > 400_000_000:
                return None
            return json.loads(f.read(n))
    except Exception:
        return None


def read_gguf(path: Path) -> dict | None:
    """Minimal GGUF v2/v3 reader: metadata kv + tensor names/dims. Returns {'__metadata__': {...}, name: {'shape': [...]}}."""
    sizes = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            ver = struct.unpack("<I", f.read(4))[0]
            n_t, n_kv = struct.unpack("<QQ", f.read(16))

            def rstr():
                (ln,) = struct.unpack("<Q", f.read(8))
                return f.read(ln).decode("utf-8", "replace")

            def rval(t):
                if t in sizes:
                    fmt = "<" + sizes[t]
                    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
                if t == 8:
                    return rstr()
                if t == 9:
                    et, ln = struct.unpack("<IQ", f.read(12))
                    return [rval(et) for _ in range(min(ln, 100000))] if ln < 100000 else (f.seek(0, 2) or [])
                raise ValueError(f"gguf type {t}")

            md = {}
            for _ in range(n_kv):
                k = rstr()
                (t,) = struct.unpack("<I", f.read(4))
                md[k] = rval(t)
            out: dict = {"__metadata__": {k: str(v)[:80] for k, v in md.items() if not isinstance(v, list)}}
            for _ in range(n_t):
                name = rstr()
                (nd,) = struct.unpack("<I", f.read(4))
                dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
                f.read(4 + 8)  # type, offset
                out[name] = {"shape": dims[::-1]}
            return out
    except Exception:
        return None


# ====================================================================== classification helpers
def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


LORA_SUFFIX = re.compile(r"\.(lora_down|lora_up|lora_A|lora_B|lora_mid)(\.[A-Za-z0-9_]+)?\.weight$|\.alpha$|\.dora_scale$|\.diff(_b)?$|\.lora\.(down|up)\.weight$")
PREFIXES = ("lora_unet_", "diffusion_model.", "model.diffusion_model.", "transformer.", "base_model.model.", "unet.", "model.")


def lora_modules(h: dict) -> tuple[dict, bool, bool]:
    """-> ({normalized module: in_dim}, has_te1/te2 keys, has_te keys). Text-encoder modules are not counted."""
    mods: dict[str, int | None] = {}
    te1 = te = False
    for k, v in h.items():
        if k == "__metadata__":
            continue
        if k.startswith(("lora_te1_", "lora_te2_")):
            te1 = True
            continue
        if k.startswith(("lora_te_", "text_encoder", "lora_te")):
            te = True
            continue
        if not LORA_SUFFIX.search(k):
            continue
        m = LORA_SUFFIX.sub("", k)
        for p in PREFIXES:
            if m.startswith(p):
                m = m[len(p):]
                break
        in_dim = None
        if k.endswith(("lora_down.weight", "lora_A.weight")) and isinstance(v, dict) and len(v.get("shape", [])) >= 2:
            in_dim = v["shape"][1]
        n = norm(m)
        if n and (n not in mods or in_dim):
            mods[n] = in_dim
    return mods, te1, te


def base_modules(h: dict) -> dict[str, int | None]:
    out = {}
    for k, v in h.items():
        if k == "__metadata__" or not k.endswith(".weight"):
            continue
        shp = v.get("shape", []) if isinstance(v, dict) else []
        if len(shp) < 2:
            continue
        m = k[:-len(".weight")]
        for p in ("model.diffusion_model.", "diffusion_model."):
            if m.startswith(p):
                m = m[len(p):]
        out[norm(m)] = shp[1]
    return out


def classify_diffusion(h: dict, meta: dict, name: str, folder: str) -> tuple[str, str, str]:
    """-> (base, confidence, note) for a diffusion model / checkpoint from its tensor signatures."""
    keys = [k for k in h if k != "__metadata__"]
    blob = " ".join(keys[:3000])
    mt = str(meta.get("model_type", ""))
    arch = str(meta.get("modelspec.architecture", ""))
    if keys and all(k.startswith(("lora_", "lora.")) or ".lora_" in k for k in keys[:20]):
        return "lora", "high", "tensor names are LoRA modules"
    if "conditioner.embedders.1" in blob:
        return ("sdxl_refiner", "high", arch) if "refiner" in arch or "conditioner.embedders.1" not in blob.replace("embedders.0", "") else ("sdxl", "high", arch or "conditioner.embedders.1 present")
    if "conditioner.embedders.0.model.transformer" in blob and "embedders.1" not in blob:
        return "sdxl_refiner", "high", "single OpenCLIP-G embedder"
    if "cond_stage_model.transformer.text_model" in blob:
        return "sd15", "high", "cond_stage_model + LDM UNet keys (SD 1.x/2.x layout)"
    if "detector.backbone" in blob or "tracker.model" in blob:
        return "sam", "high", "segmentation model (SAM)"
    if "ideogram4" in mt or re.search(r"layers\.\d+\.adaln_modulation", blob):
        return "ideogram4", "high", mt or "layers.N.adaln_modulation"
    if re.search(r"blocks\.\d+\.attn\.gate", blob):
        return "krea2", "high", "blocks.N.attn.gate"
    if "cap_embedder" in blob and re.search(r"layers\.\d+\.adaLN_modulation", blob):
        return "z_image", "high", "cap_embedder + adaLN layers"
    if re.search(r"transformer_blocks\.\d+\.(img_mod|txt_mod|attn\.add_q_proj)", blob) and "single_transformer_blocks" not in blob and "double_blocks" not in blob:
        return "qwen_image", "high", "transformer_blocks with img/txt streams (Qwen-Image layout)"
    if "double_blocks" in blob and "single_blocks" in blob:
        shp = (h.get("img_in.weight") or h.get("model.diffusion_model.img_in.weight") or {}).get("shape")
        has_g = "guidance_in" in blob or "vector_in" in blob
        if has_g and shp and shp[0] == 3072:
            return "flux1", "high", "double/single blocks + guidance_in, hidden 3072"
        if shp and shp[0] == 4096:
            return "flux2_klein_9b", "high", "FLUX.2 layout, hidden 4096 (Klein 9B)"
        if shp and shp[0] == 6144:
            return "flux2_dev", "high", "FLUX.2 layout, hidden 6144"
        if shp and shp[0] == 3072:
            return "flux2_klein_4b", "medium", "FLUX.2 layout, hidden 3072 (Klein 4B?)"
        return "flux_unknown", "low", "double/single blocks, hidden unknown"
    if re.search(r"blocks\.\d+\.(cross_attn|self_attn)", blob):
        return "video_wan", "medium", "Wan-style blocks (video model)"
    if "audio" in blob and "transformer_blocks" in blob:
        return "video_ltx", "medium", "LTX-style audio+video blocks (video model)"
    if "depth" in name.lower():
        return "depth", "low", "name only"
    return "unknown", "low", f"no signature matched ({folder}/{name})"


LORA_FAMILIES = ["flux1", "flux2_klein_9b", "flux2_dev", "krea2", "qwen_image", "z_image", "ideogram4"]
META_BASE = [("flux2_klein_9b", r"klein.?9b"), ("flux2_klein_4b", r"klein.?4b"), ("flux2_dev", r"^flux2$|flux.?2.?dev"), ("flux1", r"flux1|flux\.1|flux_1|flux-1"),
             ("krea2", r"krea2"), ("sdxl", r"sdxl"), ("sd15", r"sd_v1|sd_1\.5|sd1\.5|^sd-v1")]


def classify_lora(h: dict, bases: dict[str, dict], name: str) -> dict:
    meta = h.get("__metadata__", {}) or {}
    mods, te1, te = lora_modules(h)
    keys = [k for k in h if k != "__metadata__"]
    low = name.lower()
    res = {"base": "unknown", "base_confidence": "low", "domain": "image", "compat": {}, "evidence": []}
    if any(t in low for t in VIDEO_TOKENS):
        res.update(domain="video", base="video", base_confidence="medium")
        res["evidence"].append("file name matches a video/text LoRA token")
        return res
    # metadata hint
    hint = None
    mb = str(meta.get("ss_base_model_version") or meta.get("modelspec.architecture") or "").lower()
    for fam, pat in META_BASE:
        if re.search(pat, mb):
            hint = fam
            break
    # module-name + dimension matching against the installed bases (works for native/kohya-dm naming)
    if mods:
        for fam, bm in bases.items():
            hit = [m for m in mods if m in bm]
            if not hit:
                continue
            frac = len(hit) / len(mods)
            dims_ok = sum(1 for m in hit if mods[m] is None or bm[m] is None or mods[m] == bm[m]) / len(hit)
            res["compat"][fam] = round(frac * dims_ok, 3)
    best = max(res["compat"].items(), key=lambda kv: kv[1], default=None)
    if best and best[1] >= 0.9:
        res.update(base=best[0], base_confidence="high")
        res["evidence"].append(f"{best[1]:.0%} of LoRA modules exist in {best[0]} with matching dimensions")
        return res
    blob = " ".join(keys[:6000])
    # other naming conventions -------------------------------------------------------------------------------
    if re.search(r"transformer_blocks\.\d+\.attn[12]\.to_[kqv]", blob) and "single_transformer_blocks" not in blob and re.search(r"diffusion_model\.", blob):
        res.update(domain="video", base="video", base_confidence="medium")
        res["evidence"].append("LTX-style 'transformer_blocks.N.attn1/attn2' naming (video LoRA)")
        return res
    hidden = next((h[k]["shape"][1] for k in keys if not k.startswith(("lora_te", "text_encoder")) and k.endswith(("lora_down.weight", "lora_A.weight", "down.weight"))
                  and re.search(r"to_q|to_k|qkv|wq|q_proj", k)), None)
    if "single_transformer_blocks" in blob or "lora_transformer_single_transformer_blocks" in blob or "lora_transformer_transformer_blocks" in blob and te1:
        fam = {3072: "flux1", 4096: "flux2_klein_9b", 6144: "flux2_dev"}.get(hidden, "unknown")
        res.update(base=fam, base_confidence="medium" if fam != "unknown" else "low")
        res["evidence"].append(f"diffusers-style Flux naming (single_transformer_blocks), hidden size {hidden}")
        if fam != "unknown":
            return res
    if "processor.proj_lora1" in blob or "processor.qkv_lora1" in blob:
        res.update(base="flux1", base_confidence="medium")
        res["evidence"].append("XLabs-style Flux LoRA (double_blocks.N.processor.qkv_lora1), 19 double blocks = Flux 1")
        return res
    # SD-family kohya UNet loras: cross-attention modules + text-encoder keys tell SDXL from SD1.5
    k0 = next((k for k in keys if "attn2_to_k" in k and k.endswith("lora_down.weight")), None)
    if te1 and k0:
        res.update(base="sdxl", base_confidence="high" if "sdxl" in mb else "medium")
        res["evidence"].append("lora_te1/te2 + attn2 cross-attention modules (SDXL has two text encoders)")
        return res
    if te and not te1:
        dim = h[k0]["shape"][1] if k0 else None
        res.update(base="sd15", base_confidence="high" if ("sd_v1" in mb or dim == 768) else "medium")
        res["evidence"].append("single text-encoder module set (SD 1.x layout)" + (", cross-attn in-dim 768" if dim == 768 else ""))
        return res
    if k0:
        d = h[k0]["shape"][1]
        res.update(base="sdxl" if d == 2048 else "sd15" if d == 768 else "unknown", base_confidence="medium")
        res["evidence"].append(f"attn2 to_k input dim {d}")
        if res["base"] != "unknown":
            return res
    if hint and hint != "unknown":
        res.update(base=hint, base_confidence="medium")
        res["evidence"].append(f"metadata says '{mb}'")
        return res
    # partial module match with a clear winner (names converted differently by the trainer)
    ranked = sorted(res["compat"].items(), key=lambda kv: -kv[1])
    if ranked and ranked[0][1] >= 0.5 and (len(ranked) == 1 or ranked[1][1] < 0.1):
        res.update(base=ranked[0][0], base_confidence="medium")
        res["evidence"].append(f"{ranked[0][1]:.0%} of LoRA modules match {ranked[0][0]} (rest renamed by the trainer)")
        return res
    if hidden:
        res["evidence"].append(f"attention input dim {hidden}")
    if ranked:
        res["evidence"].append(f"best module match {ranked[0][0]} {ranked[0][1]:.0%}")
    nm = [fam for fam, pat in META_BASE if re.search(pat, low)]
    if nm:
        res["evidence"].append(f"file name suggests {nm[0]} (unverified)")
    return res


def style_tags(name: str) -> list[str]:
    low = name.lower()
    return sorted({tag for tok, tag in STYLE_TOKENS.items() if tok in low})


# ====================================================================== scan
def _walk(models: Path):
    for d in SCAN_DIRS:
        base = models / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if any(part in IGNORE_DIRS for part in p.relative_to(models).parts):
                continue
            n = p.name
            if n.endswith(IGNORE_SUFFIX) or n.startswith("put_") or n.startswith("."):
                continue
            if p.suffix.lower() not in WEIGHT_SUFFIX:
                continue
            yield d, p


def scan(models_dir: str, previous: dict | None = None) -> tuple[dict, dict]:
    models = Path(models_dir)
    t0 = time.time()
    raw: list[tuple[str, Path, dict | None]] = []
    incomplete = list(models.rglob("*.incomplete"))
    for folder, p in _walk(models):
        h = read_gguf(p) if p.suffix.lower() == ".gguf" else read_safetensors_header(p) if p.suffix.lower() == ".safetensors" else None
        raw.append((folder, p, h))

    # reference modules of the installed base models (for LoRA verification)
    rep_files = {"flux1": "flux1-dev", "flux2_klein_9b": "flux-2-klein-9b-fp8", "flux2_dev": "flux2-dev-Q5_K_M", "krea2": "krea2_turbo_fp8_scaled",
                 "qwen_image": "qwen_image_edit_2511_fp8mixed", "z_image": "z_image_turbo_bf16", "ideogram4": "ideogram4_fp8_scaled"}
    bases: dict[str, dict] = {}
    for folder, p, h in raw:
        for fam, stem in rep_files.items():
            if p.stem == stem and h:
                bases[fam] = base_modules(h)

    entries: dict[str, dict] = {}
    flags: list[dict] = []
    for folder, p, h in raw:
        eid = p.stem if p.stem not in entries else f"{folder}__{p.stem}"
        st = p.stat()
        e: dict = {"id": eid, "path": str(p.relative_to(models)), "folder": folder, "size_gb": round(st.st_size / 1e9, 2), "mtime": int(st.st_mtime),
                   "kind": "unknown", "base": "unknown", "base_confidence": "low", "notes": [], "tensors": len([k for k in (h or {}) if k != "__metadata__"])}
        meta = (h or {}).get("__metadata__", {}) if h else {}
        if st.st_size == 0:
            e.update(kind="broken", base="none", base_confidence="high", notes=["empty file (0 bytes) — probably a failed download; ignored"])
            flags.append({"id": eid, "severity": "warn", "msg": f"{p.relative_to(models)} is an empty (0-byte) file — likely a failed download; excluded from the registry's usable models"})
            entries[eid] = e
            continue
        if h is None and p.suffix.lower() in (".pt", ".pth", ".ckpt", ".bin"):
            e["notes"].append("non-safetensors file: header not inspected")
        if folder == "loras" or (h and e["tensors"] and eid not in KB and eid not in HELPERS and classify_diffusion(h, meta, p.stem, folder)[0] == "lora"):
            c = classify_lora(h or {}, bases, p.stem)
            e.update(kind="lora", base=c["base"], base_confidence=c["base_confidence"], domain=c["domain"], compat=c["compat"], style_tags=style_tags(p.stem),
                     evidence=c["evidence"])
            if folder != "loras":
                flags.append({"id": eid, "severity": "info", "msg": f"{p.relative_to(models)} is a LoRA ({e['size_gb']*1000:.0f} MB, base {c['base']}) but sits in {folder}/ — registered as a LoRA"})
        elif eid in KB:
            kb = KB[eid]
            cls = classify_diffusion(h, meta, p.stem, folder) if h else (kb["base"], "medium", "GGUF/KB")
            e.update(kind="t2i" if "t2i" in kb["kind"] else "edit", kinds=kb["kind"], base=kb["base"], base_confidence=cls[1] if cls[0] == kb["base"] else "medium",
                     name=kb["name"], family=kb["family"], requires=kb["requires"], defaults=kb["defaults"], prompt_style=kb["prompt_style"],
                     capabilities=kb["capabilities"], strengths=kb["strengths"], strengths_source="prior", speed_prior=kb["speed_prior"],
                     vram_gb=kb["vram_prior"], license_note=kb["license_note"], workflows=kb["workflows"], distilled=kb.get("distilled"),
                     low_priority=kb.get("low_priority", False), measured={}, speed_s_per_image=None)
            if cls[0] != kb["base"] and h:
                e["base_confidence"] = "low"
                e["notes"].append(f"header looks like '{cls[0]}' ({cls[2]}) but the knowledge base expects '{kb['base']}' — verify")
                flags.append({"id": eid, "severity": "warn", "msg": f"{eid}: header says {cls[0]}, expected {kb['base']}"})
            else:
                e["notes"].append(f"header: {cls[2]}")
            for k in ("variant_of", "superseded_by"):
                if kb.get(k):
                    e[k] = kb[k]
        elif eid in HELPERS:
            kind, desc = HELPERS[eid]
            e.update(kind=kind, base="helper", base_confidence="high", name=desc)
            if h is not None:
                cls = classify_diffusion(h, meta, p.stem, folder)
                e["notes"].append(f"header: {cls[0]} ({cls[2]})")
                if eid == "sam3.1_multiplex_fp16":
                    flags.append({"id": eid, "severity": "info", "msg": "checkpoints/sam3.1_multiplex_fp16 is a segmentation model (SAM), not an image generator — registered as a helper"})
        elif folder in ("text_encoders", "vae"):
            e.update(kind="encoder" if folder == "text_encoders" else "vae", base="support", base_confidence="medium")
        else:
            cls = classify_diffusion(h, meta, p.stem, folder) if h else ("unknown", "low", "no header")
            e.update(base=cls[0], base_confidence=cls[1], kind="video" if cls[0].startswith("video") else "other")
            e["notes"].append(f"header: {cls[2]}")
        entries[eid] = e

    # ---- verification flags ("verify first")
    for eid, e in entries.items():
        if e["kind"] == "lora" and e.get("domain") == "image" and e["base"] == "unknown":
            flags.append({"id": eid, "severity": "warn", "msg": f"LoRA {eid}: base could not be determined from its header ({'; '.join(e.get('evidence', []))}) — never attached automatically; run verify to test-load it"})
        if e["kind"] == "lora" and e["base_confidence"] == "medium" and e.get("domain") == "image":
            flags.append({"id": eid, "severity": "info", "msg": f"LoRA {eid}: base '{e['base']}' inferred from {'; '.join(e.get('evidence', []))} (medium confidence) — test-load before trusting"})
        if e["kind"] == "lora" and e["base"] == "flux2_klein_4b":
            flags.append({"id": eid, "severity": "info", "msg": f"{eid} targets Klein 4B; only the 9B Klein models are installed, so it is NOT eligible"})
    for fam in ("flux2_klein_9b",):
        pass
    for eid, e in entries.items():
        if e["folder"] == "latent_upscale_models":
            if re.search(r"qwen|gemma|t5|mistral|clip", eid.lower()):  # an LLM/text encoder (not an upscaler) sitting in the wrong folder
                flags.append({"id": eid, "severity": "warn", "msg": (
                    f"latent_upscale_models/{eid} ({e['size_gb']} GB) is a text encoder in the wrong folder. ComfyUI's CLIPLoader cannot see it there, so the Ideogram 4 template "
                    f"(which names qwen3vl_8b_fp8_scaled) cannot load it. The app uses text_encoders/qwen3vl_8b_nvfp4 instead, which works — move or symlink this file into "
                    f"text_encoders/ if you want the fp8 version")})
                e.update(kind="encoder", base="support")
            else:
                e.update(kind="helper", base="helper", name="latent upscaler (video)", base_confidence="high")
    if not any(e.get("base") == "qwen_image" and "t2i" in e.get("kinds", []) for e in entries.values()):
        flags.append({"id": "qwen_image", "severity": "info", "msg": "No base Qwen-Image text-to-image model is installed (only the Edit models); Qwen-Image-Lightning-4steps in loras/ has nothing to attach to. "
                                                                 "The edit models are used for edits/reference work only."})
    flags.append({"id": "ideogram4_unconditional", "severity": "info", "msg": "The ideogram4 'unconditional' files are the negative branch of Ideogram 4's DualModelGuider in the ComfyUI template; "
                                                                           "they are wired in as companions (never selected on their own)."})
    if incomplete:
        flags.append({"id": "incomplete", "severity": "info", "msg": f"{len(incomplete)} partial download(s) ignored: " + ", ".join(p.name for p in incomplete[:4])})
    # readiness of each generator: are its supporting files present?
    have = {(e["folder"], e["id"]) for e in entries.values()}
    for e in entries.values():
        if e.get("kind") in ("t2i", "edit"):
            miss = [f"{f}/{s}" for f, s in NEEDS.get(e["base"], []) if not any((f, alt) in have for alt in s.split("|"))]
            e["ready"], e["missing"] = not miss, miss
            if miss:
                flags.append({"id": e["id"], "severity": "warn", "msg": f"{e['id']} is missing supporting files: {', '.join(miss)}"})
    # compatible LoRAs per generator (>=0.9 verified match, or high/medium inferred base)
    for e in entries.values():
        if e.get("kind") in ("t2i", "edit"):
            e["loras"] = sorted(l["id"] for l in entries.values() if l["kind"] == "lora" and l.get("domain") == "image" and
                                l["base"] == e["base"] and l["base_confidence"] in ("high", "medium"))

    # ---- carry over measurements from the previous scan
    if previous:
        for eid, e in entries.items():
            old = previous.get("models", {}).get(eid)
            if old:
                for k in ("measured", "speed_s_per_image", "vram_gb_measured", "user_preference", "weak_spots", "verified", "verify"):
                    if k in old:
                        e[k] = old[k]
                if old.get("verified") and e.get("kind") == "lora":
                    e["base"], e["base_confidence"] = old["base"], "high"
                if old.get("strengths_source") == "measured" and "strengths" in old:
                    e["strengths"], e["strengths_source"] = old["strengths"], "measured"

    for eid, e in entries.items():
        v = e.get("verify") or {}
        if e["kind"] == "lora" and v.get("status") == "no effect":
            flags.append({"id": eid, "severity": "warn", "msg": f"LoRA {eid}: test-load on {v.get('model')} changed nothing (difference {v.get('diff')}) — ComfyUI does not apply it "
                                                             f"(XLabs-style Flux LoRA?). Not usable; excluded from automatic selection"})
        elif e["kind"] == "lora" and v.get("status") == "error":
            flags.append({"id": eid, "severity": "info", "msg": f"LoRA {eid}: test-load failed ({v.get('why', '')[:90]}) — stays unverified and is never attached automatically"})
    # a LoRA that passed the test-load is no longer doubtful: drop its earlier "unknown / inferred base" flags
    flags[:] = [f for f in flags if not (entries.get(f["id"], {}).get("verified") and f["msg"].startswith("LoRA") and "base" in f["msg"] and "test-load" not in f["msg"].split("—")[0])]
    reg = {"scanned": int(t0), "models_dir": str(models), "seconds": round(time.time() - t0, 1), "models": entries,
           "flags": flags, "counts": {}}
    for e in entries.values():
        reg["counts"][e["kind"]] = reg["counts"].get(e["kind"], 0) + 1
    report = diff_report(previous, reg)
    return reg, report


def diff_report(old: dict | None, new: dict) -> dict:
    rep = {"new": [], "removed": [], "changed": []}
    if not old:
        rep["first_scan"] = True
        return rep
    om, nm = old.get("models", {}), new["models"]
    rep["new"] = sorted(set(nm) - set(om))
    rep["removed"] = sorted(set(om) - set(nm))
    rep["changed"] = sorted(i for i in set(nm) & set(om) if (nm[i]["size_gb"], nm[i]["mtime"]) != (om[i]["size_gb"], om[i]["mtime"]))
    return rep


def load_registry() -> dict | None:
    try:
        return json.loads(REGISTRY_PATH.read_text())
    except Exception:
        return None


def save_registry(reg: dict) -> None:
    REGISTRY_PATH.write_text(json.dumps(reg, indent=1))


def rescan(models_dir: str) -> tuple[dict, dict]:
    """Scan and save. If the folder is unavailable (drive not mounted, dangling symlink) or the scan finds far fewer models than before,
    keep the previous registry untouched — a missing drive must never wipe measured scores and LoRA verifications."""
    prev = load_registry()
    root = Path(models_dir)
    usable = root.exists() and any((root / d).exists() for d in ("diffusion_models", "checkpoints", "loras"))
    if not usable and prev:
        return prev, {"unavailable": True, "new": [], "removed": [], "changed": [], "why": f"{models_dir} is not available (drive not mounted?)"}
    reg, rep = scan(models_dir, prev)
    if prev and len(reg["models"]) < 0.5 * len(prev["models"]):
        rep = {**rep, "unavailable": True, "why": f"scan found only {len(reg['models'])} of {len(prev['models'])} known files; keeping the previous registry"}
        return prev, rep
    save_registry(reg)
    return reg, rep


def categories_without_scores(reg: dict) -> list[str]:
    """Style categories for which no model has bake-off scores yet."""
    have = set()
    for e in reg["models"].values():
        have |= set((e.get("measured") or {}).keys())
    return [c for c in CATEGORIES if c not in have]


def summary_report(reg: dict, rep: dict) -> str:
    if rep.get("unavailable"):
        return "⚠ Models folder unavailable — " + rep.get("why", "") + ". Using the last known registry (nothing was overwritten)."
    gens = [e for e in reg["models"].values() if e.get("kind") in ("t2i", "edit")]
    loras = [e for e in reg["models"].values() if e["kind"] == "lora" and e.get("domain") == "image"]
    ok = [l for l in loras if l["base"] != "unknown" and l["base_confidence"] in ("high", "medium")]
    lines = [f"Registered {len(gens)} image generators ({sum(1 for g in gens if g.get('ready'))} ready), {len(loras)} image LoRAs "
             f"({len(ok)} with a verified/inferred base, {len(loras)-len(ok)} unknown), {sum(1 for e in reg['models'].values() if e['kind'] in ('helper','controller','upscaler'))} helpers.",
             f"Flagged: {sum(1 for f in reg['flags'] if f['severity']=='warn')} warnings, {sum(1 for f in reg['flags'] if f['severity']=='info')} notes.",
             "Categories with no bake-off scores yet: " + (", ".join(categories_without_scores(reg)) or "none")]
    if rep.get("new"):
        lines.append("NEW since last scan: " + ", ".join(rep["new"][:12]) + " — a bake-off is recommended.")
    if rep.get("removed"):
        lines.append("Removed since last scan: " + ", ".join(rep["removed"][:12]))
    return "\n".join(lines)


# ====================================================================== feedback: critic results + user picks
def record_outcome(model_id: str, category: str, passed: bool, defect_items: list[str], secs: float | None = None) -> None:
    """Fold one critic verdict into the model's `measured` scores (read first by the router) and weak-spot counters."""
    reg = load_registry()
    if not reg or model_id not in reg["models"]:
        return
    e = reg["models"][model_id]
    m = e.setdefault("measured", {}).setdefault(category, {"n": 0, "pass": 0, "critical": 0, "secs": 0.0, "source": "pipeline"})
    m["n"] += 1
    m["pass"] += 1 if passed else 0
    m["critical"] += 0 if passed else len(defect_items) or 1
    if secs:
        m["secs"] = round((m.get("secs", 0.0) * (m["n"] - 1) + secs) / m["n"], 1)
        e["speed_s_per_image"] = round(((e.get("speed_s_per_image") or secs) * 0.7 + secs * 0.3), 1)
    if not passed:
        ws = e.setdefault("weak_spots", {})
        for it in defect_items or ["unspecified"]:
            key = f"{category}:{re.sub(r'[^a-z]+', '_', it.lower()).strip('_')[:24]}"
            ws[key] = ws.get(key, 0) + 1
    save_registry(reg)


def set_preference(model_id: str, category: str, preferred: bool = True) -> None:
    reg = load_registry()
    if reg and model_id in reg["models"]:
        up = reg["models"][model_id].setdefault("user_preference", {})
        if preferred:
            for e in reg["models"].values():  # a user pick for a category replaces earlier ones
                (e.get("user_preference") or {}).pop(category, None)
            up[category] = True
        else:
            up.pop(category, None)
        save_registry(reg)
