"""Test-load verification of LoRAs: render the same seed with and without the LoRA on its suspected base model.
If the pictures differ measurably the LoRA's keys matched the model (it is loaded and does something) -> verified.
Headers can only suggest a base for diffusers-style / re-named LoRAs; this settles it empirically."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageChops, ImageStat

from . import registry as reg_mod
from .router import lora_name

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

NAME_HINT = {"krea2": "krea2", "klein": "flux2_klein_9b", "flux2": "flux2_dev", "flux": "flux1", "sdxl": "sdxl", "zib": "z_image", "z_image": "z_image"}
DIFF_THRESHOLD = 1.5  # mean absolute difference (0-255) between with/without images


def _suspects(l: dict) -> list[str]:
    if l.get("base") not in ("unknown", None) and not l["base"].startswith("video"):
        return [l["base"]]
    low = l["id"].lower()
    s = [fam for tok, fam in NAME_HINT.items() if tok in low]
    return s or []


async def _render(app: "App", wf, vals: dict, dest: Path) -> Path:
    from .comfy import Comfy
    pid = await app.comfy.queue(wf.fill(vals))
    h = await app.comfy.wait(pid)
    await app.comfy.download(Comfy.pick_output(h, wf.meta["output"]), dest)
    return dest


async def verify_loras(app: "App", ids: list[str] | None = None, progress=lambda m: None) -> dict:
    r = reg_mod.load_registry()
    out = {}
    work = Path(app.cfg.projects_dir).parent / "critic_tests" / "results" / "lora_verify"
    work.mkdir(parents=True, exist_ok=True)
    todo = [l for l in r["models"].values() if l["kind"] == "lora" and l.get("domain") == "image" and
            ((ids and l["id"] in ids) or (not ids and (l["base_confidence"] != "high" or l["base"] == "unknown")))]
    for l in todo:
        fams = _suspects(l)
        if not fams:
            out[l["id"]] = {"status": "skipped", "why": "no suspected base"}
            continue
        for fam in fams:
            gen = next((e for e in r["models"].values() if e.get("kind") == "t2i" and e["base"] == fam and not e.get("variant_of") and e.get("ready")), None)
            if not gen:
                out[l["id"]] = {"status": "skipped", "why": f"no installed t2i model for base {fam}"}
                continue
            wf = app.workflows.items.get(gen["workflows"]["t2i"])
            if not wf or wf.problems or not wf.meta.get("lora"):
                out[l["id"]] = {"status": "skipped", "why": f"no usable workflow for {gen['id']}"}
                continue
            base_vals = {"prompt": "a portrait of a person standing in a room, detailed, studio lighting", "width": 512, "height": 512, "seed": 1234,
                         "steps": min(int(gen["defaults"].get("steps", 8)), 12)}
            if wf.meta.get("model_param") == "ckpt":
                base_vals["ckpt"] = gen["path"].split("/", 1)[1]
            try:
                progress(f"verifying {l['id']} on {gen['id']}")
                a = await _render(app, wf, base_vals, work / f"{gen['id']}_base.png")
                b = await _render(app, wf, {**base_vals, "loras": [{"name": lora_name(l), "strength": 1.0}]}, work / f"{l['id'][:40]}_on_{gen['id']}.png")
                diff = sum(ImageStat.Stat(ImageChops.difference(Image.open(a).convert("RGB"), Image.open(b).convert("RGB"))).mean) / 3
                ok = diff >= DIFF_THRESHOLD
                out[l["id"]] = {"status": "verified" if ok else "no effect", "base": fam, "model": gen["id"], "diff": round(diff, 2)}
                if ok:
                    break
            except Exception as e:
                out[l["id"]] = {"status": "error", "why": str(e)[:200]}
    # persist
    r = reg_mod.load_registry()
    for lid, v in out.items():
        e = r["models"].get(lid)
        if e:
            e["verify"] = v
            if v["status"] == "verified":
                e["verified"], e["base"], e["base_confidence"] = True, v["base"], "high"
                e.setdefault("evidence", []).append(f"test-load: output differs by {v['diff']} (0-255) with the LoRA on {v['model']} — loads and acts")
            elif v["status"] == "no effect":
                e["verified"] = False
    reg_mod.save_registry(r)
    return out
