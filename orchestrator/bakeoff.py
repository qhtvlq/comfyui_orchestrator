"""Bake-off: replaces the starting priors with scores measured on THIS machine, using the critic as the judge.

1. prompt set  : bakeoff/prompts.json (8 per style category, incl. hands / crowds / text stress prompts)
2. generate    : every candidate model x every prompt x N seeds at the model's default settings, with a matching LoRA if one exists
                 -> bakeoff/<date>/<category>/<model>/p<i>_s<k>.png   (grouped by model: each big model loads once)
3. score       : critic checks (anatomy, prompt adherence, technical, + text accuracy for text_poster) -> pass rate, critical findings, s/image, peak VRAM
4. contact sheet: one labeled image per category, models side by side; the user's pick is stored as a preference (outweighs the critic)
5. write       : registry measured[category] (the router reads these first); outputs double as the critic's regression set
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw

from . import registry as reg_mod
from .config import ROOT
from .model_kb import CATEGORIES
from .router import RELEVANT_TAGS, fit_resolution, lora_name

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

BAKE_DIR = ROOT / "bakeoff"


def _peak_vram_sampler(stop: asyncio.Event, box: list):
    async def run():
        while not stop.is_set():
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3).stdout.strip()
                box[0] = max(box[0], int(o.splitlines()[0]))
            except Exception:
                pass
            await asyncio.sleep(0.6)
    return asyncio.create_task(run())


def candidates_for(app: "App", r: dict, category: str, only: list[str] | None = None) -> list[dict]:
    need_text = category == "text_poster"
    out = []
    for e in r["models"].values():
        if e.get("kind") != "t2i" or "t2i" not in e.get("kinds", []) or not e.get("ready") or e.get("variant_of"):
            continue
        if only and e["id"] not in only:
            continue
        if need_text and e["capabilities"].get("text_rendering") in ("poor", "none"):
            continue
        wf = app.workflows.items.get(e["workflows"].get("t2i", ""))
        if not wf or wf.problems:
            continue
        out.append(e)
    return out


def pick_lora(r: dict, e: dict, category: str) -> dict | None:
    """A verified, category-relevant LoRA for this model (highest tag overlap), or None."""
    want = RELEVANT_TAGS.get(category, set())
    best, score = None, 0
    for lid in e.get("loras", []):
        l = r["models"].get(lid)
        if not l or l.get("domain") != "image" or not (l["base_confidence"] == "high" or l.get("verified")):
            continue
        s = len(set(l.get("style_tags", [])) & want)
        if s > score and "speedup" not in l.get("style_tags", []):
            best, score = l, s
    return {"name": lora_name(best), "strength": 0.7, "id": best["id"]} if best else None


async def run_bakeoff(app: "App", categories: list[str] | None = None, prompts_per_cat: int = 8, seeds: int = 2, only_models: list[str] | None = None,
                      progress=lambda m: None) -> dict:
    prompts = json.loads((BAKE_DIR / "prompts.json").read_text())
    req_text = prompts.get("required_text", {})
    cats = [c for c in (categories or CATEGORIES) if c in prompts["categories"]]
    day = time.strftime("%Y-%m-%d_%H%M")
    root = BAKE_DIR / day
    summary: dict = {"date": day, "categories": {}}
    reg = reg_mod.load_registry()
    jobs: dict[str, list] = {}

    # ------------------------------------------------------------------ 1b. rewrite prompts in each model's native style (LLM loaded now, unloaded for rendering)
    adapted: dict[tuple, dict] = {}
    need = [(cat, e, pi, text) for cat in cats for e in candidates_for(app, reg, cat, only_models) if e["prompt_style"] != "natural_language_detailed"
            for pi, text in enumerate(prompts["categories"][cat][:prompts_per_cat])]
    if need:
        await app.vram.to_planner("bake-off prompt adaptation")
        for cat, e, pi, text in need:
            req = next((v for k_, v in req_text.items() if text.startswith(k_)), [])
            ctx = {"art_direction": "match the request", "required_text": req, "references": "none"}
            adapted[(e["id"], cat, pi)] = await app.router.adapt_prompt(e, text, ctx)
            progress(f"adapted prompt for {e['id']} ({cat} p{pi})")

    # ------------------------------------------------------------------ 2. generate (grouped by model)
    await app.vram.to_comfy()
    for cat in cats:
        cands = candidates_for(app, reg, cat, only_models)
        plist = prompts["categories"][cat][:prompts_per_cat]
        jobs[cat] = []
        for e in cands:
            lora = pick_lora(reg, e, cat)
            wf = app.workflows.items[e["workflows"]["t2i"]]
            w, h = fit_resolution((1280, 704), e["defaults"].get("resolution", "1280x704"))
            times, peak = [], [0]
            for pi, text in enumerate(plist):
                for k in range(seeds):
                    dest = root / cat / e["id"] / f"p{pi}_s{k}.png"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    vals = {"prompt": text, "width": w, "height": h, "seed": 1000 + pi * 17 + k, **{kk: vv for kk, vv in e["defaults"].items() if kk in ("steps", "cfg", "guidance", "sampler", "scheduler")}}
                    if wf.meta.get("model_param") == "ckpt":
                        vals["ckpt"] = e["path"].split("/", 1)[1]
                    ad = adapted.get((e["id"], cat, pi))
                    if ad:
                        vals["prompt"] = ad["prompt"]
                        if ad.get("negative"):
                            vals["negative"] = ad["negative"]
                    if e["prompt_style"] == "tags_with_negative" and "negative" not in vals:
                        vals["negative"] = "blurry, low quality, deformed, extra limbs, bad hands, watermark"
                    if lora and wf.meta.get("lora"):
                        vals["loras"] = [{"name": lora["name"], "strength": lora["strength"]}]
                    stop, box = asyncio.Event(), [0]
                    t = _peak_vram_sampler(stop, box)
                    t0 = time.time()
                    try:
                        from .comfy import Comfy
                        pid = await app.comfy.queue(wf.fill(vals))
                        hist = await app.comfy.wait(pid)
                        await app.comfy.download(Comfy.pick_output(hist, wf.meta["output"]), dest)
                        dt = time.time() - t0
                        if not (pi == 0 and k == 0):  # first image of a model includes loading its weights
                            times.append(dt)
                        jobs[cat].append({"model": e["id"], "lora": lora["name"] if lora else None, "prompt_i": pi, "seed": k, "file": str(dest), "secs": round(dt, 1), "error": None})
                    except Exception as ex:
                        jobs[cat].append({"model": e["id"], "lora": None, "prompt_i": pi, "seed": k, "file": None, "secs": None, "error": str(ex)[:200]})
                    stop.set()
                    await t
                    peak[0] = max(peak[0], box[0])
                    progress(f"{cat}: {e['id']} p{pi} s{k}")
            if times or peak[0]:
                r2 = reg_mod.load_registry()
                if e["id"] in r2["models"]:
                    r2["models"][e["id"]]["speed_s_per_image"] = round(sum(times) / len(times), 1) if times else None
                    r2["models"][e["id"]]["vram_gb_measured"] = round(peak[0] / 1024, 1)
                    reg_mod.save_registry(r2)

    # ------------------------------------------------------------------ 3. score with the critic
    from .store import Project
    await app.vram.to_planner("bake-off scoring")
    results: dict[str, dict] = {}
    for cat in cats:
        plist = prompts["categories"][cat][:prompts_per_cat]
        for j in jobs[cat]:
            if not j["file"]:
                j["pass"], j["critical"] = False, 1
                continue
            text = plist[j["prompt_i"]]
            work = Path(j["file"]).with_suffix("")
            checks = ["kf_anatomy", "kf_adherence", "kf_technical"] + (["kf_text"] if cat == "text_poster" else [])
            ctx_label = {"check": "kf_anatomy", "shot_description": text, "prompt": text, "style": "", "still_note": "This image is a final still: judge it as the finished picture."}
            crit, passed = 0, True
            items = []
            for chk in checks:
                try:
                    if chk == "kf_text":
                        req = next((v for k_, v in req_text.items() if text.startswith(k_)), [])
                        res = await app.critic._stage_step([], "kf_text", [Path(j["file"])], {"required_text": ", ".join(req) or "(none specified — read and check the spelling of any text)"}, work)
                    else:
                        res = await app.critic.run_labeled(Path(j["file"]), {**ctx_label, "check": chk}, work)
                    if res["verdict"] != "pass":
                        passed = False
                        crit += max(1, res["critical"])
                        items += [f["item"] for f in res["findings"] if f["severity"] == "critical"]
                        break  # same stop-at-first-failure rule as the pipeline
                except Exception as ex:
                    passed = False
                    items.append(f"critic error: {str(ex)[:60]}")
                    break
            j["pass"], j["critical"], j["defects"] = passed, crit, items
        results[cat] = {}
        for e_id in dict.fromkeys(j["model"] for j in jobs[cat]):
            js = [j for j in jobs[cat] if j["model"] == e_id]
            results[cat][e_id] = {"n": len(js), "pass": sum(1 for j in js if j.get("pass")), "critical": sum(j.get("critical", 0) for j in js),
                                  "secs": round(sum(j["secs"] for j in js if j["secs"]) / max(1, sum(1 for j in js if j["secs"])), 1),
                                  "lora": next((j["lora"] for j in js if j["lora"]), None), "defects": sorted({d for j in js for d in j.get("defects", [])})[:6]}
        # ---------------------------------------------------------------- 4. contact sheet
        results[cat]["_sheet"] = contact_sheet(root, cat, jobs[cat], plist)

    # ------------------------------------------------------------------ 5. write measured scores
    r3 = reg_mod.load_registry()
    for cat, per in results.items():
        for mid, v in per.items():
            if mid.startswith("_") or mid not in r3["models"]:
                continue
            r3["models"][mid].setdefault("measured", {})[cat] = {"n": v["n"], "pass": v["pass"], "critical": v["critical"], "secs": v["secs"], "lora": v["lora"],
                                                               "source": "bakeoff", "date": day}
            r3["models"][mid]["strengths_source"] = "measured"
    reg_mod.save_registry(r3)
    summary["categories"] = results
    (root / "results.json").write_text(json.dumps({"summary": summary, "jobs": jobs}, indent=1))
    await app.vram.to_idle()
    return summary


def contact_sheet(root: Path, cat: str, jobs: list[dict], plist: list[str], rows: int = 3) -> str | None:
    models = list(dict.fromkeys(j["model"] for j in jobs))
    if not models:
        return None
    W, H = 360, 220
    sheet = Image.new("RGB", (W * len(models), (H + 16) * rows + 24), (18, 18, 22))
    d = ImageDraw.Draw(sheet)
    for ci, m in enumerate(models):
        d.text((ci * W + 6, 6), m[:34], fill=(255, 220, 80))
        for ri in range(min(rows, len(plist))):
            j = next((x for x in jobs if x["model"] == m and x["prompt_i"] == ri and x["seed"] == 0 and x["file"]), None)
            if not j:
                continue
            im = Image.open(j["file"]).convert("RGB")
            im.thumbnail((W - 4, H))
            sheet.paste(im, (ci * W + 2, 24 + ri * (H + 16)))
            d.text((ci * W + 4, 24 + ri * (H + 16) + H), ("PASS" if j.get("pass") else "FAIL") + f" {j['secs']}s", fill=(120, 255, 120) if j.get("pass") else (255, 120, 120))
    out = root / cat / "contact_sheet.jpg"
    sheet.save(out, quality=88)
    return str(out.relative_to(ROOT))


async def benchmark_models(app: "App", only: list[str] | None = None, progress=lambda m: None) -> dict:
    """One-time speed / peak-VRAM measurement per model FILE (variants such as fp8 vs int8 vs NVFP4 each get their own numbers)."""
    from .comfy import Comfy
    reg = reg_mod.load_registry()
    out = {}
    await app.vram.to_comfy()
    text = "A photo of a red bicycle leaning against a blue door in a sunny street, detailed"
    for e in reg["models"].values():
        if e.get("kind") != "t2i" or not e.get("ready") or (only and e["id"] not in only):
            continue
        wf = app.workflows.items.get(e["workflows"].get("t2i", ""))
        if not wf or wf.problems:
            continue
        w, h = fit_resolution((1280, 704), e["defaults"].get("resolution", "1280x704"))
        vals = {"prompt": text, "width": w, "height": h, **{k: v for k, v in e["defaults"].items() if k in ("steps", "cfg", "guidance", "sampler", "scheduler")}}
        if wf.meta.get("model_param") == "ckpt":
            vals["ckpt"] = e["path"].split("/", 1)[1]
        if e["prompt_style"] == "tags_with_negative":
            vals["negative"] = "blurry, low quality"
        if e["prompt_style"] == "structured_json":
            vals["prompt"] = json.dumps({"high_level_description": text, "style_description": {"aesthetics": "photo", "lighting": "sun", "medium": "photo", "color_palette": []},
                                         "compositional_deconstruction": {"background": "street", "elements": []}})
        stop, box = asyncio.Event(), [0]
        t = _peak_vram_sampler(stop, box)
        times = []
        try:
            for k in range(2):  # run 1 loads the weights, run 2 is the warm speed
                t0 = time.time()
                pid = await app.comfy.queue(wf.fill({**vals, "seed": 77 + k}))
                await app.comfy.wait(pid)
                times.append(time.time() - t0)
            out[e["id"]] = {"cold_s": round(times[0], 1), "warm_s": round(times[1], 1), "peak_vram_gb": round(box[0] / 1024, 1)}
        except Exception as ex:
            out[e["id"]] = {"error": str(ex)[:150]}
        stop.set()
        await t
        progress(f"{e['id']}: {out[e['id']]}")
        r2 = reg_mod.load_registry()
        if "warm_s" in out[e["id"]] and e["id"] in r2["models"]:
            r2["models"][e["id"]].update(speed_s_per_image=out[e["id"]]["warm_s"], vram_gb_measured=out[e["id"]]["peak_vram_gb"], benchmarked=int(time.time()))
            reg_mod.save_registry(r2)
    await app.vram.to_idle()
    return out
