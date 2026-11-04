"""Bake-off for choreographed motion: the same keyframe + the same Qwen-planned rough control video, repainted by LTX 2.5, Wan 2.1 VACE and MiniMax H3.

  python3 scripts/motion_bakeoff.py --keyframe kf.png --brief "the man walks left to right" --out bakeoff/motion_1
  python3 scripts/motion_bakeoff.py --make-keyframe "a man in a grey coat standing on a beach, ..." --brief "..." --out ...
  Blender styles (blender_silhouette, blender_depth) draw the control video in a 3D scene with a walking mannequin; they need Blender (motiongfx.BLENDER).
  options: --models ltx,wan,h3  --styles plate,silhouette  --seconds 5  --plan plan.json (skip Qwen)  --prompt "look / realism words"  --plan-only

It takes the maintenance lease (the app shows the GPU as busy), plans with Qwen, frees Qwen, renders the control videos, runs every model x style one after another, and writes
<out>/index.html to compare them side by side. A failed run is recorded and the rest continue.
"""
from __future__ import annotations

import argparse
import asyncio
import html
import json
import random
import shutil
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orchestrator import motiongfx  # noqa: E402
from orchestrator.comfy import Comfy  # noqa: E402
from orchestrator.config import load as load_config  # noqa: E402
from orchestrator.ollama import Ollama  # noqa: E402
from orchestrator.workflows import WorkflowLibrary  # noqa: E402

APP = "http://127.0.0.1:8777"

# per model: workflow, canvas (what the model accepts), fps, frame count for N seconds
MODELS = {
    "ltx": {"wf": "ltx25_control", "w": 1024, "h": 576, "fps": 24, "frames": lambda s: round(s * 24 / 8) * 8 + 1, "title": "LTX 2.5 + Union Control (Canny)"},
    "wan": {"wf": "wan_vace_control", "w": 832, "h": 480, "fps": 16, "frames": lambda s: round(s * 16 / 4) * 4 + 1, "title": "Wan 2.1 VACE 14B"},
    "h3": {"wf": "h3_motion_ref", "w": 960, "h": 544, "fps": 24, "frames": lambda s: max(5, round(s * 24)) + (5 - (max(5, round(s * 24)) % 17)) % 17, "title": "MiniMax H3 (reference video)"},
}


def prompt_for(model: str, brief: str, look: str) -> str:
    base = f"{brief}. {look}".strip()
    if model == "h3":
        return (f"<Picture 1> is the first frame and defines the look, the people and the place. <Video 1> is a rough motion guide: follow its movement and camera exactly, "
                f"but render everything realistically and naturally, not like the guide's crude cut-outs. {base}")
    if model == "ltx":
        return f"{base}. Natural, realistic motion, steady camera unless the action says otherwise."
    return f"{base}. Photorealistic, natural motion, consistent subject."


async def lease(action: str, who: str = "motion_bakeoff"):
    async with httpx.AsyncClient(timeout=10) as c:
        if action == "acquire":
            st = (await c.get(f"{APP}/api/status")).json()
            if st.get("busy"):
                raise SystemExit(f"the app is busy ({st['busy']}): not touching the GPU. Try again later.")
            r = await c.post(f"{APP}/api/maintenance/acquire", json={"who": who})
            if r.status_code != 200:
                raise SystemExit(f"could not take the maintenance lease: {r.text}")
        else:
            await c.post(f"{APP}/api/maintenance/release")


async def run_workflow(comfy: Comfy, wf, vals: dict, dest: Path) -> float:
    api = wf.fill(vals)
    t0 = time.time()
    pid = await comfy.queue(api)
    h = await comfy.wait(pid, timeout=3600)
    item = comfy.pick_output(h, wf.meta.get("output"))
    await comfy.download(item, dest)
    return time.time() - t0


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keyframe")
    ap.add_argument("--make-keyframe", help="generate the keyframe from this prompt (Flux2 Klein)")
    ap.add_argument("--brief", required=True, help="the action, in words")
    ap.add_argument("--prompt", default="Photorealistic, cinematic, natural lighting.", help="look / realism words added to every model's prompt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="ltx,wan,h3")
    ap.add_argument("--styles", default="plate,silhouette", help="plate, silhouette, blender_silhouette, blender_depth")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--plan", help="a motion plan JSON to use instead of asking Qwen")
    ap.add_argument("--plan-only", action="store_true", help="plan + render the control videos only (no video models)")
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    ollama, comfy = Ollama(cfg.ollama_url), Comfy(cfg.comfy_url)
    lib = WorkflowLibrary(str(ROOT / "workflows"))
    models = [m for m in a.models.split(",") if m]
    styles = [s for s in a.styles.split(",") if s]

    await lease("acquire")
    try:
        # 1. keyframe
        kf = out / "keyframe.png"
        if a.keyframe:
            shutil.copy(a.keyframe, kf)
        elif a.make_keyframe:
            await ollama.unload_all()
            wf = lib.items["flux2_klein_t2i"]
            await run_workflow(comfy, wf, {"prompt": a.make_keyframe, "width": 1280, "height": 704, "seed": a.seed}, out / "keyframe_raw.png")
            kf = out / "keyframe_raw.png"
            await comfy.free(True, True)
        else:
            raise SystemExit("give --keyframe or --make-keyframe")

        # 2. plan with Qwen (or a given plan), then free it
        if a.plan:
            plan = motiongfx.normalize_plan(json.loads(Path(a.plan).read_text()))
        else:
            print("planning with Qwen ...", flush=True)
            plan = await motiongfx.plan_motion(ollama, cfg.planner_model, kf, a.brief, a.seconds)
            await ollama.unload_all()
        (out / "plan.json").write_text(json.dumps(plan, indent=2))
        print("plan:", plan["summary"], flush=True)

        # 3. control videos, one per model size/fps/frames and style
        controls = {}
        for m in models:
            spec = MODELS[m]
            n = spec["frames"](a.seconds)
            for st in styles:
                path = out / f"control_{m}_{st}.mp4"
                frames = motiongfx.render_style(kf, plan, st, path, spec["w"], spec["h"], spec["fps"], n, a.seconds)
                motiongfx.contact_sheet(frames, out / f"control_{m}_{st}_sheet.jpg")
                controls[(m, st)] = (path, n)
        print("control videos rendered", flush=True)
        if a.plan_only:
            return

        # 4. every model x style
        results = []
        for m in models:
            spec = MODELS[m]
            wf = lib.items[spec["wf"]]
            for st in styles:
                ctl, n = controls[(m, st)]
                tag = f"{m}_{st}"
                rec = {"model": m, "style": st, "title": spec["title"], "file": f"result_{tag}.mp4", "control": ctl.name, "sheet": f"control_{m}_{st}_sheet.jpg"}
                try:
                    await comfy.free(True, True)
                    # unique upload names: a second upload with the same name would overwrite the first
                    up_ctl = await comfy.upload(ctl, "motion_bakeoff")
                    up_img = await comfy.upload(kf, "motion_bakeoff")
                    vals = {"control": up_ctl, "image": up_img, "prompt": prompt_for(m, a.brief, a.prompt), "seed": a.seed, "width": spec["w"], "height": spec["h"]}
                    if m == "wan":
                        vals["length"] = n
                    if m == "h3":
                        vals["duration"] = a.seconds
                    print(f"running {tag} ...", flush=True)
                    rec["seconds"] = round(await run_workflow(comfy, wf, vals, out / rec["file"]), 1)
                    print(f"  {tag}: {rec['seconds']}s", flush=True)
                except Exception as e:  # noqa: BLE001 - record and carry on
                    rec["error"] = str(e)[:600]
                    print(f"  {tag} FAILED: {rec['error']}", flush=True)
                results.append(rec)
                (out / "motion_results.json").write_text(json.dumps(results, indent=2))
        await comfy.free(True, True)
        write_index(out, a, plan, results)
        print("done:", out / "index.html", flush=True)
    finally:
        await lease("release")


def write_index(out: Path, a, plan: dict, results: list[dict]):
    cards = []
    for r in results:
        body = (f'<video src="{r["file"]}" controls loop muted playsinline></video>' if "error" not in r else f'<pre class="err">{html.escape(r["error"])}</pre>')
        cards.append(f'<div class="card"><h3>{html.escape(r["title"])} — {r["style"]}</h3>{body}'
                     f'<p>{r.get("seconds", "-")} s</p><details><summary>control video</summary><video src="{r["control"]}" controls loop muted playsinline></video></details></div>')
    page = f"""<!doctype html><meta charset=utf-8><title>Motion bake-off</title>
<style>body{{font:14px system-ui;background:#111;color:#ddd;margin:20px}}.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:14px}}
.card{{background:#1b1b1b;padding:10px;border-radius:8px}}video,img{{width:100%;border-radius:4px}}h3{{margin:0 0 6px;font-size:14px}}.err{{white-space:pre-wrap;color:#f88}}</style>
<h2>Motion bake-off</h2><p><b>Brief:</b> {html.escape(a.brief)}<br><b>Qwen's plan:</b> {html.escape(plan['summary'])}</p>
<p><img src="keyframe.png" style="max-width:420px"></p><div class=grid>{''.join(cards)}</div>"""
    (out / "index.html").write_text(page)


if __name__ == "__main__":
    asyncio.run(main())
