#!/usr/bin/env python3
"""Import a ComfyUI workflow (UI "Save" JSON or "Save (API Format)" JSON) into workflows/.

  python scripts/import_workflow.py my_flow.json --name my_wan_i2v --stage video --kind video \
         --description "Wan 2.2 image-to-video, good for fast motion"

Then open workflows/<name>.meta.json and check `params` (node id + input name for prompt/seed/width/height/
image/audio/duration...) and the optional `limits` / `defaults`.
"""
import argparse, json, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orchestrator import config  # noqa: E402
from orchestrator.workflows import import_workflow  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("--name", required=True)
ap.add_argument("--title", default="")
ap.add_argument("--description", default="")
ap.add_argument("--stage", choices=["keyframe", "video"], default="keyframe")
ap.add_argument("--kind", choices=["image", "video"], default="image")
a = ap.parse_args()

cfg = config.load()
oi = json.load(urllib.request.urlopen(f"{cfg.comfy_url}/object_info"))
wf = import_workflow(cfg.workflows_dir, a.name, json.loads(Path(a.file).read_text()), oi, a.title or a.name, a.description, a.stage, a.kind)
print(f"imported {wf.name}: {len(wf.api)} nodes; params = {json.dumps(wf.meta['params'])}")
if wf.problems:
    print("problems:", *wf.problems, sep="\n  ")
