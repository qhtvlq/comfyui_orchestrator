"""Workflow templates: API-format graph + a sidecar .meta.json that says which node inputs are the
prompt / seed / size / image / audio slots and describes the workflow to the LLMs.

meta.json fields
  title, description   – shown to the planner/runner models
  stage                – "keyframe" (produces a still) or "video"
  kind                 – "image" | "video"
  params               – {param: [[node_id, input_name], ...]}  (prompt, seed, width, height, duration, fps,
                          audio_start, image, audio, ref1, ref2 …)
  defaults, limits     – default values / {min_seconds,max_seconds}
  needs                – inputs that must exist for this workflow to be usable: ["image","audio"]
  min_refs / max_refs  – (keyframe workflows) number of reference images the workflow takes
  output               – node id whose file is the result
"""
from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from .ui2api import ui_to_api, is_api_format, prune_unreachable


def inject_loras(api: dict, spec: dict, loras: list[dict]) -> dict:
    """Insert a chain of LoRA loaders after the model (and optionally clip) anchor and rewire every consumer to the end of the chain.

    spec = {"model": [node, slot], "clip": [node, slot] | None}. With a clip anchor LoraLoader (model+clip) is used, otherwise LoraLoaderModelOnly.
    loras = [{"name": "krea2_darkbrush.safetensors", "strength": 0.7}, ...]
    """
    mref, cref = list(spec["model"]), (list(spec["clip"]) if spec.get("clip") else None)
    prev_m, prev_c = list(mref), (list(cref) if cref else None)
    new_ids = []
    for i, l in enumerate(loras):
        nid = f"lora_{i}"
        if cref:
            api[nid] = {"class_type": "LoraLoader", "inputs": {"model": prev_m, "clip": prev_c, "lora_name": l["name"],
                                                               "strength_model": float(l["strength"]), "strength_clip": float(l["strength"])}}
            prev_c = [nid, 1]
        else:
            api[nid] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": prev_m, "lora_name": l["name"], "strength_model": float(l["strength"])}}
        prev_m = [nid, 0]
        new_ids.append(nid)
    for nid, node in api.items():
        if nid in new_ids:
            continue
        for k, v in list(node["inputs"].items()):
            if isinstance(v, list) and len(v) == 2:
                if v == mref:
                    node["inputs"][k] = list(prev_m)
                elif cref and v == cref:
                    node["inputs"][k] = list(prev_c)
    return api


@dataclass
class Workflow:
    name: str
    api: dict
    meta: dict
    problems: list[str] = field(default_factory=list)

    @property
    def stage(self) -> str:
        return self.meta.get("stage", "keyframe")

    @property
    def lipsync(self) -> bool:
        return bool(self.meta.get("lipsync"))

    @property
    def limits(self) -> dict:
        return self.meta.get("limits", {})

    def fill(self, values: dict) -> dict:
        """Return a copy of the API graph with `values` written into the mapped inputs."""
        api = copy.deepcopy(self.api)
        vals = dict(self.meta.get("defaults", {}))
        vals.update({k: v for k, v in values.items() if v is not None and k != "loras"})
        if "seed" in self.meta.get("params", {}) and "seed" not in values:
            vals["seed"] = random.randint(0, 2**48)
        mp = self.meta.get("megapixels")
        if mp and "width" in vals and "height" in vals:  # model prefers a smaller pixel budget than the project canvas
            w, h = float(vals["width"]), float(vals["height"])
            k = (mp * 1e6 / (w * h)) ** 0.5
            if k < 1:
                vals["width"], vals["height"] = max(256, round(w * k / 32) * 32), max(256, round(h * k / 32) * 32)
        lim = self.limits
        if "duration" in vals and lim:
            vals["duration"] = max(lim.get("min_seconds", 0), min(lim.get("max_seconds", 1e9), float(vals["duration"])))
        loras = vals.pop("loras", None) or values.get("loras")
        for pname, bindings in self.meta.get("params", {}).items():
            if pname not in vals:
                continue
            for node, inp in bindings:
                if node not in api:
                    raise KeyError(f"workflow {self.name}: node {node} missing (param {pname})")
                v = vals[pname]
                # integer-typed params get ints; duration stays float
                if pname in ("width", "height", "fps", "seed", "steps"):
                    v = int(v)
                elif pname in ("cfg", "guidance"):
                    v = float(v)
                api[node]["inputs"][inp] = v
        if loras and self.meta.get("lora"):
            api = inject_loras(api, self.meta["lora"], loras)
        return api

    def summary(self) -> dict:
        return {
            "name": self.name, "title": self.meta.get("title", self.name), "stage": self.stage,
            "kind": self.meta.get("kind"), "description": self.meta.get("description", ""),
            "needs": self.meta.get("needs", []), "min_refs": self.meta.get("min_refs", 0), "max_refs": self.meta.get("max_refs", 0),
            "family": self.meta.get("family"), "limits": self.limits, "defaults": self.meta.get("defaults", {}), "ok": not self.problems, "problems": self.problems,
        }


class WorkflowLibrary:
    def __init__(self, directory: str):
        self.dir = Path(directory)
        self.items: dict[str, Workflow] = {}
        self.reload()

    def reload(self):
        self.items.clear()
        self.dir.mkdir(parents=True, exist_ok=True)
        for meta_path in sorted(self.dir.glob("*.meta.json")):
            name = meta_path.name[: -len(".meta.json")]
            api_path = self.dir / f"{name}.json"
            if not api_path.exists():
                continue
            try:
                self.items[name] = Workflow(name, json.loads(api_path.read_text()), json.loads(meta_path.read_text()))
            except Exception as e:
                print(f"[workflows] skipping {name}: {e}")

    def get(self, name: str) -> Workflow:
        return self.items[name]

    def for_stage(self, stage: str) -> list[Workflow]:
        return [w for w in self.items.values() if w.stage == stage]

    async def validate(self, object_info: dict):
        """Mark workflows whose nodes or model files are not installed on this ComfyUI."""
        for w in self.items.values():
            w.problems = check_against(w.api, object_info)

    def families(self) -> list[str]:
        return sorted({w.meta.get("family") or w.name for w in self.items.values() if w.stage == "video" and not w.problems})

    def video_for(self, family: str | None) -> list[Workflow]:
        """Usable video workflows of one family (None -> all)."""
        return [w for w in self.for_stage("video") if not w.problems and (family is None or (w.meta.get("family") or w.name) == family)]

    def catalog_text(self, family: str | None = None) -> str:
        lines = []
        for w in self.items.values():
            if w.problems:
                continue
            if w.stage == "video" and family and (w.meta.get("family") or w.name) != family:
                continue  # the planner only needs to know about the video model the user picked
            m = w.meta
            lim = w.limits
            extra = f" Clip length {lim.get('min_seconds', 1)}–{lim.get('max_seconds', 10)} s." if lim else ""
            refs = f" Takes {m.get('min_refs', 0)}–{m.get('max_refs', 0)} reference image(s)." if w.stage == "keyframe" else ""
            lines.append(f"- {w.name} [{w.stage}]: {m.get('description', '')}{extra}{refs}")
        return "\n".join(lines)


def check_against(api: dict, oi: dict) -> list[str]:
    problems: list[str] = []
    for nid, node in api.items():
        info = oi.get(node["class_type"])
        if info is None:
            problems.append(f"node type {node['class_type']} not installed")
            continue
        for name, spec in {**info["input"].get("required", {}), **info["input"].get("optional", {})}.items():
            val = node["inputs"].get(name)
            if val is None or isinstance(val, list):
                continue
            opts = None
            if isinstance(spec[0], list):
                opts = spec[0]
            elif spec[0] == "COMBO":
                opts = (spec[1] or {}).get("options")
            if opts is not None and name not in ("image", "audio", "file") and val not in opts:
                problems.append(f"{node['class_type']}.{name} = '{val}' not available")
    return sorted(set(problems))


# ---------------------------------------------------------------------- importing user workflows
def guess_params(api: dict) -> dict:
    """Heuristic param map for a freshly imported workflow; the user can refine the .meta.json by hand."""
    params: dict[str, list] = {}
    pos_nodes = []
    for nid, n in api.items():
        t, inp = n["class_type"], n["inputs"]
        if t == "LoadImage":
            params.setdefault("image", []).append([nid, "image"])
        elif t == "LoadAudio":
            params.setdefault("audio", []).append([nid, "audio"])
        elif t in ("RandomNoise",) and "noise_seed" in inp and not isinstance(inp["noise_seed"], list):
            params.setdefault("seed", []).append([nid, "noise_seed"])
        elif t in ("KSampler", "KSamplerAdvanced") and "seed" in inp and not isinstance(inp.get("seed"), list):
            params.setdefault("seed", []).append([nid, "seed" if "seed" in inp else "noise_seed"])
        elif t.startswith("Empty") and "width" in inp and not isinstance(inp["width"], list):
            params.setdefault("width", []).append([nid, "width"])
            params.setdefault("height", []).append([nid, "height"])
        elif t == "CLIPTextEncode" and isinstance(inp.get("text"), str) and inp["text"].strip():
            pos_nodes.append(nid)
    if pos_nodes:
        params["prompt"] = [[pos_nodes[0], "text"]]
    return {k: v[:1] if k in ("prompt", "image", "audio") else v for k, v in params.items()}


def import_workflow(directory: str, name: str, data: dict, object_info: dict, title: str, description: str,
                    stage: str, kind: str) -> Workflow:
    api = data if is_api_format(data) else ui_to_api(data, object_info)
    api = prune_unreachable(api, object_info)
    outputs = [k for k, n in api.items() if object_info.get(n["class_type"], {}).get("output_node")]
    params = guess_params(api)
    meta = {
        "name": name, "title": title, "description": description, "stage": stage, "kind": kind,
        "params": params, "output": outputs[-1] if outputs else None,
        "needs": [p for p in ("image", "audio") if p in params and stage == "video"],
        "min_refs": 0, "max_refs": 0,
        "defaults": {}, "_note": "auto-generated — check 'params' (node ids / input names) and edit as needed",
    }
    d = Path(directory)
    (d / f"{name}.json").write_text(json.dumps(api, indent=1))
    (d / f"{name}.meta.json").write_text(json.dumps(meta, indent=2))
    return Workflow(name, api, meta, check_against(api, object_info))
