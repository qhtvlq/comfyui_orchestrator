"""Project persistence: one folder per project with project.json + assets/ + shots/ + output/."""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from .config import ASPECTS

STAGES = ("keyframe", "video")


def now() -> float:
    return time.time()


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s).strip("_") or "file"


def new_stage() -> dict:
    return {"status": "pending", "attempts": [], "selected": None, "budget_start": 0, "unresolved": False}


def working_prompt(shot: dict, stage: str = "keyframe") -> str:
    """The prompt to RENDER with. The storyboard text (shot[...]) is never rewritten by retries: a retry's corrective rewrite lives in the stage's working_prompt,
    rebuilt each time from the original text plus only the latest critic fixes, so wording cannot snowball from attempt to attempt."""
    key = "keyframe_prompt" if stage == "keyframe" else "motion_prompt"
    return shot["stages"][stage].get("working_prompt") or shot[key]


def new_shot(order: int, **kw) -> dict:
    s = {
        "id": f"s{order:02d}", "order": order, "title": kw.get("title", f"Shot {order}"),
        "description": "", "kind": "video", "duration": 5.0,
        "keyframe_prompt": "", "motion_prompt": "", "refs": [], "entities": [], "audio_start": None, "audio_end": None,
        "stages": {"keyframe": new_stage(), "video": new_stage()}, "video_family": None,
        "continuity": "single", "segment_prompts": [], "end_from": "", "end_change": "", "guide_prompt": "", "motion_engine": "",     # longer / seamless shots: see continuity.py
    }
    s.update({k: v for k, v in kw.items() if k in s or k in ("negative",)})
    return s


ENTITY_TYPES = ("character", "location", "prop")
ENTITY_PRIORITY = {"character": 0, "location": 1, "prop": 2}
ENTITY_CANVAS = {"character": (832, 1216), "location": None, "prop": (1024, 1024)}  # None = project canvas


def entity_prompt(etype: str, desc: str, style: str = "") -> str:
    """Neutral 'reference sheet' prompt: clean, unobstructed, so it can be reused as conditioning."""
    desc = desc.strip().rstrip(".")
    if etype == "character":
        base = (f"Character reference image: {desc}. Full body, standing in a relaxed neutral pose, facing the camera, "
                f"plain light-grey studio background, even soft lighting, sharp detail on face, hair and clothing")
    elif etype == "location":
        base = (f"Establishing view of a location: {desc}. No people, no animals, no characters, no creatures anywhere in the frame, wide clean composition showing the layout, "
                f"distinctive architecture, materials, colours and lighting")
    else:
        base = (f"Product reference image of a single object: {desc}. Centered, shown clearly from a three-quarter angle on a "
                f"plain neutral background, soft studio lighting, sharp detail")
    return base + (f". Style: {style.strip()}" if style.strip() else "")


def new_entity(eid: str, etype: str, name: str, desc: str, style: str = "", user_asset: str | None = None) -> dict:
    """Entities are shot-shaped (id/title/kind/keyframe_prompt/stages) so the render+review loop can treat them like shots."""
    e = {
        "id": eid, "order": 0, "title": name, "name": name, "entity_type": etype, "kind": "image", "duration": 0,
        "description": f"REFERENCE image of the {etype} '{name}' that will be reused as conditioning for many shots: {desc}. "
                       f"It must be clear, neutral and unobstructed, showing the {etype} exactly as described.",
        "visual": desc, "keyframe_prompt": entity_prompt(etype, desc, style), "motion_prompt": "", "refs": [], "entities": [],
        "user_asset": user_asset, "stages": {"keyframe": new_stage(), "video": new_stage()},
    }
    if user_asset:  # the user's own picture is the reference: nothing to render
        e["stages"]["keyframe"]["status"] = "done"
    return e


class Project:
    def __init__(self, root: Path, data: dict):
        self.dir = root
        self.data = data

    # ------------------------------------------------------------------ basics
    @property
    def id(self) -> str:
        return self.data["id"]

    def save(self):
        self.data["updated"] = now()
        tmp = self.dir / "project.json.tmp"
        tmp.write_text(json.dumps(self.data, indent=1))
        os.replace(tmp, self.dir / "project.json")

    def canvas(self) -> tuple[int, int]:
        s = self.data["settings"]
        return int(s.get("width") or ASPECTS["16:9"][0]), int(s.get("height") or ASPECTS["16:9"][1])

    def set_aspect(self, aspect: str):
        if aspect in ASPECTS:
            w, h = ASPECTS[aspect]
            self.data["settings"].update(aspect=aspect, width=w, height=h)

    # ------------------------------------------------------------------ assets
    def asset(self, key: str) -> dict | None:
        """Look up by id, or (forgiving, for LLM output) by file name / name without extension."""
        if key is None:
            return None
        key = str(key).strip()
        for a in self.data["assets"]:
            if a["id"] == key or a["name"] == key or Path(a["name"]).stem == key:
                return a
        low = key.lower()
        for a in self.data["assets"]:
            if low in (a["id"].lower(), a["name"].lower()):
                return a
        return None

    def add_asset(self, name: str, data: bytes, kind: str, role: str = "reference", note: str = "") -> dict:
        n = 1 + sum(1 for a in self.data["assets"] if a["kind"] == kind)
        aid = {"image": "img", "audio": "aud", "video": "vid"}.get(kind, "file") + str(n)
        while any(a["id"] == aid for a in self.data["assets"]):
            n += 1
            aid = aid.rstrip("0123456789") + str(n)
        fname = f"{aid}_{slug(name)}"
        (self.dir / "assets").mkdir(exist_ok=True)
        (self.dir / "assets" / fname).write_bytes(data)
        a = {"id": aid, "name": name, "kind": kind, "role": role, "note": note, "path": f"assets/{fname}", "created": now()}
        self.data["assets"].append(a)
        return a

    def abs(self, rel: str) -> Path:
        p = (self.dir / rel).resolve()
        if self.dir.resolve() not in p.parents and p != self.dir.resolve():
            raise ValueError("path escapes project")
        return p

    def master_audio(self) -> dict | None:
        auds = [a for a in self.data["assets"] if a["kind"] == "audio" and a.get("role") != "ignore"]       # role "ignore": the user chose to write a script and make new audio instead
        for a in auds:
            if a.get("role") == "master":
                return a
        return auds[0] if auds else None

    # ------------------------------------------------------------------ shots
    def shot(self, sid: str) -> dict | None:
        for s in self.data["shots"]:
            if s["id"] == sid:
                return s
        return None

    # ------------------------------------------------------------------ entities (characters / locations / props)
    def entity(self, key) -> dict | None:
        key = str(key or "").strip().lower()
        for e in self.data.get("entities", []):
            if key in (e["id"].lower(), e["name"].lower()):
                return e
        for e in self.data.get("entities", []):  # forgiving: "the diner" ~ "Diner"
            n = e["name"].lower()
            if key and (key in n or n in key):
                return e
        return None

    def entity_image(self, e: dict) -> str | None:
        """Relative path of the image that stands for this entity (user's picture or the chosen render)."""
        if e.get("user_asset"):
            a = self.asset(e["user_asset"])
            return a["path"] if a else None
        return self.final_file(e, "keyframe")

    def invalidate_entity(self, e: dict):
        """The reference changed: every keyframe built on it must be redone."""
        for s in self.data["shots"]:
            if e["id"] in s.get("entities", []):
                self.reset_stage(s, "keyframe")

    def final_file(self, shot: dict, stage: str) -> str | None:
        st = shot["stages"][stage]
        atts = st["attempts"]
        if not atts:
            return None
        sel = st["selected"] if st["selected"] is not None else len(atts) - 1
        a = atts[sel] if 0 <= sel < len(atts) else atts[-1]
        return a.get("file")

    def reset_stage(self, shot: dict, stage: str, fresh_budget=True):
        st = shot["stages"][stage]
        st["status"] = "pending"
        st["unresolved"] = False
        if fresh_budget:
            st["budget_start"] = len(st["attempts"])
            st["negative"] = ""  # negative-prompt additions learned from failures belong to one retry budget
            st.pop("route_model", None)  # ...and so does a switch to a fallback image model
            st.pop("ref_strategy", None)
            st.pop("working_prompt", None)   # the corrective rewrite belongs to one retry budget too
            st.pop("original_prompt", None)
        if stage == "keyframe":  # a new keyframe invalidates the clip made from the old one
            v = shot["stages"]["video"]
            if v["status"] in ("done", "generated", "retry"):
                v["status"] = "pending"
                v["budget_start"] = len(v["attempts"])

    def manifest(self) -> dict:
        """Per-shot final status (pass | needs_review | pending), attempts used and path of the best asset."""
        def stage_info(it, stage):
            st = it["stages"][stage]
            atts = st["attempts"]
            sel = st["selected"] if st["selected"] is not None else (len(atts) - 1 if atts else None)
            a = atts[sel] if sel is not None and 0 <= sel < len(atts) else None
            rv = (a or {}).get("review") or {}
            status = "pending" if st["status"] != "done" else ("needs_review" if st.get("unresolved") else "pass")
            return {"status": status, "attempts": len(atts), "best_asset": (a or {}).get("file"), "critical_findings": rv.get("critical"),
                    "minor_findings": rv.get("minor"), "failed_check": rv.get("failed_check"), "negative_prompt": st.get("negative", ""),
                    "model": (a or {}).get("model_id"), "loras": [l["name"] for l in ((a or {}).get("loras") or [])],
                    "post": {k: v for k, v in (st.get("post") or {}).items() if not k.startswith("_")} or None}
        out = {"project": self.data["id"], "title": self.data["title"], "updated": now(), "final": self.data.get("final"),
               "escalation": self.data.get("escalation"), "final_review": self.data.get("final_review"), "entities": [], "shots": []}
        for e in self.data.get("entities", []):
            info = {"id": e["id"], "name": e["name"], "type": e["entity_type"], "user_asset": e.get("user_asset")}
            info.update(stage_info(e, "keyframe") if not e.get("user_asset") else {"status": "pass", "attempts": 0, "best_asset": None})
            out["entities"].append(info)
        for s in self.data["shots"]:
            stages = {"keyframe": stage_info(s, "keyframe")}
            if s["kind"] != "image":
                stages["video"] = stage_info(s, "video")
            sts = [v["status"] for v in stages.values()]
            out["shots"].append({"id": s["id"], "title": s["title"], "kind": s["kind"], "status": "pending" if "pending" in sts else
                                 "needs_review" if ("needs_review" in sts or s.get("continuity_flag")) else "pass",
                                 "continuity_flag": s.get("continuity_flag"), "stages": stages})
        return out

    def write_manifest(self):
        try:
            (self.dir / "manifest.json").write_text(json.dumps(self.manifest(), indent=1))
        except Exception as e:  # never let bookkeeping break a run
            print(f"[manifest] {e}")

    def log(self, msg: str, level: str = "info"):
        lg = self.data.setdefault("log", [])
        lg.append({"t": now(), "level": level, "msg": msg})
        del lg[:-400]

    def summary(self) -> dict:
        d = self.data
        done = sum(1 for s in d["shots"] for st in ("video",) if s["kind"] != "image" and s["stages"][st]["status"] == "done")
        return {"id": d["id"], "title": d["title"], "updated": d["updated"], "stage": d.get("phase", "planning"),
                "shots": len(d["shots"]), "assets": len(d["assets"]), "done": done,
                "has_final": bool(d.get("final"))}


class Store:
    def __init__(self, root: str, default_aspect: str = "16:9"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.default_aspect = default_aspect
        self.cache: dict[str, Project] = {}

    def create(self, title: str = "Untitled project", video_family: str = "ltx25") -> Project:
        pid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        d = self.root / pid
        for sub in ("assets", "shots", "output"):
            (d / sub).mkdir(parents=True)
        w, h = ASPECTS.get(self.default_aspect, ASPECTS["16:9"])
        data = {
            "id": pid, "title": title, "created": now(), "updated": now(), "phase": "planning",
            "settings": {"aspect": self.default_aspect, "width": w, "height": h, "fps": 24, "video_family": video_family},
            "messages": [], "assets": [], "plan": {"title": "", "logline": "", "script": "", "style": ""}, "entities": [], "shots": [], "log": [],
            "final": None,
        }
        p = Project(d, data)
        from . import gates  # new projects follow the gated workflow (brief -> style -> references -> keyframes -> clips -> review)
        gates.init_workflow(p, gated=True)
        p.save()
        self.cache[pid] = p
        return p

    def get(self, pid: str) -> Project:
        if pid in self.cache:
            return self.cache[pid]
        d = self.root / pid
        f = d / "project.json"
        if not f.exists():
            raise KeyError(pid)
        p = Project(d, json.loads(f.read_text()))
        for m in p.data.get("messages", []):          # the app's own instructions to Qwen were once saved as if the user typed them: keep them for the model, hide them from the chat
            if m.get("role") == "user" and not m.get("hidden") and str(m.get("content") or "").startswith("[app]"):
                m["hidden"] = True
        self.cache[pid] = p
        return p

    def list(self) -> list[dict]:
        out = []
        for f in sorted(self.root.glob("*/project.json"), reverse=True):
            try:
                out.append(self.get(f.parent.name).summary())
            except Exception:
                continue
        out.sort(key=lambda x: x["updated"], reverse=True)
        return out

    def delete(self, pid: str):
        import shutil
        self.cache.pop(pid, None)
        shutil.rmtree(self.root / pid, ignore_errors=True)
