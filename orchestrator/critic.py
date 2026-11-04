"""The critic: a skeptical vision-LLM QA reviewer that checks every generated asset before the pipeline moves on.

Design (see prompts/critic/*.txt for the actual instructions — edit those without touching code):
  * many NARROW checks, each one model call with one question, all returning the SAME JSON shape;
  * the model must describe blind and count before it judges, and give a located piece of evidence per finding;
  * the verdict rules live HERE, in code: any critical finding => fail; "unsure" is never a pass (it is cropped,
    zoomed and re-checked, then treated as a fail); a low-confidence pass is unsure; findings without a location
    do not count;
  * checks run cheapest-first and stop at the first failure — the fix is fed back into the next generation attempt.

`run_check(check, images, context) -> dict` is the single entry point to the model.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

from . import media
from .config import ROOT
from .store import Project

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

PROMPT_DIR = ROOT / "prompts" / "critic"

FINDING = {
    "type": "object",
    "properties": {
        "item": {"type": "string"}, "expected": {"type": "string"}, "observed": {"type": "string"},
        "location": {"type": "string"}, "frame": {"type": "integer"},
        "severity": {"type": "string", "enum": ["critical", "minor", "unsure"]},
    },
    "required": ["item", "expected", "observed", "location", "frame", "severity"],
}
# property order = generation order: description and counts come BEFORE the verdict
SCHEMA = {
    "type": "object",
    "properties": {
        "check": {"type": "string"},
        "description": {"type": "string"},
        "inventory": {"type": "object"},
        "findings": {"type": "array", "items": FINDING},
        "verdict": {"type": "string", "enum": ["pass", "fail", "unsure"]},
        "confidence": {"type": "number"},
        "fix": {"type": "string"},
    },
    "required": ["check", "description", "inventory", "findings", "verdict", "confidence", "fix"],
}
BOX_SCHEMA = {"type": "object", "properties": {"boxes": {"type": "array", "items": {"type": "object", "properties": {
    "label": {"type": "string"}, "bbox": {"type": "array", "items": {"type": "integer"}}}, "required": ["label", "bbox"]}}}, "required": ["boxes"]}
MERGE_SCHEMA = {"type": "object", "properties": {"prompt": {"type": "string"}, "negative_prompt": {"type": "string"}}, "required": ["prompt", "negative_prompt"]}

CONSISTENCY_CHECKS = {"kf_consistency", "kf_style", "vid_start_match", "vid_identity", "cut_continuity", "sb_continuity"}  # escalation counts these
ATTRIBUTES = {
    "character": "face or head shape, fur or skin color and markings, hair, eye color, clothing and its colors, accessories, body proportions",
    "location": "architecture and layout, materials and textures, dominant colors, distinctive features and fixtures, lighting style",
    "prop": "overall shape and design, materials and colors, markings or engravings, distinctive details, relative scale",
    "reference": "subject identity, face/head shape, colors and markings, clothing, accessories, proportions, setting",
}
LIPSYNC_NOTE = ("This is a LIP-SYNC clip: the character should be speaking/singing, so the mouth must visibly move differently "
                "across frames and the face must stay stable.\n")


class Critic:
    def __init__(self, app: "App"):
        self.app = app

    # ================================================================== core: one model call
    @staticmethod
    def load_prompt(name: str) -> str:
        """Read from disk on every call so prompt edits (calibration loop) apply immediately."""
        return (PROMPT_DIR / "_common.txt").read_text() + (PROMPT_DIR / f"{name}.txt").read_text()

    @staticmethod
    def fill(template: str, ctx: dict) -> str:
        return re.sub(r"\{([a-z_]+)\}", lambda m: str(ctx.get(m.group(1), "")), template)

    def _encode(self, images: list) -> tuple[list[str], list[str]]:
        enc, labels = [], []
        for i, im in enumerate(images, 1):
            path, label = (im if isinstance(im, tuple) else (im, ""))
            enc.append(media.encode_image(Path(path), self.app.cfg.review_max_side))
            labels.append(f"Image {i}: {label}" if label else f"Image {i}")
        return enc, labels

    @staticmethod
    def _parse(txt: str) -> dict | None:
        txt = (txt or "").strip()
        txt = re.sub(r"^```(?:json)?|```$", "", txt, flags=re.M).strip()
        for cand in (txt, txt[txt.find("{"): txt.rfind("}") + 1] if "{" in txt else ""):
            try:
                v = json.loads(cand)
                if isinstance(v, dict):
                    return v
            except Exception:
                continue
        return None

    async def _call(self, prompt: str, images: list[str], schema: dict) -> dict | None:
        cfg = self.app.cfg
        msg = {"role": "user", "content": prompt}
        if images:
            msg["images"] = images
        for _ in range(2):  # retry once on a parse failure
            try:
                m = await self.app.ollama.chat(cfg.planner_model, [msg], think=False, fmt=schema,
                                               options={"num_ctx": cfg.planner_ctx, "temperature": 0.1}, keep_alive=cfg.planner_keep_alive)
            except Exception as e:
                self.app.log(f"critic call failed: {e}", "warn")
                continue
            v = self._parse(m.get("content", ""))
            if v is not None:
                return v
        return None

    async def run_check(self, check: str, images: list | None = None, context: dict | None = None) -> dict:
        """One narrow check -> normalized verdict dict. `images` = paths or (path, label) tuples, in order."""
        ctx = dict(context or {})
        enc, labels = self._encode(images or [])
        ctx["check_name"] = check
        ctx["images_note"] = ("Images provided, in order:\n" + "\n".join(labels)) if labels else "(No images: this is a text-only check.)"
        prompt = self.fill(self.load_prompt(check), ctx)
        if ctx.get("focus_note") and ctx["focus_note"] not in prompt:
            prompt += "\n\nNOTE: " + ctx["focus_note"]
        raw = await self._call(prompt, enc, SCHEMA)
        if raw is None:  # invalid JSON twice: never a pass
            return self.normalize({"check": check, "description": "", "verdict": "unsure", "confidence": 0, "findings": [],
                                   "fix": ""}, check, parse_error=True)
        return self.normalize(raw, check)

    # ================================================================== verdict rules (code, not model judgement)
    def normalize(self, v: dict, check: str, parse_error: bool = False) -> dict:
        findings, dropped = [], []
        for f in v.get("findings") or []:
            if not isinstance(f, dict):
                continue
            sev = str(f.get("severity", "minor")).lower()
            g = {"item": str(f.get("item", "")).strip(), "expected": str(f.get("expected", "")).strip(),
                 "observed": str(f.get("observed", "")).strip(), "location": str(f.get("location", "")).strip(),
                 "frame": int(f.get("frame") or 0) if str(f.get("frame") or 0).lstrip("-").isdigit() else 0,
                 "severity": sev if sev in ("critical", "minor", "unsure") else "minor"}
            if not g["location"]:  # a finding without a location does not count
                dropped.append(g)
                continue
            findings.append(g)
        try:
            conf = max(0.0, min(1.0, float(v.get("confidence", 0.5))))
        except (TypeError, ValueError):
            conf = 0.5
        crit = [f for f in findings if f["severity"] == "critical"]
        unsure = [f for f in findings if f["severity"] == "unsure"]
        claimed = v.get("verdict") if v.get("verdict") in ("pass", "fail", "unsure") else "unsure"
        note = ""
        if crit:
            verdict = "fail"
        elif claimed == "fail":
            verdict = "unsure"  # a 'fail' with no located critical finding cannot be verified: look closer, don't trust or ignore
            note = "model said fail without a located critical finding"
        elif unsure or claimed == "unsure":
            verdict = "unsure"
        elif conf < 0.6:
            verdict = "unsure"
            note = "pass with confidence < 0.6"
        else:
            verdict = "pass"
        fix = str(v.get("fix") or "").strip()
        if verdict == "fail" and not fix:
            fix = "; ".join(f"fix {f['item']}: expected {f['expected']}, got {f['observed']} ({f['location']})" for f in crit)
        if verdict == "pass":
            fix = ""
        return {"check": check, "description": str(v.get("description") or ""), "inventory": v.get("inventory") if isinstance(v.get("inventory"), dict) else {},
                "findings": findings, "dropped_findings": dropped, "verdict": verdict, "confidence": conf, "fix": fix,
                "critical": len(crit), "minor": len([f for f in findings if f["severity"] == "minor"]), "unsure": len(unsure),
                "note": note, "parse_error": parse_error}

    # ================================================================== locate + crop + re-check
    async def locate(self, image: Path, what: str) -> list[dict]:
        prompt = self.fill((PROMPT_DIR / "locate.txt").read_text(), {"what": what})
        enc, _ = self._encode([image])
        raw = await self._call(prompt, enc, BOX_SCHEMA)
        out = []
        for b in (raw or {}).get("boxes", []):
            bb = b.get("bbox") or []
            if len(bb) == 4 and bb[2] > bb[0] and bb[3] > bb[1]:
                out.append({"label": str(b.get("label", "")), "bbox": [int(x) for x in bb]})
        return out

    async def resolve_unsure(self, res: dict, check: str, images: list, context: dict, work_dir: Path, frame_files: list[Path] | None = None) -> dict:
        """Unsure is never a pass: crop + upscale the region named in each unsure finding and re-run ONLY this check on the crop.
        Still unsure afterwards => treated as a failure."""
        if res["verdict"] != "unsure":
            return res
        new_findings = [f for f in res["findings"] if f["severity"] != "unsure"]
        fixes = [res["fix"]] if res["fix"] else []
        resolved_any = False
        for i, f in enumerate([f for f in res["findings"] if f["severity"] == "unsure"][:4]):
            src = None
            if frame_files and 0 < f["frame"] <= len(frame_files):
                src = frame_files[f["frame"] - 1]
            elif not frame_files and images:
                src = Path(images[-1][0] if isinstance(images[-1], tuple) else images[-1])
            crop_res = None
            if src is not None:
                boxes = await self.locate(src, f"the region described as: {f['item']} — {f['location']}")
                if boxes:
                    crop = media.crop_upscale(src, boxes[0]["bbox"], work_dir / f"{check}_unsure{i}.jpg", self.app.cfg.review_max_side)
                    if crop:
                        # frame checks cannot be answered on a single crop of a different kind: use the anatomy prompt for body parts
                        anatomy = check in ("vid_anatomy", "kf_anatomy")
                        use = "kf_anatomy" if anatomy else check
                        # comparison checks need the reference next to the zoomed crop; counting checks need only the crop
                        keep = [] if (anatomy or frame_files or len(images) < 2) else list(images[:-1])
                        c2 = dict(context)
                        c2["focus_note"] = (f"This image is a zoomed-in CROP of a region of a larger image/frame ({f['location']}). "
                                            f"Decide ONLY about: {f['item']} (expected {f['expected']}). Count carefully; mark unsure again only if it is still unreadable.")
                        crop_res = await self.run_check(use, keep + [(crop, f"zoomed crop of the new image: {f['location']}")], c2)
            if crop_res is None and check.startswith("vid_"):
                # nothing sensible to crop (motion, camera, drift...): one decisive re-ask at full resolution
                c2 = dict(context)
                c2["focus_note"] = (f"Your earlier answer was unsure about: {f['item']} ({f['location']}). Re-examine those frames and be DECISIVE: "
                                    f"report pass or a located critical finding, with evidence.")
                crop_res = await self.run_check(check, images, c2)
            if crop_res is None or crop_res["verdict"] in ("unsure",):
                new_findings.append({**f, "severity": "critical", "observed": f["observed"] + " (still unsure after zoom — treated as a failure)"})
                fixes.append(f"make {f['item']} clearly visible and correct ({f['expected']}); avoid ambiguity at {f['location']}")
            elif crop_res["verdict"] == "fail":
                for g in crop_res["findings"]:
                    if g["severity"] == "critical":
                        new_findings.append({**g, "location": f"[zoom] {g['location']}"})
                if crop_res["fix"]:
                    fixes.append(crop_res["fix"])
            else:
                resolved_any = True  # the crop settled it: no defect
                new_findings.extend({**g, "location": f"[zoom] {g['location']}"} for g in crop_res["findings"] if g["severity"] == "minor")
        crit = [f for f in new_findings if f["severity"] == "critical"]
        out = dict(res)
        out.update(findings=new_findings, critical=len(crit), minor=len([f for f in new_findings if f["severity"] == "minor"]), unsure=0,
                   verdict="fail" if crit else "pass", fix="; ".join(dict.fromkeys(x for x in fixes if x)) if crit else "",
                   note=(res.get("note", "") + " | resolved by zoom" + (" (cleared)" if resolved_any and not crit else "")).strip(" |"))
        return out

    @staticmethod
    def merge(results: list[dict], check: str) -> dict:
        """Combine the full-image result with the per-subject crop results of the same check (worst verdict wins)."""
        rank = {"fail": 2, "unsure": 1, "pass": 0}
        base = dict(results[0])
        base["findings"] = [f for r in results for f in r["findings"]]
        base["inventory"] = {**{f"crop{i}_{k}": v for i, r in enumerate(results[1:], 1) for k, v in r["inventory"].items()}, **results[0]["inventory"]}
        base["verdict"] = max((r["verdict"] for r in results), key=lambda x: rank[x])
        base["fix"] = "; ".join(dict.fromkeys(r["fix"] for r in results if r["fix"]))
        base["critical"] = sum(r["critical"] for r in results)
        base["minor"] = sum(r["minor"] for r in results)
        base["unsure"] = sum(r["unsure"] for r in results)
        base["confidence"] = min(r["confidence"] for r in results)
        return base

    # ================================================================== aggregate a stage
    @staticmethod
    def summarize(checks: list[dict], failed: dict | None) -> dict:
        crit = sum(c["critical"] for c in checks)
        minor = sum(c["minor"] for c in checks)
        issues = []
        for c in checks:
            for f in c["findings"]:
                if f["severity"] in ("critical", "minor"):
                    issues.append(f"[{c['check']}] {f['severity']}: {f['item']} — expected {f['expected']}, observed {f['observed']} @ {f['location']}"
                                  + (f" (frame {f['frame']})" if f.get("frame") else ""))
        return {"verdict": "fail" if failed else "pass", "failed_check": failed["check"] if failed else None,
                "fixes": [failed["fix"]] if failed and failed["fix"] else [], "critical": crit, "minor": minor,
                "score": max(1, min(10, 10 - 4 * crit - minor)), "issues": issues,
                "checks": [{k: c[k] for k in ("check", "verdict", "confidence", "description", "findings", "fix", "critical", "minor", "note") if k in c} for c in checks],
                "full_checks": checks}

    async def _stage_step(self, checks: list, name: str, images: list, ctx: dict, work: Path, frames: list[Path] | None = None) -> dict:
        res = await self.run_check(name, images, ctx)
        res = await self.resolve_unsure(res, name, images, ctx, work, frames)
        checks.append(res)
        return res

    async def anatomy_keyframe(self, img: Path, ctx: dict, work: Path) -> dict:
        cfg = self.app.cfg
        res = await self.run_check("kf_anatomy", [img], ctx)
        if cfg.critic_crops:
            crops = []
            for j, b in enumerate((await self.locate(img, "every character, person, animal or creature (one box per individual)"))[:4]):
                area = (b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1]) / 1e6
                if 0.02 <= area <= 0.72:  # skip boxes that are basically the whole frame (nothing to zoom into)
                    crop = media.crop_upscale(img, b["bbox"], work / f"subject{j}.jpg", cfg.review_max_side)
                    if crop:
                        crops.append(await self.run_check("kf_anatomy", [(crop, f"zoomed crop of {b['label']}")],
                                                           {**ctx, "focus_note": f"This image is a tight crop around one subject ({b['label']}). Count its body parts with great care."}))
                        for f in crops[-1]["findings"]:
                            f["location"] = f"[crop: {b['label']}] {f['location']}"
            if crops:
                res = self.merge([res] + crops, "kf_anatomy")
        return await self.resolve_unsure(res, "kf_anatomy", [img], ctx, work)

    async def run_labeled(self, path: Path, label: dict, work: Path) -> dict:
        """Run ONE check on an arbitrary asset exactly as the pipeline would (used by scripts/run_critic_tests.py)."""
        cfg = self.app.cfg
        check = label.get("check") or ("vid_anatomy" if path.suffix.lower() in (".mp4", ".webm", ".mov") else "kf_anatomy")
        work.mkdir(parents=True, exist_ok=True)
        ctx = {"shot_description": label.get("shot_description", ""), "prompt": label.get("prompt", ""), "style": label.get("style", "(none given)"),
               "reference_label": label.get("reference_label", "reference"), "attributes": ATTRIBUTES.get(label.get("reference_kind", "reference"), ATTRIBUTES["reference"])}
        if check == "kf_anatomy":
            return await self.anatomy_keyframe(path, ctx, work)
        if check.startswith("kf_"):
            imgs = [(path, "the image to judge")]
            if label.get("reference"):
                imgs = [(path.parent / label["reference"], "A = reference"), (path, "B = new image")]
            return await self._stage_step([], check, imgs, ctx, work)
        frames, _ = await media.sample_frames_labeled(path, work, cfg.review_frames, cfg.review_max_side)
        labelled = [(f, f"Frame {i} (t={t:.2f}s)") for i, (f, t) in enumerate(frames, 1)]
        ctx.update(n=len(frames), lipsync_note="", camera_expectation=label.get("camera_expectation", label.get("prompt", "")))
        imgs = labelled
        if label.get("keyframe"):
            imgs = [(path.parent / label["keyframe"], "approved KEYFRAME")] + ([labelled[0]] if check == "vid_start_match" else labelled)
        return await self._stage_step([], check, imgs, ctx, work, [f for f, _ in frames])

    async def swap_check(self, p: Project, shot: dict, scene_rel: str, refs: list[dict]) -> list[dict]:
        """Replace strategy, between scene render and swap: does the subject drawn in the scene ALREADY match each reference?
        Uses the same side-by-side consistency check as the keyframe review; a pass means 'leave it alone'."""
        out = []
        scene = p.abs(scene_rel)
        work = p.dir / "shots" / shot["id"] / "critic" / (Path(scene_rel).stem + "_swapcheck")
        work.mkdir(parents=True, exist_ok=True)
        for r in refs:
            label = f"{r['label']} ({r['kind']})"
            attrs = ATTRIBUTES.get(r["kind"], ATTRIBUTES["reference"])
            ctx = {"reference_label": label, "attributes": attrs, "shot_description": (shot.get("description") or shot["title"]).strip(),
                   "focus_note": "This is a DRAFT scene drawn by another model: the subject is meant to be the referenced one. Judge only whether B's version of that subject already looks the same as A."}
            res = await self._stage_step([], "kf_consistency", [(p.abs(r["rel"]), f"A = reference: {label}"), (scene, "B = the draft scene")], ctx, work)
            out.append({"label": r["label"], "kind": r["kind"], "rel": r["rel"], "needs_swap": res["verdict"] != "pass", "verdict": res["verdict"],
                        "findings": [f"{f['item']}: expected {f['expected']}, observed {f['observed']} @ {f['location']}" for f in res["findings"] if f["severity"] != "minor"][:4]})
        return out

    # ================================================================== STAGE 2: keyframes
    async def review_keyframe(self, p: Project, shot: dict, attempt: dict) -> dict:
        cfg = self.app.cfg
        img = p.abs(attempt["file"])
        folder = "entities" if "entity_type" in shot else "shots"
        work = p.dir / folder / shot["id"] / "critic" / f"keyframe_a{attempt['n']}"
        work.mkdir(parents=True, exist_ok=True)
        desc = (shot.get("description") or shot["title"]).strip()
        is_clip = shot.get("kind") in ("video", "lipsync")
        ctx = {"shot_description": desc, "prompt": attempt["prompt"], "style": p.data["plan"].get("style") or "(none given)",
               "still_note": (
                   "IMPORTANT: this image is only the OPENING FRAME of a video clip. Actions that unfold over time (lifting, walking, turning, speaking, camera moves) "
                   f"are NOT expected to be finished in a single still — the clip is checked separately. The motion that will follow is: \"{shot.get('motion_prompt', '')}\". "
                   "Judge the STARTING STATE: the right subject(s), setting, props, framing, lighting and a pose from which that action can begin. Fail only for a "
                   "missing/wrong subject, setting or prop, wrong framing/lighting, or a pose that contradicts the action (for example the action is already finished).")
                   if is_clip else "This image is a final still: judge it as the finished picture."}
        checks: list[dict] = []

        # 2a anatomy — image only, so the critic cannot be primed; full image + tight crop per subject, separate calls, merged
        res = await self.anatomy_keyframe(img, ctx, work)
        checks.append(res)
        if res["verdict"] == "fail":
            return self._finish(checks, res, work, "keyframe", attempt)

        # 2b prompt adherence
        res = await self._stage_step(checks, "kf_adherence", [(img, "the generated keyframe")], ctx, work)
        if res["verdict"] == "fail":
            return self._finish(checks, res, work, "keyframe", attempt)

        # 2c character / location / prop consistency — one call per reference, always shown next to the new image
        ref_files = attempt.get("ref_files")
        if ref_files is None:
            ref_files = [a["path"] for a in (p.asset(r) for r in shot.get("refs", [])) if a]
        labels = attempt.get("ref_labels") or []
        for i, rel in enumerate(ref_files[:3]):
            label = labels[i] if i < len(labels) else "reference"
            kind = re.search(r"\((character|location|prop)\)", label)
            attrs = ATTRIBUTES[kind.group(1)] if kind else ATTRIBUTES["reference"]
            res = await self._stage_step(checks, "kf_consistency", [(p.abs(rel), f"A = reference: {label}"), (img, "B = the new keyframe")],
                                         {**ctx, "reference_label": label, "attributes": attrs}, work)
            res["check"] = f"kf_consistency[{label}]"
            if res["verdict"] == "fail":
                return self._finish(checks, res, work, "keyframe", attempt)

        # 2c' style — against the art direction (and the first reference, if any)
        style_ref = ref_files[0] if ref_files else attempt.get("style_ref")  # a fallback model's output is compared with the look's approved reference
        if cfg.critic_style_check and (p.data["plan"].get("style") or style_ref):
            imgs = ([(p.abs(style_ref), "A = style reference")] if style_ref else []) + [(img, "the new image to judge")]
            res = await self._stage_step(checks, "kf_style", imgs, {**ctx, "style_ref_note": "Image A shows the established look of the film." if style_ref else ""}, work)
            if res["verdict"] == "fail":
                return self._finish(checks, res, work, "keyframe", attempt)

        # 2d technical quality
        res = await self._stage_step(checks, "kf_technical", [img], ctx, work)
        return self._finish(checks, res if res["verdict"] == "fail" else None, work, "keyframe", attempt)

    # ================================================================== STAGE 3: clips
    async def review_video(self, p: Project, shot: dict, attempt: dict) -> dict:
        cfg = self.app.cfg
        clip = p.abs(attempt["file"])
        work = p.dir / "shots" / shot["id"] / "critic" / f"video_a{attempt['n']}"
        work.mkdir(parents=True, exist_ok=True)
        frames, dur = await media.sample_frames_labeled(clip, work, cfg.review_frames, cfg.review_max_side)
        if len(frames) < 2:
            c = self.normalize({"check": "vid_frames", "description": "", "verdict": "fail", "confidence": 1,
                                "findings": [{"item": "video", "expected": "readable clip", "observed": "could not decode frames", "location": "whole clip",
                                              "frame": 0, "severity": "critical"}], "fix": "regenerate the clip with a new seed"}, "vid_frames")
            return self._finish([c], c, work, "video", attempt)
        files = [f for f, _ in frames]
        labelled = [(f, f"Frame {i} (t={t:.2f}s{', FIRST' if i == 1 else ', LAST' if i == len(frames) else ''})") for i, (f, t) in enumerate(frames, 1)]
        kf_rel = p.final_file(shot, "keyframe")
        kf = (p.abs(kf_rel), "approved KEYFRAME this clip was generated from") if kf_rel else None
        refs = []
        for eid in shot.get("entities", [])[:2]:
            e = p.entity(eid)
            rel = p.entity_image(e) if e else None
            if rel:
                refs.append((p.abs(rel), f"REFERENCE of {e['name']} ({e['entity_type']})"))
        prompt = attempt["prompt"]
        ctx = {"n": len(frames), "shot_description": (shot.get("description") or shot["title"]).strip(), "prompt": prompt,
               "lipsync_note": LIPSYNC_NOTE if shot["kind"] == "lipsync" else "",
               "camera_expectation": f"stated in the motion prompt: \"{prompt}\" (if no camera movement is mentioned, expect a steady/locked-off camera)"}
        wanted = [c for c in cfg.critic_video_checks]
        checks: list[dict] = []
        plan = {
            "anatomy": ("vid_anatomy", labelled, files),
            "start_match": ("vid_start_match", ([kf] if kf else []) + [labelled[0]], None),
            "identity": ("vid_identity", ([kf] if kf else []) + refs + labelled, files),
            "motion": ("vid_motion", labelled, files),
            "morphing": ("vid_morphing", labelled, files),
            "camera": ("vid_camera", labelled, files),
        }
        for key in ("anatomy", "start_match", "identity", "motion", "morphing", "camera"):
            if key not in wanted or (key == "start_match" and not kf):
                continue
            name, imgs, fr = plan[key]
            res = await self._stage_step(checks, name, imgs, ctx, work, fr)
            if res["verdict"] == "fail":
                return self._finish(checks, res, work, "video", attempt)

        # STAGE 4 (per clip): audio content + sync for lip-sync shots, using speech-recognition metadata
        if cfg.critic_audio_checks and shot["kind"] == "lipsync":
            for res in await self._audio_checks(p, shot, attempt, clip, work, frames, ctx):
                checks.append(res)
                if res["verdict"] == "fail":
                    return self._finish(checks, res, work, "video", attempt)
        return self._finish(checks, None, work, "video", attempt)

    # ------------------------------------------------------------------ audio
    async def _transcribe(self, media_path: Path) -> list[dict] | None:
        import asyncio
        cache = media_path.with_suffix(".speech.json")
        if cache.exists():
            return json.loads(cache.read_text())
        py = Path(self.app.cfg.whisper_python)
        if not py.exists():
            return None
        wav = await media.extract_audio(media_path, media_path.with_suffix(".wav"))
        if not wav:
            return []
        out = media_path.with_suffix(".whisper.json")
        proc = await asyncio.create_subprocess_exec(str(py), str(ROOT / "scripts/whisper_cli.py"), str(wav), self.app.cfg.whisper_model, str(out),
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        await proc.communicate()
        if proc.returncode != 0 or not out.exists():
            return None
        segs = json.loads(out.read_text())["segments"]
        cache.write_text(json.dumps(segs))
        return segs

    async def _audio_checks(self, p: Project, shot: dict, attempt: dict, clip: Path, work: Path, frames, ctx) -> list[dict]:
        segs = await self._transcribe(clip)
        if segs is None:
            return []  # no speech recognition available: nothing to check against
        out = []
        a0, a1 = shot.get("audio_start"), shot.get("audio_end")
        master = p.master_audio()
        expected = []
        if master and a0 is not None and a1 is not None:
            for s in master.get("transcript") or []:
                if s["end"] > a0 and s["start"] < a1:
                    expected.append(f"[{max(0, s['start'] - a0):.1f}s–{min(a1, s['end']) - a0:.1f}s] {s['text']}")
        if expected:
            res = await self.run_check("aud_content", [], {**ctx, "expected_text": "\n".join(expected),
                                       "clip_transcript": "\n".join(f"[{s['start']:.1f}s–{s['end']:.1f}s] {s['text']}" for s in segs) or "(no speech detected)"})
            out.append(await self.resolve_unsure(res, "aud_content", [], ctx, work))
        # sync: frames inside speech vs inside silence, labelled with what the audio is doing then
        dur = frames[-1][1] if frames else 0
        speech = [((s["start"] + s["end"]) / 2, "SPEECH") for s in segs[:6]][:3]
        gaps, prev = [], 0.0
        for s in segs + [{"start": dur, "end": dur}]:
            if s["start"] - prev > 0.5:
                gaps.append(((s["start"] + prev) / 2, "SILENCE"))
            prev = s["end"]
        picks = sorted(speech + gaps[:2])
        if speech:
            imgs, lines = [], []
            for t, kind in picks:
                f = work / f"sync_{t:.2f}.jpg"
                from .media import _run
                rc, _, _ = await _run("ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(clip), "-frames:v", "1",
                                      "-vf", f"scale='min({self.app.cfg.review_max_side},iw)':-2", "-q:v", "2", str(f))
                if rc == 0 and f.exists():
                    imgs.append((f, f"t={t:.2f}s — audio: {kind}"))
                    lines.append(f"image {len(imgs)}: t={t:.2f}s audio = {kind}")
            if imgs:
                res = await self.run_check("aud_sync", imgs, {**ctx, "sync_frames": "\n".join(lines)})
                out.append(await self.resolve_unsure(res, "aud_sync", imgs, ctx, work))
        return out

    # ================================================================== bookkeeping shared by keyframe/video
    def _finish(self, checks: list[dict], failed: dict | None, work: Path, stage: str, attempt: dict) -> dict:
        summary = self.summarize(checks, failed)
        try:  # log everything: the full critic JSON of every check lives next to the asset
            (work.parent / f"{stage}_a{attempt['n']}.json").write_text(json.dumps(
                {"attempt": attempt["n"], "prompt": attempt.get("prompt"), "seed": attempt.get("seed"), "workflow": attempt.get("workflow"),
                 "summary": {k: v for k, v in summary.items() if k != "full_checks"}, "checks": summary["full_checks"]}, indent=1))
        except Exception:
            pass
        summary.pop("full_checks", None)
        return summary

    # ================================================================== merge fixes into a revised prompt
    async def merge_fixes(self, stage: str, prompt: str, negative: str, fixes: list[str], supports_negative: bool) -> tuple[str, str]:
        fixes = [f for f in fixes if f]
        if not fixes:
            return prompt, negative
        ctx = {"stage": "keyframe image" if stage == "keyframe" else "video clip", "prompt": prompt, "negative": negative or "(none)",
               "fixes": "\n".join(f"- {f}" for f in fixes),
               "negative_support": ("This render model SUPPORTS a negative prompt." if supports_negative else
                                    "This render model has NO negative prompt, so leave negative_prompt empty and express every correction positively inside the prompt.")}
        raw = await self._call(self.fill((PROMPT_DIR / "merge_fixes.txt").read_text(), ctx), [], MERGE_SCHEMA)
        if raw and str(raw.get("prompt", "")).strip():
            neg = str(raw.get("negative_prompt", "")).strip() if supports_negative else ""
            return raw["prompt"].strip(), ", ".join(dict.fromkeys(x.strip() for x in f"{negative}, {neg}".split(",") if x.strip()))
        return (prompt.rstrip(". ") + ". " + " ".join(fixes))[:2000], negative

    # ================================================================== STAGE 1: storyboard (text only)
    def _shot_list(self, p: Project) -> str:
        lines = []
        for s in p.data["shots"]:
            ents = ", ".join((p.entity(e) or {"name": e})["name"] for e in s.get("entities", [])) or "-"
            aud = f", audio {s['audio_start']}–{s['audio_end']}s" if s.get("audio_start") is not None else ""
            lines.append(f"{s['id']} [{s['kind']}, {s['duration']}s{aud}; entities: {ents}] {s['title']} — {s.get('description', '')}\n"
                         f"    keyframe prompt: {s['keyframe_prompt'][:260]}\n    motion prompt: {s['motion_prompt'][:260]}")
        return "\n".join(lines)

    async def storyboard_review(self, p: Project, pattern: str = "") -> dict:
        user_request = "\n---\n".join(m["content"] for m in p.data["messages"] if m["role"] == "user" and not m.get("hidden"))[:7000]
        ents = "\n".join(f"- {e['name']} ({e['entity_type']}): {e['visual']}" for e in p.data.get("entities", [])) or "(none declared)"
        master = p.master_audio()
        lim = self.app.planner._clip_limits(p)
        ctx = {"user_request": user_request, "shot_list": self._shot_list(p), "entities": ents,
               "limits": f"{lim[0]}–{lim[1]} seconds per clip", "audio_length": f"{master['duration']:.1f}s" if master and master.get("duration") else "none",
               "extra_context": (f"\nEXTRA CONTEXT — failure pattern seen during rendering that may be caused by the storyboard or reference images:\n{pattern}\n" if pattern else "")}
        checks = []
        failed = None
        for name in ("sb_coverage", "sb_continuity", "sb_clarity", "sb_pacing"):
            res = await self.run_check(name, [], ctx)
            if res["verdict"] == "unsure":  # text checks cannot be cropped: one decisive re-ask, then fail
                res = await self.run_check(name, [], {**ctx, "focus_note": "Be DECISIVE: report pass, or located critical findings (shot ids) with evidence."})
                if res["verdict"] == "unsure":
                    res["verdict"] = "pass" if not res["critical"] and not res["unsure"] and not res["parse_error"] else "fail"
            checks.append(res)
            if res["verdict"] == "fail" and failed is None:
                failed = res
        summary = self.summarize(checks, None)
        bad = [c for c in checks if c["verdict"] == "fail"]
        summary.update(verdict="fail" if bad else "pass", failed_check=bad[0]["check"] if bad else None,
                       fixes=[c["fix"] for c in bad if c["fix"]])
        summary.pop("full_checks", None)
        return summary

    # ================================================================== STAGE 4: continuity across cuts in the assembled movie
    async def final_review(self, p: Project) -> dict:
        shots = sorted(p.data["shots"], key=lambda s: s["order"])
        work = p.dir / "output" / "critic"
        work.mkdir(parents=True, exist_ok=True)
        results = []
        for a, b in zip(shots, shots[1:]):
            shared = [e for e in a.get("entities", []) if e in b.get("entities", [])]
            if not shared:
                continue  # nothing is supposed to persist across this cut
            ra, rb = self._last_frame_src(p, a), self._first_frame_src(p, b)
            if not ra or not rb:
                continue
            fa, fb = work / f"{a['id']}_last.jpg", work / f"{b['id']}_first.jpg"
            if not await self._frame_at(ra, fa, last=True) or not await self._frame_at(rb, fb, last=False):
                continue
            names = ", ".join((p.entity(e) or {"name": e})["name"] for e in shared)
            ctx = {"shot_a": a["id"], "shot_b": b["id"], "desc_a": a.get("description") or a["title"], "desc_b": b.get("description") or b["title"], "shared": names}
            res = await self._stage_step([], "cut_continuity", [(fa, f"last frame of {a['id']}"), (fb, f"first frame of {b['id']}")], ctx, work)
            res["pair"] = [a["id"], b["id"]]
            results.append(res)
        failed = [r for r in results if r["verdict"] == "fail"]
        out = {"t": __import__("time").time(), "cuts_checked": len(results), "failed": [{"pair": r["pair"], "fix": r["fix"], "findings": r["findings"]} for r in failed]}
        p.data["final_review"] = out
        p.save()
        return out

    def _first_frame_src(self, p: Project, s: dict) -> Path | None:
        rel = p.final_file(s, "video") if s["kind"] != "image" else None
        rel = rel or p.final_file(s, "keyframe")
        return p.abs(rel) if rel else None

    _last_frame_src = _first_frame_src

    async def _frame_at(self, src: Path, dest: Path, last: bool) -> bool:
        from .media import _run
        if src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            import shutil
            shutil.copy(src, dest)
            return True
        args = ["ffmpeg", "-y", "-v", "error"] + (["-sseof", "-0.1"] if last else []) + ["-i", str(src), "-frames:v", "1",
                "-vf", f"scale='min({self.app.cfg.review_max_side},iw)':-2", "-q:v", "2", str(dest)]
        rc, _, _ = await _run(*args)
        return rc == 0 and dest.exists()
