"""The generation pipeline: render pending shots in ComfyUI, then reload the big model to review them,
revise prompts for misses, and repeat — stage by stage (keyframes first, then clips)."""
from __future__ import annotations

import asyncio
import random
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from . import continuity, layout, media, videoloras
from .comfy import Comfy, ComfyError
from .config import ASPECTS
from . import registry as reg_mod
from .critic import CONSISTENCY_CHECKS
from .router import fit_resolution
from .store import Project, now, ENTITY_CANVAS, working_prompt

PIPE_STAGES = ("refs", "keyframe", "video")  # refs = character/location/prop reference images, rendered first
from .workflows import Workflow

if TYPE_CHECKING:  # pragma: no cover
    from .app import App


class ComfyDown(RuntimeError):
    """ComfyUI could not be reached. This says nothing about the shot being rendered, so it must not mark shots 'failed' (a later run skips those):
    it aborts the batch and the interrupted shots go back to pending."""


_DOWN = (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError, httpx.RemoteProtocolError, ConnectionError)


def raise_if_down(e: BaseException):
    if isinstance(e, ComfyDown):
        raise e
    if isinstance(e, _DOWN):
        raise ComfyDown(f"lost the connection to ComfyUI ({type(e).__name__}: {e}) - is it running? Unfinished shots stay pending; run again once it is back") from e


class Escalation(Exception):
    """Several shots fail the same consistency check: the cause is probably upstream (storyboard / reference images)."""

    def __init__(self, check: str, shots: list[str]):
        super().__init__(f"{len(shots)} shots failed '{check}'")
        self.check, self.shots = check, shots


class Pipeline:
    def __init__(self, app: "App", project: Project, shot_ids: list[str] | None = None, review: bool = True,
                 stages: tuple[str, ...] = PIPE_STAGES, entity_ids: list[str] | None = None, assemble: bool = True, escalate: bool = True):
        self.app, self.p = app, project
        self.shot_ids = set(shot_ids) if shot_ids else None
        self.review = review and app.cfg.auto_review
        self.stages = stages if "refs" in stages else ("refs",) + tuple(stages)
        self.entity_ids = set(entity_ids) if entity_ids else None
        self.do_escalate = escalate     # gated workflow: nobody is in the chat to re-plan, so keep going to the attempt cap and flag needs_review
        self.do_assemble = assemble     # gated workflow: the movie is assembled only after the user approves it in review
        self.bus = app.bus(project.id)
        self.uploads: dict[str, str] = {}
        self.layout_ok = False
        self.fail_log: dict[str, set] = {}  # consistency check -> shot ids that failed it during this run

    # ------------------------------------------------------------------ helpers
    def emit(self, type_: str, **kw):
        self.bus.emit(type_, **kw)

    def log(self, msg, level="info"):
        self.app.log(msg, level)

    def selected(self, shot) -> bool:
        return self.shot_ids is None or shot["id"] in self.shot_ids

    def applicable(self, shot, stage) -> bool:
        if stage == "video":
            return shot["kind"] in ("video", "lipsync") and shot["stages"]["keyframe"]["status"] == "done"
        if stage == "keyframe" and continuity.keyless(shot):
            return False                                     # made straight from the references: there is no keyframe to draw
        if stage == "keyframe":  # wait until the references this shot is built on are settled (a failed one is skipped)
            for eid in shot.get("entities", []):
                e = self.p.entity(eid)
                if e and e["stages"]["keyframe"]["status"] not in ("done", "failed"):
                    return False
        return True

    def needed_entities(self) -> list[dict]:
        """Entities that must have a reference render: used by the selected shots (or named explicitly), no user picture."""
        used = {eid for s in self.p.data["shots"] if self.selected(s) for eid in s.get("entities", [])}
        if self.entity_ids:
            used |= self.entity_ids
        return [e for e in self.p.data.get("entities", []) if e["id"] in used and not e.get("user_asset")]

    def ref_images(self, shot) -> list[dict]:
        """Ordered reference images for a keyframe: entities (character > location > prop), then the user's own refs."""
        if "entity_type" in shot:
            return []
        p, out, seen = self.p, [], set()
        for eid in shot.get("entities", []):
            e = p.entity(eid)
            rel = p.entity_image(e) if e else None
            if rel and rel not in seen:
                out.append({"label": e["name"], "kind": e["entity_type"], "rel": rel})
                seen.add(rel)
        for r in shot.get("refs", []):
            a = p.asset(r)
            if a and a["path"] not in seen:
                out.append({"label": a["name"], "kind": "reference", "rel": a["path"]})
                seen.add(a["path"])
        cap = max([w.meta.get("max_refs", 0) for w in self.app.workflows.for_stage("keyframe") if not w.problems] or [0])
        return out[:cap]

    @staticmethod
    def ref_preamble(refs: list[dict]) -> str:
        if not refs:
            return ""
        parts = [f"image {i} shows {r['label']}" + (f" (the {r['kind']})" if r["kind"] != "reference" else " (a reference)") for i, r in enumerate(refs, 1)]
        return ("Reference images: " + "; ".join(parts) + ". Keep each referenced character, location and object looking exactly as in its "
                "reference image (same face, hair, clothing, architecture, materials, markings). Scene: ")

    def _stamp_source(self, shot, stage):
        """Remember which keyframe take a clip was made from (the UI shows it, and flags clips whose keyframe has since changed)."""
        if stage != "video" or not shot["stages"]["video"]["attempts"]:
            return
        att, k = shot["stages"]["video"]["attempts"][-1], shot["stages"]["keyframe"]
        if "from_keyframe" not in att and k["attempts"]:
            sel = k["selected"] if k["selected"] is not None else len(k["attempts"]) - 1
            att["from_keyframe"] = k["attempts"][min(max(sel, 0), len(k["attempts"]) - 1)]["n"]
            self.p.save()

    def attempts_used(self, shot, stage) -> int:
        st = shot["stages"][stage]
        return len(st["attempts"]) - st["budget_start"]

    def set_status(self, shot, stage, status):
        shot["stages"][stage]["status"] = status
        self.p.save()
        self.emit("shot", shot=shot["id"], stage=stage, status=status)

    # ------------------------------------------------------------------ main loop
    async def run(self):
        p, app = self.p, self.app
        p.data["phase"] = "generating"
        p.save()
        self.emit("phase", phase="generating", msg="Starting")
        try:
            if not await app.comfy.alive():
                raise RuntimeError(f"ComfyUI is not reachable at {app.cfg.comfy_url}")
            oi = await app.comfy.object_info(refresh=True)
            await app.workflows.validate(oi)
            await self._ensure_look()
            self.layout_ok, why = await layout.available(app, p)
            if not self.layout_ok:
                self.log(f"layout-controlled keyframes unavailable: {why}", "warn")
            for _ in range(30):  # safety bound on revise/regenerate cycles
                did = False
                for stage in self.stages:
                    if await self._cycle(stage):
                        did = True
                        break
                if not did:
                    break
            await self._finish()
        except Escalation as esc:
            await self._escalate(esc.check, esc.shots)
        except asyncio.CancelledError:
            self.log("generation cancelled", "warn")
            await app.comfy.interrupt()
            for s in p.data["shots"] + p.data.get("entities", []):
                for st in s["stages"].values():
                    if st["status"] == "running":
                        st["status"] = "pending"
            p.data["phase"] = "ready"
            p.save()
            self.emit("phase", phase="cancelled", msg="Cancelled")
            raise
        except Exception as e:
            self.log(f"pipeline error: {e}", "error")
            for s_ in p.data["shots"] + p.data.get("entities", []):
                for st in s_["stages"].values():
                    if st["status"] == "running":
                        st["status"] = "pending"
            p.data["phase"] = "ready"
            p.save()
            self.emit("phase", phase="error", msg=str(e))
            raise

    async def _finish(self):
        p = self.p
        shot_stages = [st for st in self.stages if st in ("keyframe", "video")]  # "refs" lives on entities, not shots
        todo = [s for s in p.data["shots"] if self.selected(s) and any(
            s["stages"][st]["status"] not in ("done",) and self.applicable_or_pending(s, st) for st in shot_stages)]
        failed = [s["id"] for s in todo]
        p.data["phase"] = "done" if not failed else "ready"
        p.save()
        try:
            if self.p.data.get("look", {}).get("post"):
                await self.app.vram.to_comfy()
                for s_ in self.p.data["shots"]:
                    if self.selected(s_):
                        await self._post_steps(s_)
        except Exception as e:
            self.log(f"post steps failed: {e}", "warn")
        if not failed and self.do_assemble:
            try:
                await self.assemble()
            except Exception as e:
                self.log(f"assembly failed: {e}", "error")
        if not failed and ("video" in self.stages):
            await self._final_review()
        p.write_manifest()
        self.emit("phase", phase="done" if not failed else "attention",
                  msg="All shots rendered" if not failed else f"Needs attention: {', '.join(failed)}")
        self.emit("project")

    def applicable_or_pending(self, shot, stage) -> bool:
        if stage == "video":
            return shot["kind"] in ("video", "lipsync")
        return True

    async def _cycle(self, stage: str) -> bool:
        p, app, cfg = self.p, self.app, self.app.cfg
        sk = "keyframe" if stage == "refs" else stage  # stage key inside item["stages"]
        if stage == "keyframe":                    # ingredients shots have no keyframe: it counts as done so the clip can follow
            for s_ in p.data["shots"]:
                if self.selected(s_) and continuity.keyless(s_) and s_["stages"]["keyframe"]["status"] != "done":
                    s_["stages"]["keyframe"].update(status="done", skipped=continuity.mode(s_))
                    p.save()
        if stage == "refs":
            items, label = self.needed_entities(), "reference image"
        else:
            items, label = [s for s in p.data["shots"] if self.selected(s) and self.applicable(s, stage)], stage
        todo = [s for s in items if s["stages"][sk]["status"] in ("pending", "retry")]
        unreviewed = [s for s in items if s["stages"][sk]["status"] == "generated"]
        if not todo and not unreviewed:
            return False

        if todo:
            await self._adapt_batch(todo, sk)
            if sk == "keyframe" and p.data.get("look"):  # group by model so each big model loads once per batch
                todo.sort(key=lambda s: (self._route(s, "keyframe")["entry"]["id"], s.get("order", 0)))
            rep = [s for s in todo if sk == "keyframe" and p.data.get("look") and self._route(s, "keyframe").get("strategy") == "replace"]
            lay = [s for s in todo if sk == "keyframe" and p.data.get("look") and s not in rep and self._route(s, "keyframe").get("strategy") == "layout"]
            todo = [s for s in todo if s not in rep and s not in lay]
            self.emit("phase", phase="rendering", msg=f"Rendering {len(todo) + len(rep) + len(lay)} {label}(s) in ComfyUI")
            await app.vram.to_comfy(with_runner=cfg.runner_mode == "always")
            for i, shot in enumerate(todo, 1):
                self.log(f"[{label}] {shot['id']} ({i}/{len(todo)}) — {shot['title']}")
                await self._generate(shot, sk)
                self._stamp_source(shot, sk)
                if shot["stages"][sk]["status"] == "generated":
                    unreviewed.append(shot)
            if rep:
                await self._replace_batch(rep)
                unreviewed += [s for s in rep if s["stages"][sk]["status"] == "generated"]
            if lay:
                await self._layout_batch(lay)
                unreviewed += [s for s in lay if s["stages"][sk]["status"] == "generated"]

        unreviewed = [s for s in unreviewed if s["stages"][sk]["status"] == "generated"]
        if unreviewed:
            if self.review:
                self.emit("phase", phase="reviewing", msg=f"Reviewing {len(unreviewed)} {label}(s)")
                await app.vram.to_planner("review")
                for shot in unreviewed:
                    await self._review(shot, sk)
            else:
                for shot in unreviewed:
                    self.set_status(shot, sk, "done")
        return True

    # ------------------------------------------------------------------ generation
    # ------------------------------------------------------------------ locked look -> workflow
    def _route(self, shot, stage) -> dict | None:
        """With a locked look: which workflow/model renders this keyframe (None = legacy selection)."""
        look = self.p.data.get("look")
        if stage != "keyframe" or not look:
            return None
        router = self.app.router
        refs = self.ref_images(shot)
        n = len(refs)
        graphic = bool(shot.get("graphic")) and n == 0
        st = shot["stages"][stage]
        chain = router.chain(look, n, graphic)
        mid = st.get("route_model") if st.get("route_model") in chain else chain[0]
        models = router.registry()["models"]
        # --- reference strategy: 'direct' = an edit model sees the references; 'replace' = the look model draws the scene, Qwen swaps in the references
        replace_refs = [r for r in refs if r["kind"] in ("character", "prop", "reference")][:2]
        qwen = models.get("qwen_image_edit_2511_fp8mixed")
        qwen_ok = bool(qwen and qwen.get("ready") and qwen.get("workflows", {}).get("edit"))
        mode = shot.get("ref_mode") or st.get("ref_strategy") or self.app.cfg.ref_mode
        native = models.get(look.get("edit_model") or "", {}).get("base") == models.get(look["model"], {}).get("base")
        strategy = "direct"
        if n > 0 and replace_refs and qwen_ok and not graphic:
            strategy = mode if mode in ("direct", "replace") else ("direct" if native else "replace")
        if mode == "layout" and self.layout_ok and layout.location_ref(self.p, shot) and not graphic:
            strategy = "layout"      # placement is decided in code (depth ControlNet), then the references are swapped in
        if strategy in ("replace", "layout"):
            base_entry = models[look["model"]]
            base_wf = self.app.workflows.items.get(base_entry["workflows"]["t2i"])
            edit_n = str(1 + len(replace_refs))
            q_wf = self.app.workflows.items.get(qwen["workflows"]["edit"][edit_n]) if qwen_ok and edit_n in qwen["workflows"]["edit"] else None
            need = (base_wf, q_wf) if replace_refs else (base_wf,)
            for w_ in need:
                if w_ is None or w_.problems:
                    raise RuntimeError(f"{strategy} strategy needs usable workflows (got {w_.name if w_ else 'none'})")
            return {"wf": q_wf or base_wf, "entry": qwen if q_wf else base_entry, "n_refs": n, "graphic": False, "chain": chain, "strategy": strategy,
                    "base_wf": base_wf, "base_entry": base_entry, "replace_refs": replace_refs}
        wf_name, entry = router.workflow_for(look, shot, n, graphic, mid)
        wf = self.app.workflows.items.get(wf_name)
        if wf is None or wf.problems:
            raise RuntimeError(f"workflow {wf_name} for {entry['id']} is not usable: {wf.problems if wf else 'missing'}")
        return {"wf": wf, "entry": entry, "n_refs": n, "graphic": graphic, "chain": chain, "strategy": "direct", "replace_refs": replace_refs}

    def _styled(self, prompt: str, shot=None) -> str:
        """The approved look's prefix/suffix wrap every keyframe prompt (shots only; reference sheets are built with them already)."""
        look = self.p.data.get("look") or {}
        if not look.get("from_look_bible") or (shot is not None and "entity_type" in shot):
            return prompt
        return " ".join(x.strip() for x in (look.get("prefix", ""), prompt, look.get("suffix", "")) if x and x.strip())

    def _look_negative(self) -> str:
        look = self.p.data.get("look") or {}
        return look.get("negative", "") if look.get("from_look_bible") else ""

    def _adapt_ctx(self, shot, refs: list[dict]) -> dict:
        look = self.p.data.get("look") or {}
        return {"title": shot.get("title"), "description": shot.get("description"),
                "art_direction": self.p.data["plan"].get("style") or look.get("project_look"), "look": look.get("project_look"),
                "references": "; ".join(f"image {i} = {r['label']} ({r['kind']})" for i, r in enumerate(refs, 1)) or "none"}

    def _adapt_key(self, entry: dict, shot, refs: list[dict]) -> str:
        return self.app.router.adapt_key(entry["id"], working_prompt(shot) + "|" + self.ref_preamble(refs))

    async def _adapt_batch(self, items: list[dict], sk: str):
        """Rewrite prompts in the chosen model's native style (tags / JSON / edit instruction) while the LLM is loaded."""
        if sk != "keyframe" or not self.p.data.get("look"):
            return
        need = []
        plans = []
        for s in items:
            r = self._route(s, "keyframe")
            if r.get("strategy") == "layout":
                continue                      # planned in _layout_batch, from the location image
            if r.get("strategy") == "replace":
                refs = self.ref_images(s)[: r["wf"].meta.get("max_refs", 0)]
                key = self.app.router.adapt_key("replace:" + r["base_entry"]["id"], working_prompt(s) + "|" + "|".join(x["label"] for x in r["replace_refs"]))
                if key not in s.setdefault("adapted", {}):
                    plans.append((s, r, key))
                continue
            if r["entry"]["prompt_style"] == "natural_language_detailed":
                continue
            refs = self.ref_images(s)[: r["wf"].meta.get("max_refs", 0)]
            key = self._adapt_key(r["entry"], s, refs)
            if key not in s.setdefault("adapted", {}):
                need.append((s, r["entry"], key, refs))
        if not need and not plans:
            return
        await self.app.vram.to_planner("prompt adaptation")
        for s, r, key in plans:  # replace strategy: plan scene prompt + Qwen instruction, then put the scene prompt in the look model's native style
            self.emit("phase", phase="reviewing", msg=f"Planning reference replacement for {s['id']}")
            ents = {e["name"]: e for e in (self.p.entity(i) for i in s.get("entities", [])) if e}
            reps = [{**rr, "visual": (ents.get(rr["label"]) or {}).get("visual", "")} for rr in r["replace_refs"]]
            locs = [e for e in ents.values() if e["entity_type"] == "location"]
            plan = await self.app.router.plan_replace({**s, "keyframe_prompt": working_prompt(s)}, r["base_entry"], reps, locs, self.p.data["plan"].get("style", ""))
            base = await self.app.router.adapt_prompt(r["base_entry"], plan["scene_prompt"], self._adapt_ctx(s, []))
            s["adapted"][key] = {"swaps": plan["swaps"], "scene_prompt": base["prompt"], "scene_negative": base.get("negative", ""), "scene_raw": plan["scene_prompt"]}
            self.p.save()
        if need:
            self.emit("phase", phase="reviewing", msg=f"Adapting {len(need)} prompt(s) to the model's style")
        for s, entry, key, refs in need:
            base = self._styled(working_prompt(s), s)
            s["adapted"][key] = await self.app.router.adapt_prompt(entry, (self.ref_preamble(refs) + base) if refs else base, self._adapt_ctx(s, refs))
            self.p.save()

    async def _ensure_look(self):
        """Choose ONE look (model + LoRAs) for the project before any image is made, and lock it."""
        p, app = self.p, self.app
        if p.data.get("look") or not app.cfg.auto_route or not p.data["shots"]:
            return
        if any(it["stages"]["keyframe"]["attempts"] for it in p.data["shots"] + p.data.get("entities", [])):
            app.router.legacy_look(p)  # already has renders: keep the model they were made with
            self.log("project already has images — keeping its Flux 2 Klein look (use Re-route to change)")
            return
        self.emit("phase", phase="planner", msg="Choosing the image model for this project")
        await app.vram.to_planner("routing")
        look = await app.router.route(p, p.data.get("look_hint", ""))
        self.log(f"look locked: {look['project_look']} → {look['model']} + {[l['name'] for l in look['loras']] or 'no LoRAs'} (fallbacks {look['fallbacks']}) — {look['reason']}")
        self.emit("look", look=look["model"])
        self.emit("project")

    def _pick_candidates(self, shot, stage, end_image: bool = False) -> tuple[list[Workflow], dict]:
        lib = self.app.workflows
        extra: dict = {}
        wfs = [w for w in lib.for_stage(stage) if not w.problems and not (stage == "keyframe" and w.meta.get("image_workflow"))]
        if stage == "video":                    # workflows that need a second (end) picture are only used by shots that have one (continuity.py)
            wfs = [w for w in wfs if not w.meta.get("end_image")] + ([w for w in wfs if w.meta.get("end_image")] if end_image else [])
        if stage == "keyframe":
            routed = self._route(shot, stage)
            if routed:
                return [routed["wf"]], {"refs": routed["wf"].meta.get("max_refs", 0), "route": routed}
            n = len(self.ref_images(shot))
            usable = [w for w in wfs if w.meta.get("min_refs", 0) <= n]
            if not usable:
                raise RuntimeError("no usable keyframe workflow (check the Workflows tab for missing models)")
            target = max(w.meta.get("max_refs", 0) for w in usable)
            cands = [w for w in usable if w.meta.get("max_refs", 0) == target]
            extra["refs"] = target
            return cands, extra
        audio = self.p.master_audio()
        sp = shot.get("speech") or {}
        speech_file = sp.get("file") if sp.get("on_screen") and sp.get("file") and self.p.abs(sp["file"]).exists() else None     # the approved speech for an on-screen speaker
        want_lip = shot["kind"] == "lipsync" and (bool(speech_file) or (audio and shot.get("audio_start") is not None and shot.get("audio_end") is not None))
        fam = shot.get("video_family") or self.p.data["settings"].get("video_family") or self.app.cfg.video_family
        in_fam = [w for w in wfs if (w.meta.get("family") or w.name) == fam]
        cands = [w for w in in_fam if w.lipsync == bool(want_lip)]
        if not cands:  # chosen model family cannot do this job (e.g. no lip-sync, or not installed): use any family that can
            cands = [w for w in wfs if w.lipsync == bool(want_lip)]
            if cands:
                self.log(f"{shot['id']}: video model '{fam}' has no {'lip-sync ' if want_lip else ''}workflow available — using {cands[0].name}", "warn")
        if not cands and want_lip:
            self.log(f"{shot['id']}: no lip-sync workflow available — falling back to plain image-to-video", "warn")
            cands = [w for w in in_fam or wfs if not w.lipsync]
        if not cands:
            raise RuntimeError("no usable video workflow (check the Workflows tab for missing models)")
        extra["audio"] = (({"path": speech_file, "speech": True} if speech_file else audio) if want_lip and cands[0].lipsync else None)
        return cands, extra

    async def _replace_batch(self, shots: list[dict]):
        """Replace strategy for a batch of shots, in phases so each big model loads once:
          1. (ComfyUI)  the look model draws every scene with generic stand-ins
          2. (critic)   for each reference: does the scene's subject ALREADY match it?  yes -> leave the scene alone
          3. (ComfyUI)  Qwen Image Edit swaps in ONLY the references that did not match
        The finished keyframes then go through the normal full critic review."""
        p, app, cfg = self.p, self.app, self.app.cfg
        jobs: dict[str, dict] = {}
        for i, s in enumerate(shots, 1):
            st = s["stages"]["keyframe"]
            route = self._route(s, "keyframe")
            refs = route["replace_refs"]
            plan = s.get("adapted", {}).get(app.router.adapt_key("replace:" + route["base_entry"]["id"], working_prompt(s) + "|" + "|".join(x["label"] for x in refs)))
            n, seed = len(st["attempts"]) + 1, random.randint(0, 2**48)
            self.set_status(s, "keyframe", "running")
            self.log(f"[keyframe] {s['id']} ({i}/{len(shots)}) — scene by {route['base_entry']['id']}, references to check: {', '.join(r['label'] for r in refs)}")
            try:
                t0 = time.time()
                rel = await self._render_scene(s, route, plan, n, seed)
                jobs[s["id"]] = {"s": s, "route": route, "refs": refs, "plan": plan, "n": n, "seed": seed, "scene": rel, "t0": t0, "swap": list(refs)}
            except asyncio.CancelledError:
                raise
            except Exception as e:
                raise_if_down(e)
                self._fail_attempt(s, n, route, str(e))
        await self._swap_and_record(jobs, "replace")

    async def _swap_and_record(self, jobs: dict[str, dict], strategy: str):
        """Shared tail of the replace and layout strategies: the critic decides which references must be swapped in, the edit model swaps only those,
        and each result is recorded as an attempt for the normal critic review."""
        p, app, cfg = self.p, self.app, self.app.cfg
        if not jobs:
            return
        # ---- 2. the critic decides what (if anything) must be swapped
        if cfg.swap_precheck and await app.ollama.has_vision(cfg.planner_model):
            self.emit("phase", phase="reviewing", msg="Checking which subjects already match their references")
            await app.vram.to_planner("swap check")
            for j in jobs.values():
                if not j["refs"]:
                    j["swap"], j["check"] = [], []
                    continue
                res = await app.critic.swap_check(p, j["s"], j["scene"], j["refs"])
                j["swap"] = [r for r, c in zip(j["refs"], res) if c["needs_swap"]]
                j["check"] = res
                keep = [c["label"] for c in res if not c["needs_swap"]]
                self.log(f"{j['s']['id']}: swap check — " + ("already matches, no edit needed" if not j["swap"] else
                         f"swap {', '.join(r['label'] for r in j['swap'])}" + (f"; keep {', '.join(keep)}" if keep else "")))
        # ---- 3. swap only what needs swapping
        if any(j["swap"] for j in jobs.values()):
            self.emit("phase", phase="rendering", msg="Swapping in references with Qwen Image Edit")
            await app.vram.to_comfy()
        for j in jobs.values():
            s, route, st = j["s"], j["route"], j["s"]["stages"]["keyframe"]
            final_rel, swapped = j["scene"], []
            try:
                if j["swap"]:
                    final_rel = await self._render_swap(s, j, route)
                    swapped = [r["label"] for r in j["swap"]]
                else:  # the scene already looks like the references: it IS the keyframe
                    final_rel = f"shots/{s['id']}/keyframe_a{j['n']}.png"
                    import shutil
                    shutil.copy(p.dir / j["scene"], p.dir / final_rel)
                thumb = await media.make_thumb(p.dir / final_rel, p.dir / f"shots/{s['id']}/keyframe_a{j['n']}_thumb.jpg")
                look = p.data["look"]
                att = {"n": j["n"], "prompt": ((j.get("layout") or {}).get("plan") or {}).get("scene_prompt") or s["keyframe_prompt"], "workflow": (route["wf"].name if swapped else route["base_wf"].name), "seed": j["seed"], "file": final_rel,
                       "thumb": f"shots/{s['id']}/keyframe_a{j['n']}_thumb.jpg" if thumb else None,
                       "ref_files": [r["rel"] for r in j["refs"]], "ref_labels": [f"{r['label']} ({r['kind']})" for r in j["refs"]],
                       "sent_prompt": (j["plan"] or {}).get("scene_prompt"), "model_id": route["base_entry"]["id"], "loras": self.app.router.loras_for(look, route["base_entry"]) or None,
                       "negative": st.get("negative") or None, "strategy": strategy, "base_file": j["scene"], "layout": j.get("layout"), "swapped": swapped, "swap_instruction": j.get("instruction"),
                       "swap_check": [{k: v for k, v in c.items() if k != "rel"} for c in j.get("check", [])] or None,
                       "t": now(), "render_s": round(time.time() - j["t0"], 1), "review": None, "error": None}
                st["attempts"].append(att)
                st["selected"] = None
                v = s["stages"]["video"]
                if v["status"] in ("done", "generated", "retry"):
                    v["status"] = "pending"
                    v["budget_start"] = len(v["attempts"])
                self.set_status(s, "keyframe", "generated")
                self.emit("attempt", shot=s["id"], stage="keyframe", n=j["n"])
            except asyncio.CancelledError:
                raise
            except Exception as e:
                raise_if_down(e)
                self._fail_attempt(s, j["n"], route, str(e))

    async def _layout_batch(self, shots: list[dict]):
        """Layout strategy in phases so each big model loads once: (planner) place the subjects on the location image -> (ComfyUI) depth ControlNet
        render + restyle with the look model -> shared swap tail (critic pre-check, edit model swaps in the exact reference characters)."""
        p, app = self.p, self.app
        look = p.data["look"]
        plans: dict[str, dict] = {}
        await app.vram.to_planner("layout")
        for s in shots:
            self.emit("phase", phase="reviewing", msg=f"Planning the layout of {s['id']}")
            try:
                plans[s["id"]] = await layout.plan(app, p, s)
                s["layout_plan"] = plans[s["id"]]
                self.log(f"{s['id']}: layout — " + "; ".join(f"{x['entity_id']} {x.get('relation', 'free')} '{x.get('anchor', '')}' -> x={x['cx']:.2f}, feet y={x['feet_y']:.2f}, height {x['height']:.2f}" + ("" if x.get("snapped_to") else " (unsnapped)") for x in plans[s["id"]]["subjects"]))
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                self._fail_attempt(s, len(s["stages"]["keyframe"]["attempts"]) + 1, self._route(s, "keyframe"), f"layout planning failed: {e}")
        p.save()
        todo = [s for s in shots if s["id"] in plans]
        if not todo:
            return
        jobs: dict[str, dict] = {}
        pending = list(todo)
        recount = 3                    # re-renders allowed when the subject count or position in the picture does not match the layout
        for rnd in range(recount + 1):
            self.emit("phase", phase="rendering", msg=f"Rendering {len(pending)} layout-controlled keyframe(s)" + (f" (redo {rnd}: subject count)" if rnd else ""))
            await app.vram.to_comfy()
            for i, s in enumerate(pending, 1):
                st = s["stages"]["keyframe"]
                route = self._route(s, "keyframe")
                n, seed = len(st["attempts"]) + 1, random.randint(0, 2**48)
                self.set_status(s, "keyframe", "running")
                self.log(f"[keyframe] {s['id']} ({i}/{len(pending)}) — layout-controlled scene (depth ControlNet, then {route['base_entry']['id']} restyle)")
                try:
                    t0 = time.time()
                    prompt = self._styled(plans[s["id"]]["scene_prompt"], s)
                    prog = lambda pr, s=s: self.emit("progress", shot=s["id"], stage="keyframe", value=pr.get("value", 0), max=pr.get("max", 0))
                    rel, detail = await layout.render(app, p, s, plans[s["id"]], look, route["base_entry"], n, seed, prompt, prog)
                    refs = route["replace_refs"]
                    jobs[s["id"]] = {"s": s, "route": route, "refs": refs, "plan": {"scene_prompt": prompt, "swaps": {}}, "n": n, "seed": seed, "scene": rel, "t0": jobs.get(s["id"], {}).get("t0", t0),
                                     "swap": list(refs), "layout": {**detail, "plan": plans[s["id"]], "redo": rnd}}
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001
                    raise_if_down(e)
                    jobs.pop(s["id"], None)
                    self._fail_attempt(s, n, route, str(e))
            pending = []
            ready = [j for j in jobs.values() if j["layout"]["redo"] == rnd]
            if not ready or not await app.ollama.has_vision(app.cfg.planner_model):
                break
            await app.vram.to_planner("subject count")
            for j in ready:
                chk = await layout.count_check(app, p, j["scene"], j["layout"]["plan"])
                j["layout"]["count"] = chk
                if not chk["ok"]:
                    self.log(f"{j['s']['id']}: layout expects {chk['expected']} but the render shows {chk['found']}" + (" — rendering again with a new seed" if rnd < recount else " — keeping it, the critic will flag it"), "warn")
                    if rnd < recount:
                        pending.append(j["s"])
                    continue
                pl = await layout.placement_check(app, p, j["scene"], j["layout"]["plan"])
                j["layout"]["placement"] = pl
                if not pl["ok"]:
                    off = ", ".join("%s dx=%+.2f dy=%+.2f" % (e["entity_id"], e["dx"], e["dy"]) for e in pl["errors"] if not e["ok"])
                    self.log(f"{j['s']['id']}: subject landed away from its planned spot ({off})"
                             + (" — rendering again with a new seed" if rnd < recount else " — keeping it, the critic will flag it"), "warn")
                    if rnd < recount:
                        pending.append(j["s"])
            if not pending:
                break
        if jobs:
            await self._swap_and_record(jobs, "layout")

    def _fail_attempt(self, shot, n: int, route, error: str):
        st = shot["stages"]["keyframe"]
        self.log(f"{shot['id']} keyframe failed: {error}", "error")
        st["attempts"].append({"n": n, "prompt": shot["keyframe_prompt"], "workflow": route["wf"].name, "file": None, "thumb": None, "t": now(), "review": None, "error": error})
        st["selected"] = None
        self.set_status(shot, "keyframe", "failed")
        self.emit("attempt", shot=shot["id"], stage="keyframe", n=n)

    async def _render_swap(self, shot, j: dict, route) -> str:
        """Qwen Image Edit: image 1 = the scene, image 2/3 = ONLY the references that did not match yet."""
        p, app = self.p, self.app
        k = len(j["swap"])
        wf = app.workflows.items[route["entry"]["workflows"]["edit"][str(1 + k)]]
        swaps = (j["plan"] or {}).get("swaps", {})
        parts = [swaps.get(r["label"], "Replace the corresponding subject in image 1 with " + r["label"] + " from {img}").replace("{img}", f"image {i}") for i, r in enumerate(j["swap"], 2)]
        keep = "Keep the pose, composition, lighting, background and art style of image 1 exactly unchanged" + (
            f"; leave {', '.join(c['label'] for c in j.get('check', []) if not c['needs_swap'])} as it is" if any(not c["needs_swap"] for c in j.get("check", [])) else "") + "."
        w_px, h_px = p.canvas()
        vals: dict = {"prompt": " ".join(parts) + " " + keep, "width": w_px, "height": h_px, "seed": j["seed"], "ref1": await self._upload(p.abs(j["scene"]))}
        for i, r in enumerate(j["swap"], 2):
            vals[f"ref{i}"] = await self._upload(p.abs(r["rel"]))
        pid = await app.comfy.queue(wf.fill(vals))
        hist = await app.comfy.wait(pid, lambda pr: self.emit("progress", shot=shot["id"], stage="keyframe", value=pr.get("value", 0), max=pr.get("max", 0)))
        item = Comfy.pick_output(hist, wf.meta.get("output"))
        rel = f"shots/{shot['id']}/keyframe_a{j['n']}{Path(item['filename']).suffix or '.png'}"
        await app.comfy.download(item, p.dir / rel)
        j["instruction"] = vals["prompt"]
        return rel

    async def _render_scene(self, shot, route, plan, n: int, seed: int) -> str:
        """Replace strategy, step 1: render the scene with the LOOK model (its LoRAs/settings); returns the project-relative file."""
        p, app = self.p, self.app
        look = p.data["look"]
        wf, entry = route["base_wf"], route["base_entry"]
        w_px, h_px = fit_resolution(p.canvas(), entry["defaults"].get("resolution", "1280x704"))
        prompt = self._styled((plan or {}).get("scene_prompt") or working_prompt(shot), shot)
        st = shot["stages"]["keyframe"]
        vals: dict = {"prompt": prompt, "width": w_px, "height": h_px, "seed": seed}
        if "negative" in wf.meta.get("params", {}):
            vals["negative"] = ", ".join(x for x in ((plan or {}).get("scene_negative", ""), self._look_negative(), st.get("negative", "")) if x)
        base_settings = look["settings"] if entry["id"] == look["model"] else entry["defaults"]
        for k in ("steps", "cfg", "guidance", "sampler", "scheduler"):
            if base_settings.get(k) is not None:
                vals[k] = base_settings[k]
        if wf.meta.get("model_param") == "ckpt":
            vals["ckpt"] = entry["path"].split("/", 1)[1]
        ls = app.router.loras_for(look, entry)
        if ls and wf.meta.get("lora"):
            vals["loras"] = ls
        pid = await app.comfy.queue(wf.fill(vals))
        hist = await app.comfy.wait(pid, lambda pr: self.emit("progress", shot=shot["id"], stage="keyframe", value=pr.get("value", 0), max=pr.get("max", 0)))
        item = Comfy.pick_output(hist, wf.meta.get("output"))
        rel = f"shots/{shot['id']}/keyframe_a{n}_base{Path(item['filename']).suffix or '.png'}"
        await app.comfy.download(item, p.dir / rel)
        return rel

    def _style_ref(self, shot) -> str | None:
        """First approved keyframe of another shot: the look's visual reference when a fallback model is used."""
        for s in self.p.data["shots"]:
            if s["id"] != shot["id"] and s["stages"]["keyframe"]["status"] == "done":
                f = self.p.final_file(s, "keyframe")
                if f:
                    return f
        return None

    async def _upload(self, rel_or_abs: Path) -> str:
        key = str(rel_or_abs)
        if key not in self.uploads:
            # one folder per shot/asset-dir: keyframe_a1.png exists in every shot, so names alone would collide
            self.uploads[key] = await self.app.comfy.upload(rel_or_abs, subfolder=f"orchestrator/{self.p.id}/{rel_or_abs.parent.name}")
        return self.uploads[key]

    async def _generate(self, shot, stage: str):
        p, app = self.p, self.app
        if stage == "video" and continuity.mode(shot) != "single":
            return await continuity.generate(self, shot)         # a longer shot / one that ends on a chosen picture
        st = shot["stages"][stage]
        is_ent = "entity_type" in shot
        w_px, h_px = (ENTITY_CANVAS.get(shot["entity_type"]) or p.canvas()) if is_ent else p.canvas()
        folder = "entities" if is_ent else "shots"
        cands, extra = self._pick_candidates(shot, stage)
        wf = await app.runner.pick_workflow(shot, stage, cands)
        route = extra.get("route")
        entry = route["entry"] if route else None
        look = p.data.get("look")
        if route and route["n_refs"] == 0:  # text-to-image: use the model's preferred pixel budget at the project's aspect ratio
            w_px, h_px = fit_resolution((w_px, h_px), entry["defaults"].get("resolution", f"{w_px}x{h_px}"))
        prompt = working_prompt(shot, stage)
        if stage == "video" and not prompt.strip():
            prompt = shot["description"] or shot["title"]
        if stage == "keyframe":
            prompt = self._styled(prompt, shot)
        ref_list = self.ref_images(shot)[: extra.get("refs", 0)] if stage == "keyframe" else []
        if route and route.get("strategy") in ("replace", "layout"):
            raise RuntimeError(f"shots using the {route['strategy']} strategy are rendered by _{route['strategy']}_batch")
        sent_prompt = self.ref_preamble(ref_list) + prompt if ref_list else prompt
        adapted_negative = ""
        if route:
            ad = shot.get("adapted", {}).get(self._adapt_key(entry, shot, ref_list))
            if ad:
                sent_prompt, adapted_negative = ad["prompt"], ad.get("negative", "")
        if wf.meta.get("ref_style") == "flux3":      # Flux 3 names its references <ref_image_0>, <ref_image_1> ... (0-based) instead of "image 1"
            sent_prompt = re.sub(r"\b[Ii]mage (\d+)\b", lambda m: f"<ref_image_{int(m[1]) - 1}>", sent_prompt)
        n = len(st["attempts"]) + 1
        self.set_status(shot, stage, "running")
        error = None
        for inner in range(1, 4):  # runner may retry transient failures with new seed / smaller canvas
            seed = random.randint(0, 2**48)
            try:
                vals: dict = {"prompt": sent_prompt, "width": w_px, "height": h_px, "seed": seed}
                if "negative" in wf.meta.get("params", {}):  # critic fixes like "two tails, extra limbs" accumulate here
                    vals["negative"] = ", ".join(x for x in (wf.meta.get("negative_base", ""), self._look_negative(), adapted_negative, st.get("negative", "")) if x)
                if route:
                    base_settings = look["settings"] if entry["id"] == look["model"] else entry["defaults"]
                    for k in ("steps", "cfg", "guidance", "sampler", "scheduler"):
                        if base_settings.get(k) is not None:
                            vals[k] = base_settings[k]
                    if wf.meta.get("model_param") == "ckpt":
                        vals["ckpt"] = entry["path"].split("/", 1)[1]
                    ls = self.app.router.loras_for(look, entry)
                    if ls and wf.meta.get("lora"):
                        vals["loras"] = ls
                if stage == "keyframe":
                    for i, r in enumerate(ref_list, 1):
                        vals[f"ref{i}"] = await self._upload(p.abs(r["rel"]))
                else:
                    kf = p.final_file(shot, "keyframe")
                    vals["image"] = await self._upload(p.abs(kf))
                    if wf.lipsync and extra.get("audio"):
                        a = extra["audio"]
                        vals["audio"] = await self._upload(p.abs(a["path"]))
                        if a.get("speech"):          # generated speech: the file is exactly this shot's speech, so it starts at 0 and the clip is as long as the shot
                            vals["audio_start"] = 0.0
                            vals["duration"] = float(shot["duration"])
                        else:
                            vals["audio_start"] = float(shot["audio_start"])
                            vals["duration"] = float(shot["audio_end"]) - float(shot["audio_start"])
                    else:
                        vals["duration"] = float(shot["duration"])
                    video_loras = videoloras.apply(app, p, shot, wf, vals, self.log)
                graph = wf.fill(vals)
                t0 = time.time()
                pid = await app.comfy.queue(graph)
                last = [0.0]

                def on_prog(pr, shot=shot, stage=stage):
                    if time.time() - last[0] > 0.4:
                        last[0] = time.time()
                        self.emit("progress", shot=shot["id"], stage=stage, value=pr.get("value", 0), max=pr.get("max", 0))
                hist = await app.comfy.wait(pid, on_prog)
                item = Comfy.pick_output(hist, wf.meta.get("output"))
                ext = Path(item["filename"]).suffix or (".png" if stage == "keyframe" else ".mp4")
                rel = f"{folder}/{shot['id']}/{stage}_a{n}{ext}"
                await app.comfy.download(item, p.dir / rel)
                thumb = await media.make_thumb(p.dir / rel, p.dir / f"{folder}/{shot['id']}/{stage}_a{n}_thumb.jpg")
                att = {"n": n, "prompt": prompt, "workflow": wf.name, "seed": seed, "file": rel,
                       "thumb": f"{folder}/{shot['id']}/{stage}_a{n}_thumb.jpg" if thumb else None,
                       "ref_files": [r["rel"] for r in ref_list], "ref_labels": [f"{r['label']} ({r['kind']})" for r in ref_list],
                       "sent_prompt": sent_prompt if (ref_list or route) else None,
                       "model_id": entry["id"] if entry else None, "loras": (vals.get("loras") if route else None) if stage == "keyframe" else (video_loras or None),
                       "resolution": f"{w_px}x{h_px}" if route else None,
                       "style_ref": self._style_ref(shot) if (route and look and entry["id"] != look["model"] and entry["id"] != look.get("edit_model")) else None,
                       "negative": st.get("negative") or None,
                       "strategy": "direct" if (route and ref_list) else None,
                       "t": now(), "render_s": round(time.time() - t0, 1), "review": None, "error": None}
                st["attempts"].append(att)
                st["selected"] = None
                if stage == "keyframe":  # a clip made from an older keyframe is stale
                    v = shot["stages"]["video"]
                    if v["status"] in ("done", "generated", "retry"):
                        v["status"] = "pending"
                        v["budget_start"] = len(v["attempts"])
                    if not is_ent:                  # ...and so is a clip that was made to END on this picture
                        for d_ in continuity.dependents(p, shot):
                            dv = d_["stages"]["video"]
                            if dv["status"] in ("done", "generated", "retry"):
                                dv["status"] = "pending"
                                dv["budget_start"] = len(dv["attempts"])
                self.set_status(shot, stage, "generated")
                self.emit("attempt", shot=shot["id"], stage=stage, n=n)
                return
            except asyncio.CancelledError:
                raise
            except Exception as e:
                raise_if_down(e)
                error = str(e)
                self.log(f"{shot['id']} {stage} failed: {error}", "error")
                decision = await app.runner.triage(error, inner, (w_px, h_px))
                self.log(f"runner decision: {decision['action']} — {decision['reason']}")
                if decision["action"] == "give_up" or inner >= 3:
                    break
                if decision["action"] == "retry_smaller":
                    w_px, h_px = max(512, int(w_px * 0.75) // 32 * 32), max(512, int(h_px * 0.75) // 32 * 32)
                    await app.comfy.free(True, True)
                    await asyncio.sleep(3)
        st["attempts"].append({"n": n, "prompt": prompt, "workflow": wf.name, "file": None, "thumb": None, "t": now(),
                               "review": None, "error": error})
        st["selected"] = None
        self.set_status(shot, stage, "failed")
        self.emit("attempt", shot=shot["id"], stage=stage, n=n)

    # ------------------------------------------------------------------ review
    async def _review(self, shot, stage: str):
        """Run the critic on the newest attempt; feed its fixes into the next attempt, or settle on the best one."""
        p, app, cfg = self.p, self.app, self.app.cfg
        st = shot["stages"][stage]
        att = st["attempts"][-1]
        self.emit("shot", shot=shot["id"], stage=stage, status="reviewing")
        if not await app.ollama.has_vision(cfg.planner_model):
            self.log(f"{cfg.planner_model} cannot see images — skipping review of {shot['id']}", "warn")
            att["review"] = {"verdict": "pass", "score": None, "issues": ["not reviewed: model has no vision"], "skipped": True, "critical": 0, "minor": 0}
            self.set_status(shot, stage, "done")
            return
        # an exception here (Ollama down...) propagates: the attempt stays 'generated' and is reviewed on the next run — never silently passed
        v = await (app.critic.review_keyframe(p, shot, att) if stage == "keyframe" else app.critic.review_video(p, shot, att))
        att["review"] = {k: v[k] for k in ("verdict", "score", "issues", "critical", "minor", "failed_check", "fixes", "checks")}
        used = self.attempts_used(shot, stage)
        self.log(f"{shot['id']} {stage} attempt {att['n']}: {v['verdict']}"
                 + (f" at {v['failed_check']} — {'; '.join(v['issues'][:2])}" if v["verdict"] == "fail" else f" ({len(v['checks'])} checks, {v['minor']} minor)"))
        look = p.data.get("look")
        if look and stage == "keyframe" and att.get("model_id"):
            cat = (look.get("attributes") or {}).get("category", "cinematic")
            crit_items = [f["item"] for c in v["checks"] for f in c["findings"] if f["severity"] == "critical"]
            try:
                reg_mod.record_outcome(att["model_id"], cat, v["verdict"] == "pass", crit_items, att.get("render_s"))
            except Exception as e:
                self.log(f"could not record model outcome: {e}", "warn")
        escalate = None
        if v["verdict"] == "fail":
            for c in v["checks"]:
                name = c["check"].split("[")[0]
                if c["verdict"] == "fail" and name in CONSISTENCY_CHECKS:
                    ids = self.fail_log.setdefault(name, set())
                    ids.add(shot["id"])
                    if self.do_escalate and len(ids) >= cfg.escalate_after and not escalate:
                        escalate = Escalation(name, sorted(ids))
        if v["verdict"] == "pass":
            self.set_status(shot, stage, "done")
        elif used >= cfg.max_attempts:
            # out of attempts: keep the attempt with the fewest critical findings (ties: fewest minor) and flag it for a human
            window = [a for a in st["attempts"][st["budget_start"]:] if a.get("file") and a.get("review") and a["review"].get("critical") is not None]
            if window:
                best = min(window, key=lambda a: (a["review"]["critical"], a["review"]["minor"]))
                st["selected"] = st["attempts"].index(best)
            st["unresolved"] = True
            self.log(f"{shot['id']} {stage}: out of attempts — keeping the best result, marked needs_review", "warn")
            self.set_status(shot, stage, "done")
        else:
            wf = app.workflows.items.get(att.get("workflow"))
            key = "keyframe_prompt" if stage == "keyframe" else "motion_prompt"
            # rebuild from the ORIGINAL storyboard text and only this attempt's fixes (never from the previous rewrite), and keep the storyboard text itself untouched
            st.setdefault("original_prompt", shot[key] or att["prompt"])
            new_prompt, new_neg = await app.critic.merge_fixes(stage, st["original_prompt"], st.get("negative", ""), v["fixes"],
                                                               bool(wf and wf.meta.get("params", {}).get("negative")))
            st["working_prompt"] = new_prompt
            st["negative"] = new_neg
            if look and stage == "keyframe" and att.get("model_id"):
                self._maybe_fallback(shot, st, att, look)
            self.set_status(shot, stage, "retry")  # next attempt always draws a fresh random seed
        p.save()
        p.write_manifest()
        self.emit("attempt", shot=shot["id"], stage=stage, n=att["n"])
        if escalate:
            raise escalate

    async def _post_steps(self, shot):
        """Run the look's post steps (upscale / remove_background) on the approved keyframe of a final still."""
        look = self.p.data.get("look")
        if not look or not look.get("post") or shot.get("kind") != "image" or "entity_type" in shot:
            return
        st = shot["stages"]["keyframe"]
        rel = self.p.final_file(shot, "keyframe")
        if not rel:
            return
        post = st.setdefault("post", {})
        for step, wf_name, key in (("upscale", "post_upscale", "upscaled"), ("remove_background", "post_remove_bg", "cutout")):
            wf = self.app.workflows.items.get(wf_name)
            if step not in look["post"] or not wf or wf.problems or (post.get(key) and (self.p.dir / post[key]).exists() and post.get("_src") == rel):
                continue
            try:
                name = await self._upload(self.p.abs(rel))
                pid = await self.app.comfy.queue(wf.fill({"image": name}))
                hist = await self.app.comfy.wait(pid)
                item = Comfy.pick_output(hist, wf.meta["output"])
                dest = f"shots/{shot['id']}/{key}_{Path(rel).stem}.png"
                await self.app.comfy.download(item, self.p.dir / dest)
                post[key], post["_src"] = dest, rel
                self.log(f"{shot['id']}: post step {step} done → {dest}")
            except Exception as e:  # post-processing must never fail the shot
                self.log(f"{shot['id']}: post step {step} failed: {e}", "warn")
        self.p.save()

    def _maybe_fallback(self, shot, st, att, look):
        """After `fallback_after` failures on the same model, switch to the next model in the chain (not just a new seed)."""
        cur = att["model_id"]
        if look and cur == look.get("edit_model") and not self.app.cfg.edit_fallback:
            return      # the chosen reference model keeps going with new seeds: no switch to another model, to 'replace' or to layout
        window = st["attempts"][st["budget_start"]:]
        fails = sum(1 for a in window if a.get("model_id") == cur and (a.get("review") or {}).get("verdict") == "fail")
        if fails < self.app.cfg.fallback_after:
            return
        r = self._route(shot, "keyframe")
        consistency_fail = any(str(c["check"]).startswith(("kf_consistency", "kf_style")) and c["verdict"] == "fail" for c in (att.get("review") or {}).get("checks", []))
        if att.get("strategy") == "direct" and r.get("replace_refs") and consistency_fail and not st.get("ref_strategy"):
            st["ref_strategy"] = "replace"  # direct reference editing keeps drifting: draw the scene with the look model and swap the references in with Qwen
            self.log(f"{shot['id']}: direct reference editing failed {fails}× on consistency — switching to 'replace' (look model draws the scene, Qwen swaps in the references)", "warn")
            return
        adherence_fail = (att.get("review") or {}).get("failed_check", "").startswith("kf_adherence")
        if self.app.cfg.auto_layout and adherence_fail and att.get("strategy") != "layout" and st.get("ref_strategy") != "layout" and self.layout_ok and layout.location_ref(self.p, shot):
            st["ref_strategy"] = "layout"   # the model keeps missing where things go / what state they are in: decide placement in code instead
            self.log(f"{shot['id']}: {fails} failed attempts on shot adherence with {cur} — switching to layout-controlled rendering (depth ControlNet from the location, then restyle and reference swap)", "warn")
            return
        chain = r["chain"]
        nxt = next((m for m in chain[chain.index(cur) + 1:] if m != cur), None) if cur in chain else None
        if nxt:
            st["route_model"] = nxt
            self.log(f"{shot['id']}: {fails} failed attempts with {cur} — switching to fallback {nxt} (prompt is rewritten for it; consistency is checked against the look)", "warn")

    async def _escalate(self, check: str, shot_ids: list[str]):
        """3+ shots fail the same consistency check -> stop, and re-run the storyboard check with the failure pattern as context."""
        p, app = self.p, self.app
        findings = []
        for sid in shot_ids:
            sh = p.shot(sid)
            for stg in ("keyframe", "video"):
                for a in (sh or {}).get("stages", {}).get(stg, {}).get("attempts", [])[-1:]:
                    for c in ((a.get("review") or {}).get("checks") or []):
                        if c["check"].startswith(check) and c["findings"]:
                            f = c["findings"][0]
                            findings.append(f"{sid}: {f['item']} — expected {f['expected']}, observed {f['observed']} ({f['location']})")
        pattern = f"{len(shot_ids)} shots ({', '.join(shot_ids)}) failed the '{check}' check repeatedly:\n" + "\n".join(findings[:10])
        self.log(f"ESCALATION: {pattern.splitlines()[0]} — stopping; re-checking the storyboard", "warn")
        await app.vram.to_planner("escalation")
        rv = await app.critic.storyboard_review(p, pattern)
        p.data["escalation"] = {"check": check, "shots": shot_ids, "pattern": pattern, "storyboard": rv, "t": now()}
        note = (f"🧐 **Critic escalation** — {len(shot_ids)} shots keep failing the *{check}* check, so the problem is probably upstream "
                f"(storyboard or reference images), not the renders. I stopped generating.\n\nPattern:\n{pattern}\n\n"
                + ("Storyboard re-check found: " + "; ".join(rv["issues"][:6]) if rv["issues"] else "The storyboard re-check found no text-level problem — look at the reference images (Cast & sets) next.")
                + "\n\nSuggested fixes: " + "; ".join(rv["fixes"][:4]))
        p.data["messages"].append({"role": "note", "for_model": True, "content": note, "t": now()})
        p.data["phase"] = "ready"
        p.save()
        p.write_manifest()
        self.emit("phase", phase="attention", msg=f"Escalation: {len(shot_ids)} shots fail '{check}' — see chat")
        self.emit("project")

    async def _final_review(self):
        """Stage 4: continuity across cuts of the assembled movie (last frame of a shot vs first frame of the next)."""
        p, app, cfg = self.p, self.app, self.app.cfg
        if not (cfg.final_continuity_review and self.review) or not await app.ollama.has_vision(cfg.planner_model):
            return
        try:
            self.emit("phase", phase="reviewing", msg="Checking continuity across cuts")
            await app.vram.to_planner("final review")
            fr = await app.critic.final_review(p)
        except Exception as e:
            self.log(f"final continuity review failed: {e}", "warn")
            return
        bad = {pair["pair"][1]: pair for pair in fr["failed"]}
        for s_ in p.data["shots"]:
            s_["continuity_flag"] = (bad[s_["id"]]["fix"] or "continuity break at the cut") if s_["id"] in bad else None
        p.save()
        self.log(f"continuity review: {fr['cuts_checked']} cuts checked, {len(bad)} flagged")
        if self.do_escalate and len(bad) >= cfg.escalate_after:
            await self._escalate("cut_continuity", [pair["pair"][1] for pair in fr["failed"]])

    # ------------------------------------------------------------------ assembly
    async def assemble(self):
        await assemble_project(self.app, self.p, self.emit)


async def assemble_project(app: "App", p: Project, emit=lambda *a, **k: None) -> str | None:
    """Build the movie from timeline.json: picture + dialogue / effects / music stems, ducked, loudness-normalised (mix.py). The result is output/final.mp4.
    A song the user supplied becomes the master track when the config says so (final_audio) or when every shot maps onto it."""
    from . import mix
    shots = p.data["shots"]
    mapped = bool(p.master_audio()) and all(s.get("audio_start") is not None for s in shots)
    use_master = app.cfg.final_audio == "master" or (app.cfg.final_audio == "auto" and mapped)
    try:
        rep = await mix.render(p, use_master, emit, final=True)
    except RuntimeError as e:
        if "no shot has a picture" in str(e):
            return None
        raise
    emit("final", file=p.data["final"])
    return p.data["final"]
