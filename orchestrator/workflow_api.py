"""HTTP endpoints for the gated workflow stages: style picker, storyboard draft, reference board, keyframe checkpoint.
Every generation is a persisted job (see stagejobs.JobRunner); endpoints return immediately and results stream over SSE."""
from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi import Body, HTTPException

from . import audio_plan, refmode, gates, listener, musicvideo, refboard, review, scriptlib, songmap, styles, textmodels, transcripts, writing

ST_WORLDS = Path.home() / "SillyTavern-Launcher" / "SillyTavern" / "data" / "default-user" / "worlds"


def register(api, A, project, wf_state):
    def gated(pid: str):
        p = project(pid)
        if not gates.is_gated(p):
            raise HTTPException(400, "legacy project")
        return p

    def need_stage(p, stage: str):
        if p.data["stage"] != stage:
            raise HTTPException(409, f"project is in the '{p.data['stage']}' stage, not '{stage}'")

    # ---------------------------------------------------------------- uploaded references (refmode.py)
    @api.post("/api/projects/{pid}/references_mode")
    def set_references_mode(pid: str, body: dict = Body(...)):
        p = gated(pid)
        if A.busy:
            raise HTTPException(409, f"busy: {A.busy}")
        try:
            msg = refmode.set_mode(A, p, body.get("mode", ""))
        except ValueError as e:
            raise HTTPException(400, str(e))
        A.bus(pid).emit("project")
        return {"ok": True, "mode": refmode.mode(p), "message": msg}

    @api.put("/api/projects/{pid}/entities/{eid}/asset")
    def assign_entity_asset(pid: str, eid: str, body: dict = Body(...)):
        p = gated(pid)
        if not refmode.is_uploaded(p):
            raise HTTPException(409, "this project generates its references; switch it to 'I will upload them' first")
        if not p.entity(eid):
            raise HTTPException(404, "no such item")
        try:
            r = refmode.assign(A, p, eid, body.get("asset_id") or None)
        except ValueError as e:
            raise HTTPException(400, str(e))
        A.bus(pid).emit("project")
        return r

    @api.post("/api/projects/{pid}/references/suggest")
    def suggest_references(pid: str):
        p = gated(pid)
        if not refmode.is_uploaded(p):
            raise HTTPException(409, "this project generates its references")
        found = refmode.suggest(p)
        for eid, aid in found.items():
            refmode.assign(A, p, eid, aid)
        A.bus(pid).emit("project")
        return {"assigned": found, "left": [e["name"] for e in refmode.unassigned(p)]}

    # ---------------------------------------------------------------- rewind to an earlier step (rewind.py)
    @api.post("/api/projects/{pid}/rewind")
    def rewind(pid: str, body: dict = Body(...)):
        from . import rewind as rw
        p = gated(pid)
        try:
            plan = rw.plan(p, body.get("target") or "")
        except ValueError as e:
            raise HTTPException(400, str(e))
        if not body.get("confirm"):
            raise HTTPException(409, {"requires_confirmation": True, "plan": plan})
        if A.busy or any(j["status"] == "running" for j in gates.JobLog(p.dir).load()):
            raise HTTPException(409, f"busy: {A.busy or 'a job is running'}. Wait for it to finish (or pause / cancel it), then rewind")
        res = rw.apply(A, p, body["target"])
        A.bus(pid).emit("project")
        A.bus(pid).emit("workflow")
        return {"ok": True, "plan": res, "stage": p.data["stage"]}

    # ---------------------------------------------------------------- Gate 1: styles
    @api.get("/api/projects/{pid}/styles")
    def get_styles(pid: str):
        p = gated(pid)
        st = p.data.get("styles") or {"rounds": [], "scene": ""}
        return {**st, "look_bible": p.data.get("look_bible")}

    @api.post("/api/projects/{pid}/styles/start")
    def styles_start(pid: str, body: dict = Body(default={})):
        p = gated(pid)
        need_stage(p, "style")
        if not p.data["gates"]["brief"]:
            raise HTTPException(400, "approve the brief first")
        n = max(3, min(5, int(body.get("n", 4))))
        return A.jobq.enqueue(pid, "styles_initial", {"n": n, "note": body.get("note", ""), "free": bool(body.get("free"))})

    @api.post("/api/projects/{pid}/styles/regenerate")
    def styles_regen(pid: str, body: dict = Body(default={})):
        p = gated(pid)
        need_stage(p, "style")
        return A.jobq.enqueue(pid, "styles_regenerate", {"n": max(3, min(5, int(body.get("n", 4)))), "note": body.get("note", ""), "free": bool(body.get("free"))})

    @api.post("/api/projects/{pid}/styles/{sid}/revise")
    def styles_revise(pid: str, sid: str, body: dict = Body(...)):
        p = gated(pid)
        need_stage(p, "style")
        if not styles.find_sample(p, sid):
            raise HTTPException(404, "no such sample")
        if not (body.get("feedback") or "").strip():
            raise HTTPException(400, "feedback required")
        route = body.get("route", "edit")
        if route not in ("edit", "regenerate"):
            raise HTTPException(400, "route must be edit or regenerate")
        return A.jobq.enqueue(pid, "styles_revise", {"sample_id": sid, "feedback": body["feedback"], "route": route, "n": int(body.get("n", 3))})

    @api.post("/api/projects/{pid}/styles/combine")
    def styles_combine(pid: str, body: dict = Body(...)):
        p = gated(pid)
        need_stage(p, "style")
        ids = body.get("sample_ids") or []
        if len(ids) < 2 or not all(styles.find_sample(p, i) for i in ids):
            raise HTTPException(400, "pick at least two existing samples")
        return A.jobq.enqueue(pid, "styles_combine", {"instruction": body.get("instruction", ""), "sample_ids": ids, "n": int(body.get("n", 3))})

    @api.post("/api/projects/{pid}/styles/{sid}/choose")
    async def styles_choose(pid: str, sid: str, body: dict = Body(default={})):
        p = gated(pid)
        need_stage(p, "style")
        if A.busy:
            raise HTTPException(409, f"busy: {A.busy}")
        A.busy = f"choose:{pid}"
        try:
            await A.vram.to_planner("palette")
            await styles.choose(A, p, sid, body.get("attempt"))
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e))
        finally:
            A.busy = None
        # the storyboard is drafted right after style approval, as editable text
        A.jobq.enqueue(pid, "storyboard_draft", {})
        return wf_state(p)

    # ---------------------------------------------------------------- Gate 2: storyboard + references
    @api.post("/api/projects/{pid}/storyboard/draft")
    def storyboard_draft(pid: str):
        p = gated(pid)
        if not p.data["gates"]["style"]:
            raise HTTPException(400, "approve the style first")
        return A.jobq.enqueue(pid, "storyboard_draft", {})

    @api.get("/api/projects/{pid}/storyboard")
    def get_storyboard(pid: str):
        p = project(pid)
        return {"shots": [{k: s.get(k) for k in ("id", "keyframe_prompt", "motion_prompt", "duration", "entities", "kind")} for s in p.data["shots"]],
                "entities": [{k: e.get(k) for k in ("id", "name", "entity_type", "visual", "description")} for e in p.data.get("entities", [])]}

    @api.post("/api/projects/{pid}/storyboard/link")
    def storyboard_link(pid: str):
        """Make sure every shot names the script scene it covers (done automatically after the storyboard is drafted)."""
        gated(pid)
        return A.jobq.enqueue(pid, "link_shots", {})

    @api.get("/api/projects/{pid}/references")
    def get_references(pid: str):
        p = gated(pid)
        out = refboard.is_complete(p)
        for row in out["rows"]:
            e = p.entity(row["id"])
            row["candidate_list"] = [c for c in refboard.candidates(e) if c.get("file")]
            row["chosen_id"] = e.get("chosen")
            row["feedback"] = e.get("feedback", [])
        return out

    @api.get("/api/projects/{pid}/look/words")
    def get_look_words(pid: str):
        """The style words added to EVERY image's prompt, so you can see what the model is told."""
        p = gated(pid)
        lb = p.data.get("look_bible")
        if not lb:
            raise HTTPException(409, "no look has been approved yet")
        return {"prefix": lb["prefix"], "suffix": lb["suffix"], "negative": lb.get("negative", ""), "prefix_raw": lb.get("prefix_raw"), "suffix_raw": lb.get("suffix_raw"),
                "scene_free": bool(lb.get("scene_free")), "removed": lb.get("removed_scene_words", []), "scene": lb.get("scene", "")}

    @api.put("/api/projects/{pid}/look/words")
    def put_look_words(pid: str, body: dict = Body(...)):
        """Edit or restore the style words. Images already made are not changed: regenerate the ones you want redone."""
        p = gated(pid)
        if not p.data.get("look_bible"):
            raise HTTPException(409, "no look has been approved yet")
        return styles.set_words(p, body.get("prefix"), body.get("suffix"), body.get("negative"), bool(body.get("restore")))

    @api.post("/api/projects/{pid}/look/clean")
    def clean_look_words(pid: str):
        """Ask Qwen to take scene content (trees, deer, a cliff...) out of the style words so the look can be used for any location."""
        p = gated(pid)
        if not p.data.get("look_bible"):
            raise HTTPException(409, "no look has been approved yet")
        return A.jobq.enqueue(pid, "look_clean", {})

    @api.post("/api/projects/{pid}/references/start")
    def refs_start(pid: str, body: dict = Body(default={})):
        p = gated(pid)
        if not p.data["gates"]["style"]:
            raise HTTPException(400, "approve the style first")
        if not p.data.get("entities"):
            raise HTTPException(400, "no references drafted yet: draft the storyboard first")
        if p.data["stage"] == "style":
            p.data["stage"] = "references"
            p.save()
        return A.jobq.enqueue(pid, "refs_generate", {"entity_ids": body.get("entity_ids")})

    @api.post("/api/projects/{pid}/references/{eid}/choose")
    def refs_choose(pid: str, eid: str, body: dict = Body(...)):
        p = gated(pid)
        if not p.entity(eid):
            raise HTTPException(404)
        try:
            refboard.choose(p, eid, body["candidate_id"])
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e))
        return refboard.is_complete(p)

    @api.post("/api/projects/{pid}/references/{eid}/regenerate")
    def refs_regen(pid: str, eid: str, body: dict = Body(...)):
        p = gated(pid)
        if not p.entity(eid):
            raise HTTPException(404)
        if not (body.get("feedback") or "").strip():
            raise HTTPException(400, "feedback required")
        return A.jobq.enqueue(pid, "refs_feedback", {"entity_id": eid, "feedback": body["feedback"], "n": int(body.get("n", 3))})

    @api.post("/api/projects/{pid}/references/{eid}/vary")
    def refs_vary(pid: str, eid: str, body: dict = Body(default={})):
        p = gated(pid)
        if not p.entity(eid):
            raise HTTPException(404)
        return A.jobq.enqueue(pid, "refs_vary", {"entity_id": eid, "candidate_id": body.get("candidate_id"), "n": int(body.get("n", 3))})

    @api.post("/api/projects/{pid}/references/{eid}/edit")
    def refs_edit(pid: str, eid: str, body: dict = Body(...)):
        p = gated(pid)
        if not p.entity(eid):
            raise HTTPException(404)
        if not (body.get("text") or "").strip() or not body.get("candidate_id"):
            raise HTTPException(400, "candidate_id and text required")
        return A.jobq.enqueue(pid, "refs_edit", {"entity_id": eid, "candidate_id": body["candidate_id"], "text": body["text"]})

    # ---------------------------------------------------------------- stages 3-4: keyframes and clips run on their own
    @api.post("/api/projects/{pid}/reconcile")
    def reconcile_now(pid: str):
        """Re-check unfinished shots' prompts against the approved reference images (settled keyframes are never rewritten)."""
        gated(pid)
        return A.jobq.enqueue(pid, "reconcile", {})

    @api.post("/api/projects/{pid}/keyframes/start")
    def keyframes_start(pid: str, body: dict = Body(default={})):
        p = gated(pid)
        if not p.data["gates"]["references"]:
            raise HTTPException(400, "approve the references first")
        if not p.data["shots"]:
            raise HTTPException(400, "no shots in the storyboard")
        return A.jobq.enqueue(pid, "keyframes", {"shot_ids": body.get("shot_ids")})

    @api.post("/api/projects/{pid}/keyframes/continue")
    def keyframes_continue(pid: str):
        """The optional checkpoint before video: the user looked at the filmstrip and wants clips now."""
        p = gated(pid)
        if p.data.get("awaiting") != "keyframe_checkpoint":
            raise HTTPException(409, "not waiting at the keyframe checkpoint")
        gates.approve_gate(p, "keyframes")
        p.data.pop("awaiting", None)
        p.save()
        return A.jobq.enqueue(pid, "clips", {})

    @api.post("/api/projects/{pid}/clips/start")
    def clips_start(pid: str, body: dict = Body(default={})):
        p = gated(pid)
        if gates.stage_index(p.data["stage"]) < gates.stage_index("clips"):
            raise HTTPException(409, "keyframes are not finished yet")
        return A.jobq.enqueue(pid, "clips", {"shot_ids": body.get("shot_ids")})

    # ---------------------------------------------------------------- stage 5: review
    @api.post("/api/projects/{pid}/shots/{sid}/approve")
    def shot_approve(pid: str, sid: str):
        p = gated(pid)
        if not p.shot(sid):
            raise HTTPException(404)
        review.approve(p, sid)
        return {"ok": True}

    @api.post("/api/projects/{pid}/shots/{sid}/reject")
    def shot_reject(pid: str, sid: str, body: dict = Body(default={})):
        p = gated(pid)
        if not p.shot(sid):
            raise HTTPException(404)
        review.reject(p, sid, body.get("stage", "video"))
        return {"ok": True}

    @api.post("/api/projects/{pid}/shots/{sid}/revert")
    def shot_revert(pid: str, sid: str, body: dict = Body(...)):
        p = gated(pid)
        try:
            review.revert(p, sid, body["stage"], int(body["attempt"]))
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    @api.post("/api/projects/{pid}/shots/{sid}/request_change")
    async def shot_request_change(pid: str, sid: str, body: dict = Body(...)):
        """Free-text change: the app decides edit-keyframe / regenerate-keyframe / regenerate-clip and SAYS which. Nothing runs until /confirm_change."""
        p = gated(pid)
        if not p.shot(sid):
            raise HTTPException(404)
        if A.busy:
            raise HTTPException(409, f"busy: {A.busy}")
        A.busy = f"change:{pid}"
        try:
            prop = await review.interpret_change(A, p, sid, body.get("text", ""))
        finally:
            A.busy = None
        p.data.setdefault("pending_changes", {})[sid] = prop
        p.save()
        return prop

    @api.post("/api/projects/{pid}/shots/{sid}/confirm_change")
    def shot_confirm_change(pid: str, sid: str):
        p = gated(pid)
        prop = (p.data.get("pending_changes") or {}).pop(sid, None)
        if not prop:
            raise HTTPException(409, "no pending change request for this shot")
        plan = review.apply_proposal(p, sid, prop)
        if prop["action"] == "edit_keyframe":
            job = A.jobq.enqueue(pid, "kf_edit", {"shot_id": sid})
        elif prop["action"] == "regenerate_keyframe":
            job = A.jobq.enqueue(pid, "keyframes", {"shot_ids": [sid]})
        else:
            job = A.jobq.enqueue(pid, "clips", {"shot_ids": [sid]})
        return {"plan": plan, "job": job}

    @api.post("/api/projects/{pid}/shots/{sid}/regenerate")
    def shot_regenerate(pid: str, sid: str, body: dict = Body(default={})):
        """New seed, same prompt. `confirm` is required (it replaces the current version; the old one stays in the history)."""
        p = gated(pid)
        if not p.shot(sid):
            raise HTTPException(404)
        stage = body.get("stage", "clip")
        change = {"type": "regenerate_clip" if stage == "clip" else "regenerate_keyframe", "shot_id": sid}
        if not body.get("confirm"):
            return {"plan": gates.plan_change(p, change), "requires_confirmation": True}
        plan = gates.apply_change(p, change)
        job = A.jobq.enqueue(pid, "clips" if stage == "clip" else "keyframes", {"shot_ids": [sid]})
        return {"plan": plan, "job": job}

    @api.post("/api/projects/{pid}/shots/{sid}/trim")
    def shot_trim(pid: str, sid: str, body: dict = Body(...)):
        p = gated(pid)
        try:
            review.trim(p, sid, float(body["start"]), float(body["end"]))
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    @api.post("/api/projects/{pid}/shots/reorder")
    def shots_reorder(pid: str, body: dict = Body(...)):
        p = gated(pid)
        try:
            review.reorder(p, body["order"])
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    @api.delete("/api/projects/{pid}/shots/{sid}")
    def shot_delete(pid: str, sid: str):
        p = gated(pid)
        if not p.shot(sid):
            raise HTTPException(404)
        review.delete(p, sid)
        return {"ok": True}

    @api.post("/api/projects/{pid}/shots")
    def shot_insert(pid: str, body: dict = Body(...)):
        """Insert a shot; only that shot is generated."""
        p = gated(pid)
        s = review.insert(p, body.get("after"), body.get("keyframe_prompt", ""), body.get("motion_prompt", ""), float(body.get("duration", 5)), body.get("entities"))
        job = A.jobq.enqueue(pid, "keyframes", {"shot_ids": [s["id"]]})
        return {"shot": s, "job": job}

    @api.post("/api/projects/{pid}/review/approve")
    def review_approve(pid: str):
        """Approve the whole review: audio/assembly happens now, after the clips are approved."""
        p = gated(pid)
        if p.data["stage"] != "review":
            raise HTTPException(409, f"project is in the '{p.data['stage']}' stage")
        return A.jobq.enqueue(pid, "assemble", {})


    # ---------------------------------------------------------------- script stage (writing pipeline)
    @api.get("/api/text_models")
    async def get_text_models():
        out = []
        for mid in textmodels.load():
            try:
                out.append(await textmodels.resolve(A, mid))
            except Exception as e:  # noqa: BLE001
                out.append({"id": mid, "error": str(e)})
        return out

    @api.get("/api/projects/{pid}/script")
    def get_script(pid: str):
        p = gated(pid)
        w, sc = writing.state(p), writing.script(p)
        scenes = []
        for s in sorted(sc["scenes"], key=lambda s: s["scene_id"]):
            scenes.append({"scene_id": s["scene_id"], "heading": s.get("heading"), "text": s["text"], "edited_by_user": bool(s.get("edited_by_user")), "previous": (s.get("versions") or [{}])[-1].get("text"),
                           "flags": [f for f in sc["flags"] if s["scene_id"] in f.get("scenes", [])]})
        return {"stage": p.data["stage"], "route": w["route"], "status": w["status"], "notices": w["notices"], "estimate": w.get("estimate"), "override": w.get("override"),
                "written_by_fallback": w["written_by_fallback"], "scenes": scenes, "flags": sc["flags"], "rounds": sc["rounds"], "levels": w["levels"], "approved": sc.get("approved"),
                "feature": w.get("feature"), "transcript": p.data.get("transcript"), "has_audio": any(a["kind"] == "audio" for a in p.data["assets"]), "audio_plan": p.data.get("audio_plan"), "music_video": bool(p.data.get("music_video")),
                "songmap": ({k: v for k, v in p.data["songmap"].items() if k != "beats"} if p.data.get("songmap") else None), "meta": sc.get("meta"), "final_note": sc.get("final_note"), "bible": p.data.get("bible"), "ledger": len(p.data.get("ledger", []))}

    @api.post("/api/projects/{pid}/script/route")
    def set_script_route(pid: str, body: dict = Body(...)):
        """Override how the script is written (takes effect at the next start): writer auto | cydonia | qwen, skip true|false."""
        p = gated(pid)
        o = writing.state(p).setdefault("override", {})
        if body.get("writer") in ("cydonia", "qwen"):
            o["writer"] = body["writer"]
        elif body.get("writer") == "auto":
            o.pop("writer", None)
        if "skip" in body:
            o["skip"] = bool(body["skip"])
        if body.get("kind") in ("structure_only", "short_narrative", "feature"):
            o["kind"] = body["kind"]
        p.save()
        return o

    @api.put("/api/projects/{pid}/audio_plan")
    def set_audio_plan(pid: str, body: dict = Body(...)):
        """Say what the supplied audio is: it has words (transcribe it), it is instrumental music (use it as is: nothing transcribed, no script) or write a script and make new
        audio instead. Takes effect now (the Script stage), or at the brief approval if the project is still at the brief."""
        p = gated(pid)
        mode = body.get("mode")
        if mode not in audio_plan.MODES:
            raise HTTPException(400, f"mode must be one of {', '.join(audio_plan.MODES)}")
        if not any(a["kind"] == "audio" for a in p.data["assets"]) and mode != "script":
            raise HTTPException(409, "no audio has been attached to this project")
        if p.data["stage"] not in ("intake", "script"):
            raise HTTPException(409, f"the project is already at '{p.data['stage']}': go back to the script stage to change what is done with the audio")
        writing.state(p).setdefault("override", {})["audio"] = mode
        p.save()
        if p.data["stage"] == "intake":
            return {"mode": mode, "queued": False}
        return {"mode": mode, "queued": True, "job": A.jobq.enqueue(pid, "script_write", {"mode": "start"})}

    @api.post("/api/projects/{pid}/script/start")
    def script_start(pid: str):
        p = gated(pid)
        need_stage(p, "script")
        return A.jobq.enqueue(pid, "script_write", {"mode": "start"})

    @api.post("/api/projects/{pid}/script/rewrite")
    def script_rewrite(pid: str, body: dict = Body(...)):
        """Ask for a rewrite with feedback: a new writer pass with the same two-round cap."""
        p = gated(pid)
        need_stage(p, "script")
        if not (body.get("feedback") or "").strip():
            raise HTTPException(400, "feedback required")
        return A.jobq.enqueue(pid, "script_write", {"mode": "rewrite", "feedback": body["feedback"], "scene_ids": body.get("scene_ids")})

    @api.post("/api/projects/{pid}/script/approve_treatment")
    def script_approve_treatment(pid: str):
        """Feature-length: the treatment is the main human checkpoint; approving it lets the outline, scene list and scenes be written."""
        p = gated(pid)
        f = writing.state(p).get("feature")
        if not f or f.get("stage") != "treatment_review":
            raise HTTPException(409, "no treatment is waiting for approval")
        f["stage"] = "writing"
        p.save()
        return A.jobq.enqueue(pid, "script_write", {"mode": "continue"})

    @api.put("/api/projects/{pid}/script/treatment")
    def script_edit_treatment(pid: str, body: dict = Body(...)):
        p = gated(pid)
        f = writing.state(p).get("feature")
        if not f:
            raise HTTPException(409, "not a feature-length project")
        f["treatment"] = str(body.get("text", ""))
        p.save()
        return {"ok": True}

    @api.put("/api/projects/{pid}/script/scenes/{sid}")
    def script_edit_scene(pid: str, sid: int, body: dict = Body(...)):
        """Edit a scene by hand. After style/references were approved this follows the stale-asset rules: the plan is shown first, nothing is redone without `confirm`."""
        p = gated(pid)
        late = gates.stage_index(p.data["stage"]) > gates.stage_index("script")
        change = {"type": "edit_script", "scene_ids": [sid]}
        plan = gates.plan_change(p, change) if late else None
        if plan and plan["stale"] and not body.get("confirm"):
            raise HTTPException(409, {"requires_confirmation": True, "plan": plan})
        try:
            writing.edit_scene(p, sid, body.get("text", ""))
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e))
        if plan and plan["stale"]:
            gates.apply_change(p, change)
        return {"ok": True, "plan": plan}

    # ---------------------------------------------------------------- story bible
    @api.put("/api/projects/{pid}/bible")
    def put_bible(pid: str, body: dict = Body(...)):
        """Human edits to the bible win over Qwen's and the orchestrator's."""
        p = gated(pid)
        b = p.data.get("bible")
        if not b:
            raise HTTPException(409, "this project has no story bible")
        by = {e["id"]: e for e in b["entries"]}
        for e in body.get("entries", []):
            cur = by.get(e.get("id"))
            if cur:
                for k in ("name", "aliases", "keywords", "always", "fields", "st_text"):
                    if k in e:
                        cur[k] = e[k]
                cur["human_edited"] = True
        b["updated"] = writing.now()
        writing._write(p, "bible/bible.json", b)
        p.save()
        return b

    @api.post("/api/projects/{pid}/bible/export_sillytavern")
    def export_lorebook(pid: str):
        """Write the bible as a SillyTavern lorebook (World Info) file. The app owns the bible; SillyTavern is only a viewer/editor (no live integration)."""
        p = gated(pid)
        if not p.data.get("bible"):
            raise HTTPException(409, "this project has no story bible")
        name = re.sub(r"[^A-Za-z0-9 _-]+", "", p.data["title"]).strip() or p.id
        lore = scriptlib.to_lorebook(p.data["bible"], name)
        writing._write(p, "bible/lorebook.json", lore)
        out = {"project_file": "bible/lorebook.json", "sillytavern_file": None}
        if ST_WORLDS.is_dir():
            f = ST_WORLDS / f"{name}.json"
            f.write_text(json.dumps(lore, indent=2))
            out["sillytavern_file"] = str(f)
        return out

    @api.post("/api/projects/{pid}/bible/import_sillytavern")
    def import_lorebook(pid: str, body: dict = Body(default={})):
        """Pull edits made in SillyTavern back into the bible (human edits win). Reads the file the export wrote, or a lorebook sent in `lorebook`."""
        p = gated(pid)
        b = p.data.get("bible")
        if not b:
            raise HTTPException(409, "this project has no story bible")
        lore = body.get("lorebook")
        if lore is None:
            name = re.sub(r"[^A-Za-z0-9 _-]+", "", p.data["title"]).strip() or p.id
            f = ST_WORLDS / f"{name}.json"
            if not f.exists():
                raise HTTPException(404, f"{f} not found: export first, then edit it in SillyTavern")
            lore = json.loads(f.read_text())
        changed = scriptlib.from_lorebook(lore, b)
        writing._write(p, "bible/bible.json", b)
        p.save()
        return {"changed": changed}


    # ---------------------------------------------------------------- transcript of supplied audio (the listener)
    @api.get("/api/whisper_models")
    def whisper_models():
        return listener.available_models()

    @api.post("/api/projects/{pid}/transcript/start")
    def transcript_start(pid: str, body: dict = Body(default={})):
        """Transcribe (or align known text to) the project's audio. `kind` corrects the speech/singing/mixed label; `known_text` = the user's lyrics or dialogue."""
        p = gated(pid)
        if not p.master_audio() and not body.get("asset_id"):
            raise HTTPException(409, "this project has no audio")
        if body.get("kind") not in (None, "speech", "singing", "mixed"):
            raise HTTPException(400, "kind must be speech, singing or mixed")
        known = body.get("known_text")
        if known is None and body.get("use_conversation_lyrics", True):
            known = transcripts.find_known_text(p)
        return A.jobq.enqueue(pid, "transcribe", {"asset_id": body.get("asset_id"), "kind": body.get("kind"), "known_text": known, "model": body.get("model")})

    @api.put("/api/projects/{pid}/transcript/lines/{lid}")
    def transcript_edit(pid: str, lid: int, body: dict = Body(...)):
        """Fix a lyric line. In a music video each shot remembers the lyric lines it spans: once shots exist the plan (only those shots) is shown first and needs `confirm`."""
        p = gated(pid)
        change = {"type": "edit_lyric", "line": lid}
        timed = body.get("start") is not None or body.get("end") is not None
        plan = gates.plan_change(p, change) if any(s.get("lines") for s in p.data["shots"]) and (body.get("text") is not None or body.get("unwanted") is not None or timed) else None
        if plan and plan["stale"] and not body.get("confirm"):
            raise HTTPException(409, {"requires_confirmation": True, "plan": plan})
        was_approved = bool((p.data.get("transcript") or {}).get("approved"))
        try:
            ln = transcripts.edit_line(p, lid, body.get("text"), body.get("speaker"), body.get("unwanted"), body.get("start"), body.get("end"))
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e))
        if was_approved:
            transcripts.approve(p)                                   # keep audio/transcript.json (what later stages read) in step with the edit
        if plan and plan["stale"]:
            gates.apply_change(p, change)
        return ln

    @api.post("/api/projects/{pid}/transcript/lines/{lid}/split")
    def transcript_split(pid: str, lid: int, body: dict = Body(...)):
        p = gated(pid)
        if any(s.get("lines") for s in p.data["shots"]):
            raise HTTPException(409, "shots already refer to these line numbers: edit the text instead of splitting or merging")
        try:
            transcripts.split(p, lid, int(body["at_word"]))
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e))
        return p.data["transcript"]

    @api.post("/api/projects/{pid}/transcript/lines/{lid}/merge")
    def transcript_merge(pid: str, lid: int):
        p = gated(pid)
        if any(s.get("lines") for s in p.data["shots"]):
            raise HTTPException(409, "shots already refer to these line numbers: edit the text instead of splitting or merging")
        try:
            transcripts.merge_next(p, lid)
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e))
        return p.data["transcript"]


    # ---------------------------------------------------------------- music-video mode: the song map
    def _map_view(p):
        sm = p.data.get("songmap")
        return {"music_video": bool(p.data.get("music_video")), "map": ({k: v for k, v in sm.items() if k != "beats"} if sm else None), "has_audio": bool(p.master_audio()),
                "transcript": bool((p.data.get("transcript") or {}).get("lines"))}

    @api.get("/api/projects/{pid}/songmap")
    def get_songmap(pid: str):
        return _map_view(gated(pid))

    @api.put("/api/projects/{pid}/music_video")
    def put_music_video(pid: str, body: dict = Body(...)):
        """Music-video mode on/off: the song is the master track and drives the shot list; sound effects stay quiet and optional."""
        p = gated(pid)
        if body.get("enabled") and not p.master_audio():
            raise HTTPException(409, "music-video mode needs the song: attach audio first")
        musicvideo.set_mode(p, bool(body.get("enabled")))
        return _map_view(p)

    @api.post("/api/projects/{pid}/songmap/analyze")
    async def songmap_analyze(pid: str, body: dict = Body(default={})):
        """(Re)detect the song's beats, bars and sections. `force` discards your section edits."""
        p = gated(pid)
        if not (p.data.get("transcript") or {}).get("lines"):
            raise HTTPException(409, "transcribe the audio first: the lyrics help find the sections")
        if A.busy:
            raise HTTPException(409, f"busy: {A.busy}")
        A.busy = f"songmap:{pid}"
        try:
            await musicvideo.ensure_map(A, p, force=bool(body.get("force", True)))
        finally:
            A.busy = None
        return _map_view(p)

    def _edit_map(p, fn, sids: list[str], body: dict):
        """Apply a map edit. Once shots exist, boundary changes redo only the shots of the sections touched (plan first, `confirm` required)."""
        sm = p.data.get("songmap")
        if not sm:
            raise HTTPException(409, "no song map yet")
        boundary = body.get("boundary", True)
        change = {"type": "edit_section", "section_ids": sids}
        plan = gates.plan_change(p, change) if boundary and any(s.get("section") for s in p.data["shots"]) else None
        if plan and plan["stale"] and not body.get("confirm"):
            raise HTTPException(409, {"requires_confirmation": True, "plan": plan})
        try:
            fn(sm)
        except (StopIteration, ValueError) as e:
            raise HTTPException(400, str(e) or "no such section")
        lo, hi = A.planner._clip_limits(p)
        sm["slots"] = songmap.plan_slots(sm["sections"], sm["bars"], sm["duration"], lo, hi, musicvideo.transcript_lines(p), features=sm)
        songmap.save(p.dir, sm)
        if plan and plan["stale"]:
            gates.apply_change(p, change)
        p.save()
        return {**_map_view(p), "plan": plan}

    @api.put("/api/projects/{pid}/songmap/sections/{sid}")
    def songmap_section(pid: str, sid: str, body: dict = Body(...)):
        p = gated(pid)
        moves = body.get("start") is not None or body.get("end") is not None
        idx = [s["id"] for s in (p.data.get("songmap") or {}).get("sections", [])]
        sids = [sid] + ([idx[idx.index(sid) - 1]] if moves and body.get("start") is not None and sid in idx and idx.index(sid) > 0 else []) + ([idx[idx.index(sid) + 1]] if moves and body.get("end") is not None and sid in idx and idx.index(sid) + 1 < len(idx) else [])
        body = {**body, "boundary": moves}
        return _edit_map(p, lambda sm: songmap.edit_section(sm, sid, body.get("label"), body.get("name"), body.get("start"), body.get("end")), sids, body)

    @api.post("/api/projects/{pid}/songmap/sections/{sid}/split")
    def songmap_split(pid: str, sid: str, body: dict = Body(...)):
        p = gated(pid)
        return _edit_map(p, lambda sm: songmap.split_section(sm, sid, float(body["at"])), [sid], body)

    @api.post("/api/projects/{pid}/songmap/sections/{sid}/merge")
    def songmap_merge(pid: str, sid: str, body: dict = Body(default={})):
        p = gated(pid)
        idx = [s["id"] for s in (p.data.get("songmap") or {}).get("sections", [])]
        return _edit_map(p, lambda sm: songmap.merge_section(sm, sid), [sid] + ([idx[idx.index(sid) + 1]] if sid in idx and idx.index(sid) + 1 < len(idx) else []), body)
