"""Job runner for the gated workflow. Jobs are persisted to projects/<id>/jobs.json BEFORE they run, execute one at a time
(one GPU), can be paused / resumed / cancelled, and are re-queued after a crash or restart. Results stream to the UI as each image finishes
(handlers call `emit`)."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import TYPE_CHECKING

import json
from pathlib import Path

from . import refmode, autogate, autopick, continuity, entity_links, gates, reposition, velorn_export, videoloras, musicvideo, windowdraft, reconcile, refboard, review, speech, styles, transcripts, voices, writing
from .pipeline import Pipeline, assemble_project

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

DRAFT_TEXT_UPLOADED = ("[app] The brief is confirmed. There is NO style step and NOTHING is drawn in this project: the user supplies a picture for every character, location and prop, and every clip is made straight from those pictures "
                      "(a reference sheet of the shot's items + the motion prompt). Draft the storyboard now with save_plan: the shot list (in order, covering the brief's target length) and the entities, which are the items the user will give a picture for: "
                      "every character, recurring location and key prop, each with a short unique NAME (what the user would call it) and a clear visual description. If an uploaded picture obviously shows an entity, set reference_asset to its id; otherwise leave it out, the user chooses. "
                      "Keep each save_plan call to at most 8 shots (use append=true for the rest).\n"
                      "Rules for these shots: kind is always 'video' (no stills, no lip-sync); duration at most 6 seconds (split a longer moment into several shots); continuity='ingredients'; `entities` lists EVERY character, prop and location that must appear in the shot (the clip is made only from those pictures); "
                      "motion_prompt = what happens, in present tense, naming those entities by their exact names, plus the camera ('slow push-in', 'handheld follow'); keyframe_prompt = one plain sentence for the starting moment (it is not drawn, only shown to the user).\n")

DRAFT_TEXT = ("[app] The brief is confirmed and the look is approved. Draft the storyboard now with save_plan: the shot list (in order, covering the brief's target length) and the entities — "
              "every character, recurring location and key prop that appears in more than one shot, each with a rich standalone visual description. Keep each save_plan call to at most 8 shots "
              "(use append=true for the rest). Do not write the style words into the prompts; they are added automatically.\n"
              "How to write each shot, because an image model draws the keyframe and a separate video model animates it:\n"
              "- keyframe_prompt = ONE frozen, easy-to-draw moment: the subject's pose, where it stands or sits, framing and light. Pick the single clearest pose of the beat (the moment the action is already clear), "
              "never a transition ('squeezing through', 'about to', 'starts to'), never a sequence, and nothing that depends on exact contact or counting (a paw 'half inside' a doorway, 'a puff of flour'). "
              "Keep it to one primary subject plus setting; say the subject count when it matters ('exactly one raccoon, no other animals'). 25-45 words, essentials only: no incidental details (tail position, swaying objects, how many paws), because every stated detail will be checked against the image.\n"
              "- motion_prompt = what MOVES from that frame: the action, the camera move, the sound. All change over time goes here.\n"
              "- A shot's `entities` lists only the references VISIBLE in that frame: a close-up of paws holding a loaf lists the character and the prop, not the location; an empty room lists only the location. "
              "Do not list every entity in every shot.\n"
              "- Vary the framing (wide, medium, close-up) across shots, and keep wording about the character consistent with its entity description instead of re-describing eye colour or markings.")


def script_block(p) -> str:
    """When there is an approved script, the storyboard is drafted FROM it: its scenes, visual beats, characters, locations and the bible's appearance text."""
    meta = (p.data.get("script") or {}).get("meta") or []
    tr = p.data.get("transcript")
    if not meta and tr and tr.get("approved"):
        lines = [{"start": ln["start"], "end": ln["end"], "speaker": ln.get("speaker"), "text": ln["text"], "section": ln.get("section")} for ln in tr["lines"] if not ln.get("unwanted")]
        return ("\n\nAPPROVED TRANSCRIPT of the supplied audio (kind: " + tr["kind"] + "). The film is CUT TO THIS AUDIO: cover the whole timeline, set audio_start and audio_end on EVERY shot so the shots follow "
                "the lines and their sections (repeated sections such as a chorus can reuse a visual motif), and make the shots match what is being said or sung:\n" + json.dumps(lines))
    if not meta:
        return ""
    spoken = {}
    for l in speech.state(p)["lines"]:
        if l["file"]:
            spoken.setdefault(l["scene_id"], []).append({"speaker": l["speaker"], "text": l["text"], "seconds": l["duration"]})
    scenes = [{**{k: m[k] for k in ("scene_id", "heading", "characters", "location_id", "summary", "visual_beats", "est_duration_s")}, **({"speech": spoken[m["scene_id"]]} if m["scene_id"] in spoken else {})} for m in meta]
    looks = [f"{e['name']} ({e['type']}): " + ((e.get("fields") or {}).get("appearance") or (e.get("fields") or {}).get("look") or "") for e in (p.data.get("bible") or {}).get("entries", []) if e["type"] in ("character", "location")]
    return ("\n\nAPPROVED SCRIPT (scenes.json). Build the shots from these scenes, in order, and set each shot's scene_id to the scene it covers. Draw each keyframe from the scene's visual_beats; "
            "do not invent new characters or locations. Start every entity's visual description from the bible's appearance text below, expanded into a rich standalone description:\n"
            + ("\nSPEECH: the lines in each scene's `speech` list are already recorded; a shot that carries a line must be at least as long as its seconds plus about a second, and the app sets the final lengths from the speech. "
               "Put the camera on a speaker while they talk when the story allows it (that shot is lip-synced).\n" if spoken else "")
            + json.dumps(scenes) + "\n\nBIBLE APPEARANCES:\n" + "\n".join(looks))


JOB_LABEL = {"styles_initial": "Style options", "styles_regenerate": "Style options", "styles_revise": "Style variations", "styles_combine": "Combined style", "style_auto": "Choosing a style",
             "storyboard_draft": "Storyboard", "refs_generate": "Reference images", "refs_feedback": "Reference redo", "refs_vary": "Reference variations", "refs_edit": "Reference edit", "reconcile": "Matching prompts to references",
             "keyframes": "Keyframes", "clips": "Video clips", "kf_edit": "Keyframe edit", "kf_reposition": "Repositioning a keyframe", "clip_fix": "Fixing a clip", "script_write": "Script", "transcribe": "Transcribing the audio",
             "voices_auto": "Voices", "voices_candidates": "Voice candidates", "voice_create": "Creating a voice", "speech_generate": "Speech", "preview": "Preview mix", "assemble": "Final assembly", "velorn_export": "Exporting to Velorn",
             "look_clean": "Cleaning the style words", "link_shots": "Linking shots"}


class JobRunner:
    def __init__(self, app: "App"):
        self.app = app
        self.q: asyncio.Queue = asyncio.Queue()
        self.task: asyncio.Task | None = None

    # ------------------------------------------------------------------ queue
    def start(self):
        self.task = asyncio.create_task(self._loop())

    def stop(self):
        if self.task:
            self.task.cancel()

    def enqueue(self, pid: str, kind: str, params: dict | None = None) -> dict:
        p = self.app.store.get(pid)
        base = self.base_estimate(p, kind, params or {})
        factor, n = self.learned_factor(kind)
        est = base * factor
        job = gates.JobLog(p.dir).add(kind, params or {}, est, base_s=base, basis=(f"from {n} earlier run{'s' if n != 1 else ''} of this step" if n else "a rough guess: this step has not run enough times yet"))
        self.q.put_nowait((pid, job["id"]))
        self.app.bus(pid).emit("workflow")
        return job

    def resume_all(self) -> int:
        """After a restart: re-queue everything that was queued or running."""
        n = 0
        for s in self.app.store.list():
            p = self.app.store.get(s["id"])
            for j in gates.JobLog(p.dir).requeue_interrupted():
                self.q.put_nowait((p.id, j["id"]))
                n += 1
        return n

    def estimate(self, p, kind: str, params: dict) -> float:
        """What a job of this kind should take: the size-based formula, corrected by how long the same step really took on earlier runs."""
        return self.base_estimate(p, kind, params) * self.learned_factor(kind)[0]

    _hist: dict = {"t": 0.0, "rows": {}}

    def learned_factor(self, kind: str) -> tuple[float, int]:
        """(actual / formula) of the last finished runs of this kind across all projects, as a median (so one stuck run does not skew it), and how many runs it is based on. 1.0 when fewer than 2."""
        h = JobRunner._hist
        if time.time() - h["t"] > 20:
            rows: dict[str, list[tuple[float, float]]] = {}
            for s in self.app.store.list():
                try:
                    for j in gates.JobLog(self.app.store.get(s["id"]).dir).load():
                        if j["status"] != "done" or not j.get("started") or not j.get("finished") or "resumed" in (j.get("note") or ""):
                            continue
                        base = float(j.get("base_s") or j.get("est_s") or 0)           # older records kept only the formula in est_s
                        actual = float(j["finished"]) - float(j["started"])
                        if base > 0 and actual >= 2:
                            rows.setdefault(j["kind"], []).append((float(j["finished"]), actual / base))
                except Exception:  # noqa: BLE001
                    continue
            h["rows"], h["t"] = {k: [r for _, r in sorted(v)[-8:]] for k, v in rows.items()}, time.time()
        ratios = h["rows"].get(kind, [])
        if len(ratios) < 2:
            return 1.0, 0
        ratios = sorted(ratios)
        return max(0.25, min(8.0, ratios[len(ratios) // 2])), len(ratios)

    def base_estimate(self, p, kind: str, params: dict) -> float:
        n_shots = len(params.get("shot_ids") or p.data["shots"])
        if kind == "preview":
            return 90.0
        if kind == "transcribe":
            return 180.0
        if kind == "script_write":
            return float((writing.state(p).get("estimate") or {}).get("seconds") or 600)
        if kind == "clips":
            ids = params.get("shot_ids")
            return gates.estimate_seconds(p, "clip", sum(continuity.render_count(self.app, p, s) for s in p.data["shots"] if ids is None or s["id"] in ids) or n_shots)
        if kind == "keyframes":
            return gates.estimate_seconds(p, "image", n_shots)
        if kind.startswith("refs"):
            return gates.estimate_seconds(p, "image", 3 * max(1, len(p.data.get("entities", []))))
        if kind.startswith("styles"):
            return gates.estimate_seconds(p, "image", params.get("n", 4))
        return 60.0

    # ------------------------------------------------------------------ worker
    async def _loop(self):
        while True:
            pid, jid = await self.q.get()
            try:
                await self._run(pid, jid)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # never let one job kill the worker
                print(f"[jobs] {jid}: {e}")

    @staticmethod
    def retry_failed_keyframes(p, shot_ids=None) -> int:
        """Starting keyframes again retries the shots that failed (a pass only picks pending / retry ones, so they would be skipped for good) and drops the
        attempts that produced no picture: they would only eat the retry budget. Rejected attempts that have a picture are kept."""
        n = 0
        for s in p.data.get("shots", []):
            if shot_ids and s["id"] not in shot_ids:
                continue
            st = s["stages"]["keyframe"]
            if st["status"] == "failed":
                st["attempts"] = [a for a in st["attempts"] if a.get("file")]
                st["status"] = "retry" if st["attempts"] else "pending"
                if st["selected"] is not None and st["selected"] >= len(st["attempts"]):
                    st["selected"] = None
                n += 1
        if n:
            p.save()
        return n

    @staticmethod
    def reset_stale_running(p) -> int:
        """Nothing can really be 'running' while no job runs (one job at a time): a stage left 'running' by a crash, a lost ComfyUI connection or a cancelled batch would be skipped by every later run
        (it only picks pending / retry ones), so the project looked busy forever. Put them back to pending."""
        n = 0
        for it in p.data.get("shots", []) + p.data.get("entities", []):
            for st in it["stages"].values():
                if st["status"] == "running":
                    st["status"] = "pending"
                    n += 1
        if n:
            p.save()
        return n

    async def _run(self, pid: str, jid: str):
        app = self.app
        p = app.store.get(pid)
        jl = gates.JobLog(p.dir)
        job = next((j for j in jl.load() if j["id"] == jid), None)
        if not job or job["status"] != "queued":
            return
        while app.busy or app.pause.paused:  # chat / other jobs hold the GPU (or the user paused the app): wait, never interrupt
            await asyncio.sleep(2)
            job = next((j for j in jl.load() if j["id"] == jid), None)
            if not job or job["status"] != "queued":
                return
        app.busy = f"job:{job['kind']}:{pid}"
        app.current_pid = pid
        if self.reset_stale_running(p):
            app.log("put stages left 'running' by an earlier interrupted job back to pending", "warn")
        app.set_activity("working", "starting", JOB_LABEL.get(job["kind"], job["kind"].replace("_", " ")))
        jl.update(jid, status="running", started=time.time())
        bus = app.bus(pid)
        bus.emit("workflow")
        task = asyncio.create_task(self._execute(p, job))
        app.tasks[f"pipeline:{pid}"] = task
        status, note = "done", ""
        try:
            await task
        except asyncio.CancelledError:
            cur = next((j for j in jl.load() if j["id"] == jid), {}).get("status")
            status = cur if cur in ("paused", "cancelled", "queued") else "cancelled"
        except Exception as e:  # noqa: BLE001
            status, note = "failed", f"{type(e).__name__}: {e}"[:300]
            app.log(f"job {job['kind']} failed: {e}", "error")
            bus.emit("error", msg=note)
        finally:
            app.busy = None
            app.tasks.pop(f"pipeline:{pid}", None)
            if status != "done":
                self.reset_stale_running(p)                       # a failed / cancelled / stopped job leaves nothing 'running'
        if status == "queued":                       # stopped by the global Pause: goes back to the queue, runs again on Resume
            jl.update(jid, status="queued", started=None)
            bus.emit("workflow")
            bus.emit("idle")
            return
        jl.update(jid, status=status, finished=time.time(), note=note)
        await self._after(p, job, status)
        bus.emit("workflow")
        bus.emit("idle")

    async def _after(self, p, job: dict, status: str):
        if status != "done":
            return
        if job["kind"] in ("keyframes", "clips", "kf_edit"):
            before = p.data.get("stage")
            gates.settle_stage(p)
            left = [x["id"] for x in p.data["shots"] if (job.get("params", {}).get("shot_ids") is None or x["id"] in job["params"]["shot_ids"])
                    and x["stages"]["keyframe" if job["kind"] != "clips" else "video"]["status"] not in ("done",) and (job["kind"] != "clips" or x["kind"] != "image")]
            if left:
                gates.JobLog(p.dir).update(job["id"], note=f"stopped with {len(left)} shot(s) unfinished: {', '.join(left)}")
            if p.data.get("stage") == "clips" and before == "keyframes":  # auto-continue: straight on to video
                self.enqueue(p.id, "clips", {"shot_ids": job.get("params", {}).get("shot_ids")})

    # ------------------------------------------------------------------ handlers
    async def _execute(self, p, job: dict):
        app, k, prm = self.app, job["kind"], job.get("params", {})
        bus = app.bus(p.id)
        emit = bus.emit
        if p.data.get("look_bible") and k in ("refs_generate", "refs_feedback", "refs_vary", "refs_edit", "keyframes", "kf_edit", "reconcile", "clips"):
            await styles.clean_look(app, p)        # projects approved before this check: clean the style words once, before anything is generated with them
        if k in ("keyframes", "reconcile") and p.data.get("entities"):
            linked = entity_links.auto_link_all(p, only_unrendered=True)            # last safety net before drawing: no shot goes to the image model without the references its prompt names
            if linked:
                autogate.note(app, p, "🔗 Some shots had no references attached, so I linked the ones their prompts name: " + "; ".join(f"{a}: {', '.join(b)}" for a, b in list(linked.items())[:12]) + ".", for_model=False)
        if k == "styles_initial":
            await styles.initial_round(app, p, int(prm.get("n", 4)), prm.get("note", ""), emit, bool(prm.get("free")))
        elif k == "styles_regenerate":
            await styles.regenerate_all(app, p, prm.get("note", ""), int(prm.get("n", 4)), emit, bool(prm.get("free")))
        elif k == "styles_revise":
            await styles.revise_round(app, p, prm["sample_id"], prm["feedback"], prm.get("route", "edit"), int(prm.get("n", 3)), emit)
        elif k == "styles_combine":
            await styles.combine_round(app, p, prm["instruction"], prm["sample_ids"], int(prm.get("n", 3)), emit)
        elif k == "transcribe":
            res = await transcripts.run(app, p, prm.get("asset_id"), prm.get("kind"), prm.get("known_text"), prm.get("model"), emit)
            if res.get("as_is"):
                autogate.note(app, p, "🎵 I listened to your audio: it is music with no words, so there is nothing to transcribe and I will use it as it is (the music's own beats and sections will drive the cuts).")
            else:
                n = len(res.get("lines") or [])
                autogate.note(app, p, f"📝 The transcript of your audio is ready ({n} lines, {res.get('kind') or 'speech'}). I can read it now, so the brief and the plot will follow what is said. If any words are wrong, fix them in the Script tab.")
            emit("workflow")
        elif k == "preview":
            from . import mix
            shots = p.data["shots"]
            use_master = app.cfg.final_audio == "master" or (app.cfg.final_audio == "auto" and bool(p.master_audio()) and all(s.get("audio_start") is not None for s in shots))
            await mix.render(p, use_master, emit, final=False)
            emit("workflow")
        elif k == "look_clean":
            await app.vram.to_planner("style words")
            p.data["look_clean_result"] = await styles.clean_look(app, p, force=True)
            p.save()
            emit("workflow")
        elif k == "voices_candidates":
            c = await voices.candidates(app, prm["description"], prm.get("sample_text") or voices.SAMPLE_DEFAULT, int(prm.get("n", 3)))
            p.data.setdefault("voice_ui", {}).setdefault("candidates", {})[prm["speaker"]] = c
            p.save()
            emit("workflow")
        elif k == "voice_create":
            ref = Path(prm["ref"]) if Path(prm["ref"]).is_absolute() else voices.ROOT.parent / prm["ref"]
            rec = await voices.create(app, prm.get("name") or prm["speaker"], prm["speaker"], ref, prm.get("ref_text"), prm.get("description", ""), prm["source"], prm.get("sample_text") or voices.SAMPLE_DEFAULT,
                                      prm.get("seed"), bool(prm.get("rights_confirmed")))
            speech.state(p)["cast"][prm["speaker"]] = rec["voice_id"]
            (p.data.get("voice_ui") or {}).get("candidates", {}).pop(prm["speaker"], None)
            p.save()
            emit("workflow")
        elif k == "voice_resample":
            await voices.resample(app, prm["voice_id"], prm["text"])
            emit("workflow")
        elif k == "speech_generate":
            if not prm.get("line_ids"):
                await app.vram.to_planner("spoken form")
                await speech.prepare(app, p)
            await speech.generate(app, p, prm.get("line_ids"), emit)
            emit("workflow")
        elif k == "style_auto":
            await app.vram.to_planner("style choice")
            await autopick.pick_style(app, p, self.enqueue)
        elif k == "voices_auto":
            await autopick.cast_voices(app, p, emit)
            emit("workflow")
            try:
                await app.gate_runner(p.id, "voices")              # the speech is made: approving is what the timer would do next, so do it now
            except ValueError as e:
                autogate.note(app, p, f"⚠ The speech is not complete yet ({e}); fix it and approve the voices.")
        elif k == "link_shots":
            await writing.link_shots(app, p)
        elif k == "script_write":
            mode = prm.get("mode", "start")
            if mode == "start":
                r = await writing.start(app, p, emit)
                if r == "skipped":
                    refmode.proceed_to_style(app, p)
                elif r == "audio":
                    if not (p.data.get("transcript") or {}).get("lines"):       # already transcribed when the audio was uploaded (and maybe corrected by the user): keep it
                        self.enqueue(p.id, "transcribe", {"known_text": transcripts.find_known_text(p)})
                elif r == "as_is":                     # instrumental: no transcription, no script: only the music's own structure (beats, bars, sections) for the cuts
                    musicvideo.set_mode(p, True)
                    await musicvideo.ensure_map(app, p, force=True)
            elif mode == "rewrite":
                await writing.rewrite(app, p, prm["feedback"], prm.get("scene_ids"), emit)
            elif mode == "continue":
                await writing.continue_feature(app, p, emit)
            emit("workflow")
        elif k == "storyboard_draft":
            await app.vram.to_planner("storyboard")
            if p.data.get("music_video") and p.master_audio() and ((p.data.get("transcript") or {}).get("lines") or (p.data.get("audio_plan") or {}).get("mode") == "as_is"):
                res = await musicvideo.draft(app, p, emit)         # the song drives the edit: cuts on the beat, repeated sections reuse a motif
                app.log(f"music video storyboard: {res['shots']} shots ({res['sing']} lip-synced)" + ("; " + "; ".join(res["notes"][:3]) if res["notes"] else ""))
                return
            autogate.note(app, p, "🎬 Drafting the storyboard from the approved brief, look" + (" and transcript" if (p.data.get("transcript") or {}).get("lines") else "") + "…", for_model=False)
            if windowdraft.wanted(p):                  # a long spoken film: the audio is cut into shots by code and Qwen fills them in small structured batches (one big tool-calling turn never finished)
                res = await windowdraft.draft(app, p, emit)
                app.log(f"storyboard: {res['shots']} shots" + ("; " + "; ".join(res["notes"][:3]) if res["notes"] else ""))
                autogate.note(app, p, f"🎬 Storyboard drafted: {res['shots']} shots covering the whole audio." + (" " + "; ".join(res["notes"][:3]) if res["notes"] else ""), for_model=False)
            else:
              async for _ev in app.planner.turn(p, (DRAFT_TEXT_UPLOADED if refmode.is_uploaded(p) else DRAFT_TEXT) + script_block(p), [], internal=True):      # the instructions go to Qwen only; the chat shows the note above and Qwen's answer
                  pass
            if not p.data["shots"]:                    # Qwen ended its turn without saving anything: say so loudly (the job used to end as 'done' and the project sat idle for hours)
                autogate.note(app, p, "⚠ The storyboard draft produced no shots (Qwen ran out of room before it called save_plan). Press Generate / ask for the storyboard again; if it keeps happening, the pasted transcripts in the chat are filling its context.", for_model=False)
                raise RuntimeError("the storyboard draft saved no shots")
            linked = entity_links.auto_link_all(p)     # a shot Qwen saved without its references gets the ones its prompt names, from the start
            if linked:
                autogate.note(app, p, "🔗 Linked the references each shot's prompt names: " + "; ".join(f"{a}: {', '.join(b)}" for a, b in list(linked.items())[:12]) + ".", for_model=False)
            await writing.link_shots(app, p)           # every shot knows which script scene it covers
            if any(l["file"] for l in speech.state(p)["lines"]):
                await speech.assign_to_shots(app, p)   # which shot speaks each line, and is the speaker on screen (lip-sync) or is it a voice-over
                speech.place(app, p)                   # speech length sets the shot length
        elif k == "refs_generate":
            await refboard.generate_all(app, p, prm.get("entity_ids"), int(prm.get("n", 3)), emit)
        elif k == "refs_feedback":
            await refboard.regenerate_with_feedback(app, p, prm["entity_id"], prm["feedback"], int(prm.get("n", 3)), emit)
        elif k == "refs_vary":
            await refboard.keep_and_vary(app, p, prm["entity_id"], prm.get("candidate_id"), int(prm.get("n", 3)), emit)
        elif k == "refs_edit":
            await refboard.edit_candidate(app, p, prm["entity_id"], prm["candidate_id"], prm["text"], emit)
        elif k == "reconcile":
            await reconcile.reconcile_all(app, p, emit)
        elif k == "keyframes":
            self.retry_failed_keyframes(p, prm.get("shot_ids"))
            await Pipeline(app, p, prm.get("shot_ids"), True, ("keyframe",), None, assemble=False, escalate=False).run()
        elif k == "clips":
            await Pipeline(app, p, prm.get("shot_ids"), True, ("video",), None, assemble=False, escalate=False).run()
        elif k == "velorn_export":
            res = await velorn_export.build(app, p, name=prm.get("name"), model_audio=prm.get("model_audio"))
            p.data.setdefault("velorn_exports", []).append({"t": gates.now(), **{x: res[x] for x in ("path", "name", "shots", "clips", "seconds")}})
            p.save()
            autogate.note(app, p, f"🎞 Exported the film to Velorn: {res['path']} ({res['shots']} shots, {res['seconds']} s). Open that folder with 'Open project' in Velorn. " + " ".join(res["notes"][:2]))
            emit("workflow")
        elif k == "kf_reposition":
            await reposition.run(app, p, prm["shot_id"], prm["motion"], prm.get("source"), prm.get("target"), prm.get("seconds"), emit)
            emit("workflow")
        elif k == "clip_fix":
            await videoloras.fix_clip(app, p, prm["shot_id"], prm["lora"], prm.get("instruction", ""), prm.get("strength"), emit)
            emit("workflow")
        elif k == "kf_edit":
            await review.edit_keyframe(app, p, prm["shot_id"], emit)
        elif k == "assemble":
            await assemble_project(app, p, emit)
            p.data["stage"] = "final"
            gates.log_event(p, "advanced", stage="final", why="user approved the review")
            p.save()
        else:
            raise ValueError(f"unknown job kind {k}")
