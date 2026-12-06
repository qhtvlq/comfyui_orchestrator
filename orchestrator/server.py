"""FastAPI server: REST + SSE for the web UI."""
from __future__ import annotations

import asyncio
import time
import re
import json
import sys
import ipaddress
from urllib.parse import urlsplit
from contextlib import asynccontextmanager
from dataclasses import fields
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config as config_mod
from . import secrets as secrets_mod
from . import media
from .app import App
from .pipeline import Pipeline, assemble_project, PIPE_STAGES
from .store import entity_prompt
from . import gates
from . import refmode, audio_plan, autoanswer, entity_links, imagemeta, uploads, styles as styles_mod, queuedchat, transcripts, autogate, continuity, reposition, velorn_export, videoloras, speech, writing
from .brief import draft_brief
from .store import now
from .workflows import import_workflow

ROOT = config_mod.ROOT
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".opus"}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".avi"}


def create_app() -> FastAPI:
    app_state = App()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await app_state.startup()
        yield
        for t in app_state.tasks.values():
            t.cancel()

    api = FastAPI(title="ComfyUI Orchestrator", lifespan=lifespan)
    A = app_state
    api.state.orch = A  # for tests and tooling

    def require_local_secret_write(request: Request):
        """Allow credential changes only from a local client and same-origin browser."""
        client = request.client
        if client is None:
            raise HTTPException(403, "local access required")

        try:
            if not ipaddress.ip_address(client.host).is_loopback:
                raise HTTPException(403, "local access required")
        except ValueError:
            raise HTTPException(403, "local access required")

        host_header = request.headers.get("host", "")
        try:
            host = urlsplit("//" + host_header)
            hostname = host.hostname
            host_port = host.port
        except ValueError:
            raise HTTPException(403, "invalid local host")

        if (
            not hostname
            or host.username is not None
            or host.password is not None
            or host.path
            or host.query
            or host.fragment
        ):
            raise HTTPException(403, "invalid local host")

        hostname = hostname.lower()
        host_is_loopback = hostname == "localhost"
        if not host_is_loopback:
            try:
                host_is_loopback = ipaddress.ip_address(hostname).is_loopback
            except ValueError:
                host_is_loopback = False

        if not host_is_loopback:
            raise HTTPException(403, "local access required")

        origin = request.headers.get("origin")
        if origin is None:
            return

        try:
            parsed_origin = urlsplit(origin)
            origin_host = parsed_origin.hostname
            origin_port = parsed_origin.port
        except ValueError:
            raise HTTPException(403, "invalid origin")

        if (
            parsed_origin.scheme not in ("http", "https")
            or not origin_host
            or parsed_origin.username is not None
            or parsed_origin.password is not None
            or parsed_origin.path
            or parsed_origin.query
            or parsed_origin.fragment
        ):
            raise HTTPException(403, "invalid origin")

        scheme = request.url.scheme
        default_port = 443 if scheme == "https" else 80
        request_port = host_port if host_port is not None else default_port
        origin_default_port = 443 if parsed_origin.scheme == "https" else 80
        actual_origin_port = (
            origin_port if origin_port is not None else origin_default_port
        )

        def normalized_host(value):
            try:
                return ipaddress.ip_address(value)
            except ValueError:
                return value.lower()

        if (
            parsed_origin.scheme != scheme
            or normalized_host(origin_host) != normalized_host(hostname)
            or actual_origin_port != request_port
        ):
            raise HTTPException(403, "origin does not match local host")

    def writing_overrides(p, text: str):
        if gates.is_gated(p) and p.data.get("stage") == "intake":
            found = writing.detect_overrides(text)
            if found:
                writing.state(p).setdefault("override", {}).update(found)
                p.save()

    def project(pid: str):
        try:
            return A.store.get(pid)
        except KeyError:
            raise HTTPException(404, "no such project")

    def sse(gen):
        async def body():
            async for ev in gen:
                yield f"data: {json.dumps(ev)}\n\n"
        return StreamingResponse(body(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------------ pause / resume (whole app)
    @api.post("/api/pause")
    async def pause_app(body: dict = Body(default={})):
        return await A.pause.pause(now=bool(body.get("now")))

    @api.post("/api/resume")
    async def resume_app():
        return await A.pause.resume()

    # ------------------------------------------------------------------ status / config
    @api.get("/api/status")
    async def status():
        ollama_ok, comfy_ok = await asyncio.gather(A.ollama.alive(), A.comfy.alive())
        return {"ollama": ollama_ok, "comfy": comfy_ok, "vram": await A.vram.status(), "busy": A.busy, "pause": A.pause.status(), "activity": A.activity if A.busy else None, "server_now": time.time(),
                "planner": A.cfg.planner_model, "planner_vision": await A.ollama.has_vision(A.cfg.planner_model),
                "runner": A.cfg.runner_model if A.cfg.runner_mode != "off" else None,
                "runner_mode": A.cfg.runner_mode}

    @api.get("/api/video_families")
    def video_families():
        return A.workflows.families()

    @api.get("/api/models")
    async def models():
        try:
            return [{"name": m["name"], "size_gb": round(m["size"] / 1e9, 1), "caps": m.get("capabilities", [])}
                    for m in await A.ollama.tags()]
        except Exception as e:
            raise HTTPException(502, f"Ollama unreachable: {e}")

    @api.get("/api/config")
    def get_config():
        return {"config": A.cfg.to_dict(), "aspects": list(config_mod.ASPECTS)}

    @api.put("/api/config")
    def put_config(body: dict = Body(...)):
        cfg = A.cfg
        known = {f.name: f for f in fields(cfg)}
        for k, v in body.items():
            if k in known:
                cur = getattr(cfg, k)
                try:
                    if isinstance(cur, list):  # accept "a, b, c" or a JSON list
                        v = [x.strip() for x in v.split(",") if x.strip()] if isinstance(v, str) else list(v)
                    setattr(cfg, k, v if isinstance(cur, list) else (bool(v) if isinstance(cur, bool) else type(cur)(v)))
                except (TypeError, ValueError):
                    raise HTTPException(400, f"bad value for {k}")
        config_mod.save(cfg)
        A.reload_config()
        return {"ok": True}

    # ------------------------------------------------------------------ local provider credentials
    @api.get("/api/secrets/status")
    def secrets_status():
        try:
            return {"configured": bool(secrets_mod.get_api_key())}
        except secrets_mod.SecretsError:
            raise HTTPException(500, "local credential storage error")

    @api.put("/api/secrets/api-key")
    def put_api_key(request: Request, body: dict = Body(...)):
        require_local_secret_write(request)

        value = body.get("api_key")
        if not isinstance(value, str) or not value.strip():
            raise HTTPException(400, "api_key must be a non-empty string")

        try:
            secrets_mod.set_api_key(value)
        except ValueError:
            raise HTTPException(400, "invalid api_key")
        except secrets_mod.SecretsError:
            raise HTTPException(500, "local credential storage error")

        return {"ok": True}

    @api.delete("/api/secrets/api-key")
    def delete_api_key(request: Request):
        require_local_secret_write(request)

        try:
            secrets_mod.delete_api_key()
        except secrets_mod.SecretsError:
            raise HTTPException(500, "local credential storage error")

        return {"ok": True}

    # ------------------------------------------------------------------ maintenance lease (dev tools / scripts that need the GPU)
    @api.post("/api/maintenance/acquire")
    def maint_acquire(body: dict = Body(default={})):
        if A.busy:
            raise HTTPException(409, f"GPU busy: {A.busy}")
        A.busy = f"maintenance:{body.get('who', 'script')}"
        return {"ok": True, "busy": A.busy}

    @api.post("/api/maintenance/release")
    def maint_release():
        if (A.busy or "").startswith("maintenance:"):
            A.busy = None
        return {"ok": True}

    # ------------------------------------------------------------------ VRAM controls
    @api.post("/api/vram/{target}")
    async def vram_to(target: str):
        if A.busy:
            raise HTTPException(409, f"busy: {A.busy}")
        if target == "planner":
            await A.vram.to_planner("manual")
        elif target == "comfy":
            await A.vram.to_comfy()
        elif target == "free":
            await A.vram.to_idle()
        else:
            raise HTTPException(404)
        return await A.vram.status()

    # ------------------------------------------------------------------ model registry + look
    @api.get("/api/registry")
    def get_registry():
        from . import registry as reg_mod
        r = reg_mod.load_registry() or {"models": {}, "flags": [], "counts": {}}
        slim = {k: v for k, v in r.get("models", {}).items() if v.get("kind") in ("t2i", "edit", "lora", "upscaler", "helper", "controller", "broken") or v.get("kind") == "other"}
        return {"scanned": r.get("scanned"), "counts": r.get("counts"), "flags": r.get("flags", []), "models": slim,
                "report": A.registry_report, "no_scores": reg_mod.categories_without_scores(r) if r.get("models") else []}

    @api.post("/api/registry/rescan")
    async def rescan_registry():
        from . import registry as reg_mod
        reg, rep = await asyncio.get_event_loop().run_in_executor(None, reg_mod.rescan, A.cfg.models_dir)
        A.registry_report = {"text": reg_mod.summary_report(reg, rep), "new": rep.get("new", []), "removed": rep.get("removed", [])}
        return A.registry_report

    # ---- long-running registry jobs: LoRA test-load verification and the bake-off (both hold the GPU lock)
    def start_job(kind: str, coro_factory) -> dict:
        if A.busy:
            raise HTTPException(409, f"busy: {A.busy}")
        A.busy = f"{kind}"
        A.job = {"kind": kind, "started": __import__("time").time(), "log": [], "done": False, "result": None, "error": None}

        def say(m):
            A.job["log"].append(m)
            del A.job["log"][:-60]

        async def run():
            try:
                A.job["result"] = await coro_factory(say)
            except Exception as e:  # noqa: BLE001
                A.job["error"] = f"{type(e).__name__}: {e}"
                print(f"[{kind}] failed: {e}")
            finally:
                A.job["done"] = True
                A.busy = None
                try:
                    await A.vram.to_idle()
                except Exception:
                    pass

        A.tasks[kind] = asyncio.create_task(run())
        return {"started": kind}

    @api.post("/api/registry/verify")
    async def verify_registry(body: dict = Body(default={})):
        from .verify import verify_loras
        return start_job("verify", lambda say: verify_loras(A, body.get("ids"), say))

    @api.post("/api/bakeoff")
    async def run_bake(body: dict = Body(default={})):
        from .bakeoff import run_bakeoff
        quick = body.get("quick", True)
        return start_job("bakeoff", lambda say: run_bakeoff(A, body.get("categories"), 3 if quick else int(body.get("prompts", 8)), 1 if quick else int(body.get("seeds", 2)),
                                                          body.get("models"), say))

    @api.post("/api/benchmark")
    async def run_benchmark(body: dict = Body(default={})):
        from .bakeoff import benchmark_models
        return start_job("benchmark", lambda say: benchmark_models(A, body.get("models"), say))

    @api.get("/api/job")
    def job_status():
        j = getattr(A, "job", None)
        return j or {"kind": None}

    @api.post("/api/bakeoff/preference")
    def bake_pref(body: dict = Body(...)):
        from . import registry as reg_mod
        if not body.get("category") or not body.get("model"):
            raise HTTPException(400, "category and model required")
        reg_mod.set_preference(body["model"], body["category"], bool(body.get("preferred", True)))
        return {"ok": True}

    @api.get("/api/bakeoff/runs")
    def bake_runs():
        from .bakeoff import BAKE_DIR
        runs = []
        for d in sorted(BAKE_DIR.glob("*/results.json"), reverse=True)[:6]:
            try:
                j = json.loads(d.read_text())
                runs.append({"date": j["summary"]["date"], "categories": j["summary"]["categories"]})
            except (OSError, ValueError, KeyError, TypeError):
                continue                                  # some other tool's results.json in the folder: not a model bake-off, skip it instead of failing the whole tab
        return runs

    @api.get("/api/bakeoff/file/{rel:path}")
    def bake_file(rel: str):
        from .config import ROOT as R
        f = (R / rel).resolve()
        if R.resolve() not in f.parents or not f.is_file():
            raise HTTPException(404)
        return FileResponse(f)

    @api.post("/api/projects/{pid}/route")
    async def route_project(pid: str, body: dict = Body(default={})):
        """(Re)choose and lock the project's look. body: {hint?, model?}"""
        p = project(pid)
        if A.busy:
            raise HTTPException(409, f"busy: {A.busy}")
        A.busy = f"route:{pid}"
        A.current_pid = pid
        try:
            await A.vram.to_planner("routing")
            look = await A.router.route(p, body.get("hint") or p.data.get("look_hint", ""), body.get("model"))
        except Exception as e:
            raise HTTPException(500, f"routing failed: {e}")
        finally:
            A.busy = None
        # a new look invalidates earlier renders
        for it in p.data["shots"] + p.data.get("entities", []):
            for stg in ("keyframe",):
                if it["stages"][stg]["attempts"]:
                    p.reset_stage(it, stg)
        p.save()
        return look

    @api.delete("/api/projects/{pid}/look")
    def unlock_look(pid: str):
        p = project(pid)
        p.data.pop("look", None)
        p.save()
        return {"ok": True}

    # ------------------------------------------------------------------ workflows
    @api.get("/api/workflows")
    async def list_workflows():
        if await A.comfy.alive():
            await A.workflows.validate(await A.comfy.object_info(refresh=True))
        return [w.summary() for w in A.workflows.items.values()]

    @api.post("/api/workflows/import")
    async def wf_import(file: UploadFile = File(...), name: str = Form(...), title: str = Form(""), description: str = Form(""),
                        stage: str = Form("keyframe"), kind: str = Form("image")):
        try:
            data = json.loads((await file.read()).decode())
            wf = import_workflow(A.cfg.workflows_dir, "".join(c for c in name if c.isalnum() or c in "_-"), data,
                                 await A.comfy.object_info(), title or name, description, stage, kind)
        except Exception as e:
            raise HTTPException(400, f"import failed: {e}")
        A.workflows.reload()
        return wf.summary()

    @api.delete("/api/workflows/{name}")
    def wf_delete(name: str):
        for suffix in (".json", ".meta.json"):
            (Path(A.cfg.workflows_dir) / f"{name}{suffix}").unlink(missing_ok=True)
        A.workflows.reload()
        return {"ok": True}

    # ------------------------------------------------------------------ projects
    @api.get("/api/projects")
    def list_projects():
        return A.store.list()

    @api.post("/api/projects")
    def create_project(body: dict = Body(default={})):
        p = A.store.create(body.get("title") or "Untitled project", A.cfg.video_family)
        if body.get("aspect"):
            p.set_aspect(body["aspect"])
            p.save()
        return p.data

    @api.get("/api/projects/{pid}")
    def get_project(pid: str):
        d = dict(project(pid).data)
        d["busy"] = A.busy if (A.busy or "").endswith(pid) else None
        d["server_now"] = __import__("time").time()                  # lets the browser show the auto-answer countdown without trusting its own clock
        return d

    @api.delete("/api/projects/{pid}")
    def delete_project(pid: str):
        autoanswer.cancel(A, project(pid))
        A.store.delete(pid)
        return {"ok": True}

    @api.patch("/api/projects/{pid}")
    def patch_project(pid: str, body: dict = Body(...)):
        p = project(pid)
        if "title" in body:
            p.data["title"] = str(body["title"])[:120]
        if "aspect" in body:
            p.set_aspect(body["aspect"])
        for k in ("fps",):
            if k in body:
                p.data["settings"][k] = int(body[k])
        if body.get("video_family"):
            if body["video_family"] not in A.workflows.families():
                raise HTTPException(400, f"unknown video model; available: {A.workflows.families()}")
            p.data["settings"]["video_family"] = body["video_family"]
        if "plan" in body and isinstance(body["plan"], dict):
            p.data["plan"].update({k: str(v) for k, v in body["plan"].items() if k in ("title", "logline", "script")})
        p.save()
        return p.data

    @api.get("/api/projects/{pid}/files/{rel:path}")
    def get_file(pid: str, rel: str):
        p = project(pid)
        try:
            f = p.abs(rel)
        except ValueError:
            raise HTTPException(400)
        if not f.exists() or not f.is_file():
            raise HTTPException(404)
        return FileResponse(f)

    # ------------------------------------------------------------------ assets
    async def transcribe(pid: str, aid: str):
        p = A.store.get(pid)
        a = p.asset(aid)
        py = Path(A.cfg.whisper_python)
        if not py.exists():
            a["transcribing"] = False
            p.save()
            return
        out = p.dir / "assets" / f"{aid}.transcript.json"
        try:
            proc = await asyncio.create_subprocess_exec(str(py), str(ROOT / "scripts/whisper_cli.py"), str(p.abs(a["path"])),
                                                        A.cfg.whisper_model, str(out),
                                                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            _, err = await proc.communicate()
            if proc.returncode == 0 and out.exists():
                j = json.loads(out.read_text())
                a["transcript"] = j["segments"]
                a["language"] = j.get("language")
            else:
                p.log(f"transcription failed: {err.decode()[-300:]}", "warn")
        except Exception as e:
            p.log(f"transcription failed: {e}", "warn")
        a["transcribing"] = False
        p.save()
        A.bus(pid).emit("project")

    @api.post("/api/projects/{pid}/assets")
    async def add_asset(pid: str, file: UploadFile = File(...), role: str = Form("reference"), note: str = Form("")):
        p = project(pid)
        ext = Path(file.filename or "").suffix.lower()
        kind = "image" if ext in IMAGE_EXT else "audio" if ext in AUDIO_EXT else "video" if ext in VIDEO_EXT else None
        if not kind:
            raise HTTPException(400, f"unsupported file type '{ext}'")
        a = p.add_asset(file.filename or f"upload{ext}", await file.read(), kind, role if kind != "audio" else "master", note)
        if kind == "image" and a.get("role") not in ("reference", "style"):
            a["role"] = "reference"
        path = p.abs(a["path"])
        try:
            if kind == "image":
                a.update(media.image_info(path))
                a["meta"] = imagemeta.read(path)          # how it was made, when the file carries its recipe (ComfyUI graph, A1111 text, InvokeAI...); None otherwise
            else:
                info = await media.probe(path)
                a["duration"] = info["duration"]
        except Exception as e:
            p.log(f"could not probe {a['name']}: {e}", "warn")
        if kind == "audio":
            # Old one-button projects keep the upload-time transcript. Workflow projects transcribe through the job queue (below) so the transcript is there for the BRIEF: what is said in the audio is the story.
            a["transcribing"] = (not gates.is_gated(p)) and Path(A.cfg.whisper_python).exists() and not audio_plan.INSTRUMENTAL.search(audio_plan.user_text(p))
        p.save()
        if kind == "audio" and a["transcribing"]:
            asyncio.create_task(transcribe(pid, a["id"]))
        elif kind == "audio" and gates.is_gated(p):
            said, _ = audio_plan.explicit(audio_plan.user_text(p))
            if said is None and not (p.data.get("transcript") or {}).get("lines") and not transcripts.pending(p):
                # transcribe now (the job classifies the audio first and sets music with no words aside as instrumental), unless the user already said what it is
                A.jobq.enqueue(pid, "transcribe", {"asset_id": a["id"], "known_text": transcripts.find_known_text(p)})
        return a

    @api.patch("/api/projects/{pid}/assets/{aid}")
    def patch_asset(pid: str, aid: str, body: dict = Body(...)):
        """Change what an uploaded picture is for: 'reference' = something that appears in the film (a product, a character, a prop), 'style' = the film should look like it."""
        p = project(pid)
        a = p.asset(aid)
        if not a:
            raise HTTPException(404)
        if "role" in body:
            if a["kind"] != "image" or body["role"] not in ("reference", "style"):
                raise HTTPException(400, "only a picture can be a 'reference' (appears in the film) or a 'style' reference (the film looks like it)")
            a["role"] = body["role"]
            if body["role"] == "style":
                for e in p.data.get("entities", []):                       # a style picture is not a subject: no entity uses it as its own image
                    if e.get("user_asset") == a["id"]:
                        raise HTTPException(409, f"{e['name']} uses this picture as its reference image; remove that first")
        if "note" in body:
            a["note"] = str(body["note"])[:300]
        p.save()
        return a

    @api.delete("/api/projects/{pid}/assets/{aid}")
    def del_asset(pid: str, aid: str):
        p = project(pid)
        a = p.asset(aid)
        if not a:
            raise HTTPException(404)
        p.abs(a["path"]).unlink(missing_ok=True)
        p.data["assets"].remove(a)
        for s in p.data["shots"]:
            if a["id"] in s["refs"]:
                s["refs"].remove(a["id"])
        for e in p.data.get("entities", []):
            if e.get("user_asset") == a["id"]:
                e["user_asset"] = None
                p.reset_stage(e, "keyframe")
                p.invalidate_entity(e)
        p.save()
        return {"ok": True}

    # ------------------------------------------------------------------ chat
    def tag_style_references(p, text: str, asset_ids: list[str]) -> list[str]:
        """"This is the style reference" said in a message with pictures attached: those pictures ARE the style reference (the app acts on the role, not on what was said)."""
        if not asset_ids or not styles_mod.says_style_reference(text or ""):
            return []
        done = []
        for aid in asset_ids:
            a = p.asset(aid)
            if a and a["kind"] == "image" and a.get("role") != "style" and not any(e.get("user_asset") == a["id"] for e in p.data.get("entities", [])):
                a["role"] = "style"
                done.append(a["id"])
        if done:
            p.save()
            autogate.note(A, p, f"🎨 Marked {', '.join(done)} as a style reference: the film will be made to look like it (change it in the Assets tab if that is wrong).", for_model=False)
        return done

    async def run_turn(pid: str, text: str | None, asset_ids: list[str], q: asyncio.Queue | None = None, auto: bool = False) -> None:
        """One chat turn (the caller has set A.busy). Events go to the open request when there is one (q); an automatic turn has none, so its events go to the project's
        event stream instead and the UI refreshes from the saved project. Used by the chat endpoint and by the auto-answer timer, so both behave identically."""
        p = A.store.get(pid)

        async def put(ev: dict):
            if q is not None:
                await q.put(ev)
            elif ev.get("type") not in ("token", "thinking"):
                A.bus(pid).emit(ev["type"], **{k: v for k, v in ev.items() if k != "type"})
        start = None
        if not auto and text is not None:
            writing_overrides(p, text or "")
        try:
            async for ev in A.planner.turn(p, (text or "(attached files)") if text is not None else None, asset_ids, auto=auto):
                if ev["type"] == "start_generation":
                    start = ev
                await put(ev)
        except Exception as e:
            p.log(f"chat error: {e}", "error")
            await put({"type": "error", "msg": f"{type(e).__name__}: {e}"})
        finally:
            A.busy = None
            p.save()
        if gates.is_gated(p) and p.data.get("stage") == "intake" and not p.data["brief"].get("confirmed") and p.data["messages"]:
            try:  # the app turns the conversation into an editable brief
                A.busy = f"chat:{pid}"
                await draft_brief(A, p)
                await put({"type": "brief", "brief": p.data["brief"]})
            except Exception as e:
                p.log(f"brief draft failed: {e}", "warn")
            finally:
                A.busy = None
        if start:
            started = await step_workflow(p, start.get("shot_ids"), None) if gates.is_gated(p) else launch_pipeline(pid, start.get("shot_ids"), start.get("review", True))
            await put({"type": "pipeline_started" if started else "error", "msg": "" if started else "could not start generation (busy)"})
        else:
            try:
                await autoanswer.arm(A, p)           # did the assistant just ask something? start the countdown to its own recommendation
            except Exception as e:  # noqa: BLE001
                p.log(f"auto-answer check failed: {e}", "warn")
        if q is not None:
            await q.put(None)
        else:
            A.bus(pid).emit("project")

    async def auto_turn(pid: str, text: str, auto: bool = True) -> None:
        """Called by the auto-answer timer once the countdown ended and the GPU is free."""
        queuedchat.release(A.store.get(pid))
        A.busy = f"chat:{pid}"
        A.current_pid = pid
        A.bus(pid).emit("phase", phase="planner", msg="No reply, so the assistant is going ahead…")
        await run_turn(pid, text, [], None, auto=True)
        A.bus(pid).emit("idle")
    A.turn_runner = auto_turn

    async def deliver_queued(pid: str) -> None:
        """Qwen can run again: read and answer everything the user said while the GPU was busy."""
        p = A.store.get(pid)
        if not queuedchat.release(p):
            return
        A.busy = f"chat:{pid}"
        A.current_pid = pid
        A.bus(pid).emit("phase", phase="planner", msg="Reading what you wrote while I was busy…")
        await run_turn(pid, None, [], None)
        A.bus(pid).emit("idle")
    A.queue_runner = deliver_queued

    @api.post("/api/projects/{pid}/chat/hold")
    def chat_hold(pid: str):
        """'Wait, I'll answer': drop the countdown (the assistant waits for you)."""
        autoanswer.cancel(A, project(pid), keep_chain=True)
        return {"ok": True}

    @api.post("/api/projects/{pid}/chat/go_now")
    def chat_go_now(pid: str):
        if not autoanswer.go_now(project(pid)):
            raise HTTPException(409, "nothing is waiting for an answer")
        return {"ok": True}

    @api.post("/api/projects/{pid}/decision/hold")
    def decision_hold(pid: str):
        """'Wait, I'll decide': the timer stops for this decision."""
        return {"ok": autogate.hold(A, project(pid))}

    @api.post("/api/projects/{pid}/decision/go_now")
    def decision_go_now(pid: str):
        if not autogate.go_now(project(pid)):
            raise HTTPException(409, "nothing is waiting for a decision")
        return {"ok": True}

    @api.post("/api/projects/{pid}/chat/typing")
    def chat_typing(pid: str):
        """The user is typing an answer: keep the countdown from firing for a minute at least."""
        autogate.touch(A, pid)
        return {"extended": autoanswer.touch(project(pid))}

    @api.post("/api/projects/{pid}/chat")
    async def chat(pid: str, body: dict = Body(...)):
        p = project(pid)
        text = (body.get("text") or "").strip()
        asset_ids = body.get("assets") or []
        if not text and not asset_ids:
            raise HTTPException(400, "empty message")
        if A.busy or A.pause.paused:
            # not refused: saved now, read by Qwen as soon as it can run again (queuedchat.py)
            autoanswer.cancel(A, p)
            writing_overrides(p, text)
            tag_style_references(p, text, asset_ids)
            queuedchat.queue_message(p, text, asset_ids)
            A.bus(pid).emit("project")
            return {"queued": True, "busy": A.busy or "paused"}
        autoanswer.cancel(A, p)                       # the user answered: no automatic reply, and the chain of automatic replies starts over
        queuedchat.release(p)                         # anything left while the GPU was busy is read in this turn
        tag_style_references(p, text, asset_ids)
        A.busy = f"chat:{pid}"
        A.current_pid = pid
        q: asyncio.Queue = asyncio.Queue()
        A.tasks[f"chat:{pid}"] = asyncio.create_task(run_turn(pid, text, asset_ids, q))

        async def gen():
            while True:
                ev = await q.get()
                if ev is None:
                    return
                yield ev
        return sse(gen())

    @api.post("/api/projects/{pid}/chat/clear")
    def clear_chat(pid: str):
        p = project(pid)
        p.data["messages"] = []
        p.save()
        return {"ok": True}

    # ------------------------------------------------------------------ generation
    def launch_pipeline(pid: str, shot_ids=None, review=True, stages=None, entity_ids=None) -> bool:
        p = A.store.get(pid)
        if A.busy:
            return False
        autoanswer.cancel(A, p, keep_chain=True)      # generation is starting: a question asked before it is moot
        stages = tuple(stages) if stages else PIPE_STAGES
        if "refs" not in stages:  # shots wait for their references, so pending ones must always be rendered first
            stages = ("refs",) + stages
        pl = Pipeline(A, p, shot_ids, review, stages, entity_ids)

        async def run():
            try:
                await pl.run()
            except asyncio.CancelledError:
                pass
            except Exception as e:
                A.bus(pid).emit("error", msg=str(e))
            finally:
                A.busy = None
                A.bus(pid).emit("idle")

        A.busy = f"pipeline:{pid}"
        A.current_pid = pid
        A.tasks[f"pipeline:{pid}"] = asyncio.create_task(run())
        return True

    async def step_workflow(p, shot_ids=None, stages=None) -> bool:
        """Generate on a workflow project: do the next step through the proper gates and jobs (the old one-button pipeline skipped them and stopped on its own). A redo of given shots
        re-queues just those jobs; otherwise it does what the decision timer would do now (approve what is on screen / pick the best / render what is left)."""
        autoanswer.cancel(A, p, keep_chain=True)
        if shot_ids is not None or stages:
            if p.data.get("stage") in ("keyframes", "clips", "review", "final"):
                kinds = [k for k, st in (("keyframes", "keyframe"), ("clips", "video")) if not stages or st in stages]
                for k in kinds:
                    A.jobq.enqueue(p.id, k, {"shot_ids": shot_ids})
                return bool(kinds)
        sit = autogate.waiting_on(A, p)
        if not sit:
            return False
        await autogate.perform(A, p, sit, "You pressed Generate")
        return True

    @api.post("/api/projects/{pid}/generate")
    async def generate(pid: str, body: dict = Body(default={})):
        p = project(pid)
        if not p.data["shots"]:
            raise HTTPException(400, "no plan yet — chat with the planner first")
        if A.busy and not gates.is_gated(p):
            raise HTTPException(409, f"busy: {A.busy}")
        ids = body.get("shot_ids")
        ent_ids = body.get("entity_ids")
        stages = body.get("stages") or list(PIPE_STAGES)
        if body.get("redo"):  # force regeneration of the selected shots/stages
            for s_ in p.data["shots"]:
                if ids is None or s_["id"] in ids:
                    for stg in stages:
                        if stg in ("keyframe", "video"):
                            p.reset_stage(s_, stg)
            if "refs" in stages:
                used = {x for s_ in p.data["shots"] if ids is None or s_["id"] in ids for x in s_.get("entities", [])}
                for e in p.data.get("entities", []):
                    if (ent_ids and e["id"] in ent_ids) or (not ent_ids and e["id"] in used):
                        if not e.get("user_asset"):
                            p.reset_stage(e, "keyframe")
                        p.invalidate_entity(e)
            p.save()
        if gates.is_gated(p) and p.data.pop("gate_resumes", None):       # you pressed Generate: the cap on automatic retries starts over
            p.save()
        try:
            started = await (step_workflow(p, ids, body.get("stages")) if gates.is_gated(p) else asyncio.sleep(0, launch_pipeline(pid, ids, body.get("review", True), stages, ent_ids)))
        except ValueError as e:
            raise HTTPException(400, str(e))
        if gates.is_gated(p) and not started:
            return {"started": False, "why": "nothing is waiting for a decision right now (a job is running, or the workflow is not at a step Generate can take)"}
        return {"started": True}

    @api.post("/api/projects/{pid}/cancel")
    async def cancel(pid: str):
        t = A.tasks.get(f"pipeline:{pid}")
        if t and not t.done():
            t.cancel()
            return {"cancelled": True}
        return {"cancelled": False}

    @api.post("/api/projects/{pid}/assemble")
    async def assemble(pid: str):
        p = project(pid)
        if A.busy:
            raise HTTPException(409, f"busy: {A.busy}")
        A.busy = f"assemble:{pid}"
        A.current_pid = pid
        try:
            f = await assemble_project(A, p, lambda t, **k: A.bus(pid).emit(t, **k))
        except Exception as e:
            raise HTTPException(500, f"assembly failed: {e}")
        finally:
            A.busy = None
        if not f:
            raise HTTPException(400, "nothing rendered yet")
        return {"final": f}

    @api.get("/api/projects/{pid}/manifest")
    def manifest(pid: str):
        p = project(pid)
        p.write_manifest()
        return p.manifest()

    @api.post("/api/projects/{pid}/critic_tests")
    def add_critic_test(pid: str, body: dict = Body(...)):
        """Add an attempt to critic_tests/: a defect the critic MISSED (bad) or a false alarm on a clean asset (good)."""
        import shutil
        p = project(pid)
        s = p.shot(body.get("shot_id", "")) or p.entity(body.get("shot_id", ""))
        stage, idx = body.get("stage", "keyframe"), body.get("index")
        if not s or stage not in s["stages"]:
            raise HTTPException(404)
        atts = s["stages"][stage]["attempts"]
        if not isinstance(idx, int) or not (0 <= idx < len(atts)) or not atts[idx].get("file"):
            raise HTTPException(400, "bad attempt index")
        good = bool(body.get("good"))
        src = p.abs(atts[idx]["file"])
        d = ROOT / "critic_tests" / ("good" if good else "bad")
        d.mkdir(parents=True, exist_ok=True)
        name = f"{p.id}_{s['id']}_{stage}_a{atts[idx]['n']}"
        shutil.copy(src, d / f"{name}{src.suffix}")
        label = {"check": body.get("check") or ("vid_anatomy" if stage == "video" else "kf_anatomy"), "defect": body.get("defect", ""),
                 "item": body.get("item", ""), "location_hint": body.get("location_hint") or [], "shot_description": s.get("description", ""),
                 "prompt": atts[idx]["prompt"], "source": f"{p.id}/{atts[idx]['file']}", "added_by": "human"}
        (d / f"{name}.json").write_text(json.dumps(label, indent=2))
        return {"saved": f"critic_tests/{'good' if good else 'bad'}/{name}{src.suffix}"}

    @api.get("/api/projects/{pid}/events")
    async def events(pid: str, since: int = 0):
        project(pid)
        return sse(A.bus(pid).stream(since))

    # ------------------------------------------------------------------ gated workflow: state, brief, approvals, changes, jobs
    def wf_state(p) -> dict:
        d = p.data
        recs = gates.asset_records(p)
        by = {}
        for r in recs:
            by[r["status"]] = by.get(r["status"], 0) + 1
        return {"workflow": d.get("workflow", "legacy"), "stage": d.get("stage"), "stages": [{"id": s, "label": gates.STAGE_LABEL[s]} for s in gates.STAGES],
                "gates": d.get("gates"), "awaiting": d.get("awaiting"), "auto_continue": d.get("auto_continue", False), "references_mode": refmode.mode(p), "brief": d.get("brief"),
                "stale": d.get("stale", []), "reconcile": [r for r in d.get("reconcile_log", []) if r.get("conflicts")][-8:], "asset_counts": by, "look_bible": bool(d.get("look_bible")),
                "can": {s: gates.can_enter(p, s)[0] for s in gates.STAGES} if gates.is_gated(p) else {},
                "history": d.get("history", [])[-12:]}

    @api.get("/api/projects/{pid}/workflow")
    def get_workflow(pid: str):
        return wf_state(project(pid))

    @api.get("/api/projects/{pid}/assets_flat")
    def assets_flat(pid: str):
        return gates.asset_records(project(pid))

    @api.put("/api/projects/{pid}/brief")
    def put_brief(pid: str, body: dict = Body(...)):
        p = project(pid)
        if not gates.is_gated(p):
            raise HTTPException(400, "legacy project")
        b = p.data["brief"]
        for k in ("premise", "tone", "audience", "notes"):
            if k in body:
                b[k] = str(body[k])
        if "target_length_s" in body:
            b["target_length_s"] = float(body["target_length_s"]) if body["target_length_s"] not in (None, "") else None
        for k in ("must_have", "avoid"):
            if k in body:
                b[k] = [x.strip() for x in (body[k].split("\n") if isinstance(body[k], str) else body[k]) if str(x).strip()]
        if body.get("aspect") in ("16:9", "9:16", "1:1"):
            b["aspect"] = body["aspect"]
            p.set_aspect(body["aspect"])
        if p.data["gates"]["brief"] and gates.stage_index(p.data["stage"]) > 0:  # editing an approved brief is a project-level change: informational only
            gates.log_event(p, "brief_edited")
        else:
            b["confirmed"] = False
        p.save()
        return wf_state(p)

    @api.post("/api/projects/{pid}/brief/draft")
    async def brief_draft(pid: str):
        p = project(pid)
        if A.busy:
            raise HTTPException(409, f"busy: {A.busy}")
        A.busy = f"brief:{pid}"
        try:
            await A.vram.to_planner("brief")
            await draft_brief(A, p)
        finally:
            A.busy = None
        return wf_state(p)

    def approve_and_continue(pid: str, gate: str) -> None:
        """Approve a gate and start the next stage's work. Used by the Approve buttons AND by the decision timer (autogate.py), so both do exactly the same thing."""
        p = project(pid)
        autoanswer.cancel(A, p, keep_chain=True)      # the user acted on a screen: whatever the chat asked is answered by that
        prep = refmode.prepare_for_clips(p, A.cfg.video_family) if gate == "references" and refmode.is_uploaded(p) else None      # checked BEFORE approving: a problem leaves the step open
        nxt = writing.approve_script(p) if gate == "script" else gates.approve_gate(p, gate)
        p.data.pop("awaiting", None)
        p.data["pending_gate"] = None
        p.save()
        # approvals start the next stage's work (stages 3 and 4 then run on their own)
        if gate == "brief":
            A.jobq.enqueue(pid, "script_write", {"mode": "start"})       # route, write and review the script (or skip it) before any images are made
        elif gate == "script":
            if nxt == "style":
                refmode.proceed_to_style(A, p)
            else:
                speech.sync_lines(p)                                      # the dialogue of the approved script becomes the lines to cast and speak
        elif gate == "voices":
            refmode.proceed_to_style(A, p)
        elif gate == "references" and refmode.straight_to_clips(p):
            for n_ in prep or []:
                autogate.note(A, p, "ℹ " + n_ + ".", for_model=False)
            for s_ in p.data["shots"]:
                continuity.sync_keyframe(p, s_)                     # no keyframes in this mode: they count as done
            p.data["auto_continue"] = True
            gates.settle_stage(p)                                   # keyframes done -> the clips step
            A.jobq.enqueue(pid, "clips", {})
        elif gate == "references":
            linked = entity_links.auto_link_all(p, only_unrendered=True)             # safety net: a shot with no references listed gets the ones its prompt names
            if linked:
                autogate.note(A, p, "🔗 Some shots had no references attached, so I linked the ones their prompts name: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in list(linked.items())[:12]) + ".", for_model=False)
            A.jobq.enqueue(pid, "reconcile", {})      # prompts are made to match the approved reference images, then the keyframes run
            A.jobq.enqueue(pid, "keyframes", {})
        elif gate == "keyframes":
            A.jobq.enqueue(pid, "clips", {})

    async def gate_runner(pid: str, gate: str) -> None:
        approve_and_continue(pid, gate)
    A.gate_runner = gate_runner

    @api.post("/api/projects/{pid}/gate/{gate}/approve")
    def gate_approve(pid: str, gate: str):
        try:
            approve_and_continue(pid, gate)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return wf_state(project(pid))

    @api.post("/api/projects/{pid}/auto_continue")
    def set_auto_continue(pid: str, body: dict = Body(...)):
        p = project(pid)
        p.data["auto_continue"] = bool(body.get("value"))
        if p.data["auto_continue"] and p.data.get("awaiting") == "keyframe_checkpoint":
            gates.approve_gate(p, "keyframes")
            p.data.pop("awaiting", None)
            A.jobq.enqueue(pid, "clips", {})
        p.save()
        return wf_state(p)

    @api.post("/api/projects/{pid}/change/plan")
    def change_plan(pid: str, body: dict = Body(...)):
        """What would this change make stale, how many assets, how long? Nothing is modified."""
        p = project(pid)
        try:
            speed = None
            return gates.plan_change(p, body, speed)
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, f"bad change: {e}")

    @api.post("/api/projects/{pid}/change/apply")
    def change_apply(pid: str, body: dict = Body(...)):
        """Apply a change AFTER the user confirmed the plan (approved work is never regenerated silently)."""
        p = project(pid)
        if not body.get("confirm"):
            raise HTTPException(400, "confirmation required: call /change/plan, show it to the user, then send confirm=true")
        change = {k: v for k, v in body.items() if k != "confirm"}
        try:
            plan = gates.apply_change(p, change)
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, f"bad change: {e}")
        return {"plan": plan, "workflow": wf_state(p)}

    @api.get("/api/projects/{pid}/jobs")
    def list_jobs(pid: str):
        return gates.JobLog(project(pid).dir).load()[-40:]

    @api.post("/api/projects/{pid}/jobs/{jid}/{action}")
    async def job_action(pid: str, jid: str, action: str):
        p = project(pid)
        jl = gates.JobLog(p.dir)
        if action == "cancel":
            t = A.tasks.get(f"pipeline:{pid}")
            if t and not t.done():
                t.cancel()
            jl.update(jid, status="cancelled", finished=__import__("time").time())
        elif action == "pause":
            jl.update(jid, status="paused")
            t = A.tasks.get(f"pipeline:{pid}")
            if t and not t.done():
                t.cancel()
        elif action == "resume":
            jl.update(jid, status="queued")
            A.jobq.q.put_nowait((pid, jid))
        else:
            raise HTTPException(404)
        return jl.load()[-10:]

    from . import workflow_api, audio_api, speech_api
    workflow_api.register(api, A, project, wf_state)
    audio_api.register(api, A, project)
    speech_api.register(api, A, project)

    # ------------------------------------------------------------------ shots
    # ------------------------------------------------------------------ "replace with my own image"
    async def _own_image(pid: str, what: str, key: str, file: UploadFile, confirm: bool, crop: bool):
        p = project(pid)
        data = await file.read()
        try:
            res = (uploads.replace_reference(p, key, data, file.filename or "upload", confirm) if what == "reference"
                   else uploads.replace_keyframe(p, key, data, file.filename or "upload", confirm, crop))
        except KeyError:
            raise HTTPException(404, f"no such {what}")
        except ValueError as e:
            raise HTTPException(400, str(e))
        if res.get("requires_confirmation"):
            raise HTTPException(409, {"requires_confirmation": True, "plan": res["plan"]})
        A.bus(pid).emit("project")
        return res

    @api.post("/api/projects/{pid}/references/{eid}/upload")
    async def upload_reference(pid: str, eid: str, file: UploadFile = File(...), confirm: bool = Form(False)):
        """Use my own picture for this reference: it becomes one more option and is chosen at once."""
        return await _own_image(pid, "reference", eid, file, confirm, False)

    @api.post("/api/projects/{pid}/shots/{sid}/keyframe/upload")
    async def upload_keyframe(pid: str, sid: str, file: UploadFile = File(...), confirm: bool = Form(False), crop: bool = Form(True)):
        """Use my own picture as this shot's keyframe (cropped to the project's frame unless crop=false)."""
        return await _own_image(pid, "keyframe", sid, file, confirm, crop)

    @api.post("/api/projects/{pid}/shots/{sid}/keyframe/from_asset")
    def keyframe_from_asset(pid: str, sid: str, body: dict = Body(...)):
        """Use an already uploaded picture (from the Assets tab) as this shot's keyframe."""
        p = project(pid)
        if not p.shot(sid):
            raise HTTPException(404, "no such shot")
        try:
            res = uploads.use_asset_as_keyframe(p, sid, body.get("asset_id", ""), bool(body.get("confirm")), body.get("crop", True))
        except ValueError as e:
            raise HTTPException(400, str(e))
        if res.get("requires_confirmation"):
            raise HTTPException(409, {"requires_confirmation": True, "plan": res["plan"]})
        A.bus(pid).emit("project")
        return res

    @api.post("/api/projects/{pid}/export/velorn")
    async def export_velorn(pid: str, body: dict = Body(default={})):
        """Write the film as a NEW Velorn project folder (picture in order, dialogue / effects / music on their own tracks, a marker per shot)."""
        p = project(pid)
        try:
            res = await velorn_export.build(A, p, name=body.get("name"), model_audio=body.get("model_audio"))
        except ValueError as e:
            raise HTTPException(400, str(e))
        p.data.setdefault("velorn_exports", []).append({"t": gates.now(), **{x: res[x] for x in ("path", "name", "shots", "clips", "seconds")}})
        p.save()
        return res

    @api.post("/api/projects/{pid}/link_references")
    def link_references(pid: str):
        """Attach to every shot that has no references listed the ones its keyframe prompt names. Returns {shot: [names]}; nothing is re-rendered (see /generate with redo for that)."""
        p = project(pid)
        changed = entity_links.auto_link_all(p)
        return {"linked": changed, "count": len(changed), "rendered": [sid for sid in changed if p.shot(sid)["stages"]["keyframe"]["status"] in ("done", "generated")]}

    @api.get("/api/video_loras")
    def video_loras_list(pid: str | None = None):
        """Every video LoRA the app knows, with whether it is usable here and why not."""
        return videoloras.listing(A, A.store.get(pid) if pid else None)

    @api.post("/api/projects/{pid}/shots/{sid}/fix")
    def fix_shot_clip(pid: str, sid: str, body: dict = Body(...)):
        """Make a changed version of the clip with a repair / effect LoRA (a job; the original stays as an earlier attempt)."""
        p = project(pid)
        s = p.shot(sid)
        e = videoloras.get(body.get("lora", ""))
        if not s or not e or e["route"] != "v2v":
            raise HTTPException(400, "pick a repair LoRA for an existing clip")
        why = videoloras.status(A, p, e, s)
        if why:
            raise HTTPException(400, f"{e['name']} cannot be used: {why}")
        if not p.final_file(s, "video"):
            raise HTTPException(400, "this shot has no finished clip yet")
        return A.jobq.enqueue(pid, "clip_fix", {"shot_id": sid, "lora": e["id"], "instruction": str(body.get("instruction") or ""), "strength": body.get("strength")})

    @api.post("/api/projects/{pid}/shots/{sid}/reposition")
    def reposition_shot_keyframe(pid: str, sid: str, body: dict = Body(...)):
        """Fix the keyframe's arrangement by animating an image so the pieces move into place, then using the frame where they are right (a job)."""
        p = project(pid)
        s = p.shot(sid)
        if not s:
            raise HTTPException(404)
        try:
            reposition.resolve_source(p, s, body.get("source"))
        except ValueError as e:
            raise HTTPException(400, str(e))
        if not str(body.get("motion") or "").strip():
            raise HTTPException(400, "say what should move and where it should end up")
        return A.jobq.enqueue(pid, "kf_reposition", {"shot_id": sid, "motion": body["motion"], "source": body.get("source"), "target": body.get("target"), "seconds": body.get("seconds")})

    @api.post("/api/projects/{pid}/shots/{sid}/sheet")
    def shot_sheet(pid: str, sid: str):
        """The reference sheet of a shot (every character / location / prop it lists, laid out on one canvas): what an Ingredients clip is made from. Built fresh from the current references."""
        from . import ingredients
        p = project(pid)
        s = p.shot(sid)
        if not s:
            raise HTTPException(404)
        items = ingredients.panels(p, s)
        have = {i["id"] for i in items}
        missing = [e["name"] for e in (p.entity(x) for x in s.get("entities", [])) if e and e["id"] not in have]
        if continuity.mode(s) == "h3_refs":                           # MiniMax H3: separate numbered pictures, no composite sheet
            from . import h3refs
            use = h3refs.panels(p, s)
            action = (s.get("motion_prompt") or s.get("description") or s["title"]).strip()
            return {"kind": "pictures", "file": None, "missing": missing, "t": time.time(), "prompt": h3refs.prompt_for(use, action) if use else "",
                    "panels": [{"n": i, "id": x["id"], "name": x["name"], "type": x["type"], "file": x["file"]} for i, x in enumerate(use, 1)]}
        if not items:
            return {"file": None, "panels": [], "missing": missing, "size": None}
        size = ingredients.size_for(p.canvas())
        rel = f"shots/{sid}/sheet_preview.png"
        placed = ingredients.compose(p, items, size, p.dir / rel)
        action = (s.get("motion_prompt") or s.get("description") or s["title"]).strip()
        return {"file": rel, "size": list(size), "t": time.time(), "missing": missing, "prompt": ingredients.prompt_for(placed, size, action),
                "panels": [{"id": i["id"], "name": i["name"], "type": i["type"]} for i in placed]}

    @api.patch("/api/projects/{pid}/shots/{sid}")
    def patch_shot(pid: str, sid: str, body: dict = Body(...)):
        p = project(pid)
        s = p.shot(sid)
        if not s:
            raise HTTPException(404)
        changed = A.planner._apply_shot_fields(p, s, {**body, "reference_assets": body.get("refs", body.get("reference_assets"))})
        if "video_family" in body and (body["video_family"] or None) != s.get("video_family"):
            s["video_family"] = body["video_family"] or None
            changed.append("kind")  # forces the clip to be marked for regeneration below
        if {"keyframe_prompt", "refs", "entities"} & set(changed):
            p.reset_stage(s, "keyframe")
        elif {"motion_prompt", "duration", "audio_start", "audio_end", "kind", "continuity", "segment_prompts", "end_from", "end_change", "video_loras", "guide_prompt", "motion_engine"} & set(changed):
            p.reset_stage(s, "video")
        continuity.sync_keyframe(p, s)
        p.save()
        return {**s, "_problems": ((continuity.problems(A, p, s) if s.get("kind") == "video" else []) + (getattr(A.planner, "_lora_notes", None) or []))}

    @api.patch("/api/projects/{pid}/entities/{eid}")
    def patch_entity(pid: str, eid: str, body: dict = Body(...)):
        p = project(pid)
        e = p.entity(eid)
        if not e:
            raise HTTPException(404)
        changed = False
        if "visual" in body and body["visual"].strip() != e["visual"]:
            e["visual"] = body["visual"].strip()
            e["keyframe_prompt"] = entity_prompt(e["entity_type"], e["visual"], p.data["plan"].get("style", ""))
            changed = True
        if "keyframe_prompt" in body and body["keyframe_prompt"].strip() != e["keyframe_prompt"]:
            e["keyframe_prompt"] = body["keyframe_prompt"].strip()
            changed = True
        if "user_asset" in body:
            ua = body["user_asset"] or None
            if ua and not (p.asset(ua) and p.asset(ua)["kind"] == "image"):
                raise HTTPException(400, "unknown image asset")
            if ua != e.get("user_asset"):
                e["user_asset"] = ua
                changed = True
        if changed:
            if e.get("user_asset"):
                e["stages"]["keyframe"]["status"] = "done"
            else:
                p.reset_stage(e, "keyframe")
            p.invalidate_entity(e)
        p.save()
        return e

    @api.post("/api/projects/{pid}/shots/{sid}/select")
    def select_attempt(pid: str, sid: str, body: dict = Body(...)):
        p = project(pid)
        s = p.shot(sid) or p.entity(sid)
        stage, idx = body.get("stage"), body.get("index")
        if not s or stage not in s["stages"]:
            raise HTTPException(404)
        st = s["stages"][stage]
        if not (isinstance(idx, int) and 0 <= idx < len(st["attempts"]) and st["attempts"][idx].get("file")):
            raise HTTPException(400, "bad attempt index")
        if st["status"] in ("running", "generated"):
            raise HTTPException(409, "this shot is being rendered or reviewed right now: choose a take when that has finished")
        st["selected"] = idx
        st["status"] = "done"
        st["unresolved"] = False
        st["attempts"][idx]["human"] = {"decision": "approve", "feedback": "", "chosen": True}   # the user's pick, even if the critic failed it: it is final, never judged or redone
        if "entity_type" in s:
            p.invalidate_entity(s)  # shots built on the old reference must be redone
        if stage == "keyframe":
            v = s["stages"]["video"]
            if v["status"] in ("done", "generated"):
                v["status"] = "pending"
                v["budget_start"] = len(v["attempts"])
        p.save()
        return s

    @api.middleware("http")
    async def no_cache_static(request, call_next):
        parts = request.url.path.split("/")
        if request.method != "GET" and len(parts) > 3 and parts[1:3] == ["api", "projects"] and not request.url.path.endswith(("/decision/hold", "/decision/go_now")):
            autogate.touch(A, parts[3])            # the user is working on this project: the decision timer starts over
        resp = await call_next(request)
        if request.url.path.startswith("/static") or request.url.path == "/":
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    @api.get("/", include_in_schema=False)
    def index():
        return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-cache"})

    api.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    return api


app = create_app()
