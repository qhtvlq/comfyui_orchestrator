"""HTTP endpoints for audio and assembly: mix settings, music import, preview builds, stem export. Builds are persisted jobs (stagejobs)."""
from __future__ import annotations

import asyncio
import json
import shutil
import uuid
import zipfile
from pathlib import Path

from fastapi import Body, File, Form, HTTPException, UploadFile

from . import audio_features as AF, audio_tools, gates, timeline as tlm


def register(api, A, project):
    def settings_view(p) -> dict:
        a = tlm.audio_state(p)
        return {k: a[k] for k in ("loudness_lufs", "gains_db", "mute", "solo", "keep_model_audio", "duck", "commercial_safe")}

    @api.get("/api/projects/{pid}/audio")
    def get_audio(pid: str):
        p = project(pid)
        a = tlm.audio_state(p)
        tl = None
        try:
            tl = json.loads((p.dir / "timeline.json").read_text())
        except Exception:
            pass
        music = []
        for m in a["music"]:
            an = m.get("analysis") or {}
            loud = audio_tools.loud_spans_on_timeline(m, an, (tl or {}).get("total") or sum(float(s.get("duration") or 0) for s in p.data["shots"]))
            collide = tlm.music_collisions(tl, {m["id"]: loud}) if tl else []
            music.append({**{k: v for k, v in m.items() if k != "analysis"}, "length_s": an.get("length_s"), "tempo_bpm": an.get("tempo_bpm"), "sections": an.get("sections", []), "collisions": collide})
        jobs = [j for j in __import__("orchestrator.gates", fromlist=["JobLog"]).JobLog(p.dir).load() if j["kind"] in ("preview",) and j["status"] in ("queued", "running")]
        stems = {f.stem: f"output/stems/{f.name}" for f in (p.dir / "output" / "stems").glob("*.wav")} if (p.dir / "output" / "stems").exists() else {}
        return {"settings": settings_view(p), "music": music, "preview": a.get("preview"), "timeline": tl, "stems": stems, "building": bool(jobs),
                "final": p.data.get("final"), "can_preview": any(s["stages"]["keyframe"]["attempts"] for s in p.data["shots"])}

    @api.get("/api/projects/{pid}/audio/features")
    async def audio_features(pid: str, force: bool = False):
        """Beats, bars, onsets (with strengths) and the energy curve of the project's master audio: plain signal processing, cached in audio/features.json."""
        p = project(pid)
        a = p.master_audio()
        if not a:
            raise HTTPException(409, "there is no audio in this project")
        return await asyncio.get_running_loop().run_in_executor(None, lambda: AF.load_or_analyze(p.dir, p.abs(a["path"]), bool(force)))

    @api.get("/api/projects/{pid}/audio/snap")
    async def audio_snap(pid: str, t: float, tol: float = 0.6):
        """The best place for a cut near time `t` (seconds): a bar line, a strong hit on a beat, a beat, or a strong off-beat hit within `tol` seconds; `kind` is "free" when nothing is near."""
        f = await audio_features(pid)
        t2, kind = AF.snap(f, float(t), max(0.05, min(5.0, float(tol))))
        return {"t": round(t2, 3), "kind": kind, "moved": round(t2 - float(t), 3), "energy": round(AF.energy_at(f, t2), 2)}

    @api.put("/api/projects/{pid}/audio/settings")
    def put_audio_settings(pid: str, body: dict = Body(...)):
        """Gains, mutes, solo and the loudness target. Changing these re-runs only the final mix (stems are cached): nothing is regenerated."""
        p = project(pid)
        a = tlm.audio_state(p)
        for t, v in (body.get("gains_db") or {}).items():
            if t in tlm.TRACKS:
                a["gains_db"][t] = max(-60.0, min(12.0, float(v)))
        if "mute" in body:
            a["mute"] = [t for t in body["mute"] if t in tlm.TRACKS]
        if "solo" in body:
            a["solo"] = body["solo"] if body["solo"] in tlm.TRACKS else None
        if "loudness_lufs" in body:
            a["loudness_lufs"] = max(-30.0, min(-9.0, float(body["loudness_lufs"])))
        for k in ("keep_model_audio", "commercial_safe"):
            if k in body:
                a[k] = bool(body[k])
        for k, v in (body.get("duck") or {}).items():
            if k in a["duck"]:
                a["duck"][k] = float(v)
        p.save()
        return {"settings": settings_view(p), "plan": {"reruns": "the final mix only", "regenerates": 0}}

    @api.post("/api/projects/{pid}/audio/preview")
    def build_preview(pid: str):
        """Render the preview movie (picture + mix) and run the automatic checks. Cached stems make a mix-only change quick."""
        p = project(pid)
        if not any(s["stages"]["keyframe"]["attempts"] for s in p.data["shots"]):
            raise HTTPException(409, "nothing to assemble yet: no shot has a picture")
        return A.jobq.enqueue(pid, "preview", {})

    @api.post("/api/projects/{pid}/audio/music")
    async def add_music(pid: str, file: UploadFile = File(...), name: str = Form(""), start: float = Form(0.0), end: str = Form(""), src_start: float = Form(0.0), gain_db: float = Form(0.0)):
        """Attach a music file (kept untouched under audio/music/) and place it on the timeline. The app analyses it so you can see where it will collide with dialogue."""
        p = project(pid)
        data = await file.read()
        try:
            info = audio_tools.import_music(p, file.filename or "music", data)
        except ValueError as e:
            raise HTTPException(400, str(e))
        an = await audio_tools.analyze(p.abs(info["rel"]))
        m = {"id": "m" + uuid.uuid4().hex[:6], "name": name or info["name"], "file": info["rel"], "start": float(start), "end": float(end) if str(end).strip() else None,
             "src_start": float(src_start), "gain_db": float(gain_db), "fade_in": 0.5, "fade_out": 0.8, "analysis": an}
        tlm.audio_state(p)["music"].append(m)
        p.save()
        return {k: v for k, v in m.items() if k != "analysis"} | {"length_s": an["length_s"], "tempo_bpm": an["tempo_bpm"]}

    @api.put("/api/projects/{pid}/audio/music/{mid}")
    def put_music(pid: str, mid: str, body: dict = Body(...)):
        p = project(pid)
        m = next((x for x in tlm.audio_state(p)["music"] if x["id"] == mid), None)
        if not m:
            raise HTTPException(404)
        for k in ("name", "start", "end", "src_start", "gain_db", "fade_in", "fade_out"):
            if k in body:
                m[k] = (None if body[k] in (None, "") else float(body[k])) if k != "name" else str(body[k])
        p.save()
        return {k: v for k, v in m.items() if k != "analysis"}

    @api.delete("/api/projects/{pid}/audio/music/{mid}")
    def del_music(pid: str, mid: str):
        p = project(pid)
        a = tlm.audio_state(p)
        m = next((x for x in a["music"] if x["id"] == mid), None)
        if not m:
            raise HTTPException(404)
        a["music"] = [x for x in a["music"] if x["id"] != mid]
        audio_tools.remove_music_file(p, m["file"])
        p.save()
        return {"ok": True}

    @api.post("/api/projects/{pid}/audio/export_stems")
    def export_stems(pid: str):
        """Dialogue, sound effects, picture with no audio and a mixed preview, all time-aligned to the timeline, plus timeline.json, in one zip for her own editor."""
        p = project(pid)
        stems = p.dir / "output" / "stems"
        if not (stems / "picture_no_audio.mp4").exists():
            raise HTTPException(409, "build a preview first: the stems are made by the preview render")
        out = p.dir / "output" / "stems_export.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
            for name in ("dialogue.wav", "sfx.wav", "music.wav", "mix.wav", "picture_no_audio.mp4"):
                if (stems / name).exists():
                    z.write(stems / name, name if name != "mix.wav" else "mixed_preview.wav")
            if (p.dir / "timeline.json").exists():
                z.write(p.dir / "timeline.json", "timeline.json")
        return {"file": "output/stems_export.zip", "contains": zipfile.ZipFile(out).namelist()}
