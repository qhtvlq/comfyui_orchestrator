"""HTTP endpoints for the Voices stage: cast a voice per speaker (describe it, or supply a reference clip), approve a sample line, generate and check the speech,
fix single lines. Generation runs as persisted jobs (stagejobs)."""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from fastapi import Body, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from . import gates, speech, tts, voices


def register(api, A, project):
    def gated(pid: str):
        p = project(pid)
        if not gates.is_gated(p):
            raise HTTPException(400, "legacy project")
        return p

    @api.get("/api/voice_files/{rel:path}")
    def voice_file(rel: str):
        f = (voices.ROOT.parent / rel).resolve()
        if voices.ROOT.resolve() not in f.parents or not f.is_file():
            raise HTTPException(404)
        return FileResponse(f)

    @api.get("/api/tts")
    def tts_status():
        return tts.available()

    @api.get("/api/projects/{pid}/voices")
    def get_voices(pid: str):
        p = gated(pid)
        s = speech.state(p)
        if not s["lines"]:
            speech.sync_lines(p)
        lib = {v["voice_id"]: v for v in voices.list_voices()}
        sp = []
        for x in speech.speakers(p):
            sp.append({**x, "record": lib.get(x["voice"])})
        return {"needed": gates.needs_voices(p), "speakers": sp, "library": list(lib.values()), "suggest": speech.suggest_cast(p), "candidates": (p.data.get("voice_ui") or {}).get("candidates", {}),
                "lines": s["lines"], "status": s["status"], "flags": s.get("flags", []), "problems": speech.cast_problems(p), "pronunciations": speech.pron(p), "years": s["years"],
                "tts": tts.available(), "stage": p.data["stage"]}

    @api.post("/api/projects/{pid}/voices/candidates")
    def voice_candidates(pid: str, body: dict = Body(...)):
        """Generate 3 candidate voices from a description for one speaker; the user listens and picks."""
        p = gated(pid)
        if not (body.get("description") or "").strip():
            raise HTTPException(400, "describe the voice")
        return A.jobq.enqueue(pid, "voices_candidates", {"speaker": body["speaker"], "description": body["description"], "sample_text": body.get("sample_text") or voices.SAMPLE_DEFAULT, "n": int(body.get("n", 3))})

    @api.post("/api/projects/{pid}/voices/create")
    def voice_create(pid: str, body: dict = Body(...)):
        """Turn a chosen candidate into a saved voice (clone prompt + sample line) and cast it for the speaker."""
        p = gated(pid)
        cand = next((c for c in (p.data.get("voice_ui") or {}).get("candidates", {}).get(body["speaker"], []) if c["id"] == body.get("candidate_id")), None)
        if not cand:
            raise HTTPException(404, "no such candidate")
        return A.jobq.enqueue(pid, "voice_create", {"speaker": body["speaker"], "name": body.get("name") or body["speaker"], "source": "candidate", "ref": cand["file"], "ref_text": cand["sample_text"],
                                                     "description": cand["description"], "seed": cand["seed"], "sample_text": body.get("sample_text") or voices.SAMPLE_DEFAULT})

    @api.post("/api/projects/{pid}/voices/reference")
    async def voice_reference(pid: str, file: UploadFile = File(...), speaker: str = Form(...), name: str = Form(""), ref_text: str = Form(""), description: str = Form(""),
                              rights_confirmed: bool = Form(False), sample_text: str = Form("")):
        """Make a voice from a reference clip the user supplies. Only audio she has the right to use: the box must be ticked."""
        p = gated(pid)
        if not rights_confirmed:
            raise HTTPException(400, "confirm that you have the right to use this reference audio")
        ext = Path(file.filename or "ref.wav").suffix.lower() or ".wav"
        f = p.dir / "audio" / "voice_refs" / f"{uuid.uuid4().hex[:8]}{ext}"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(await file.read())
        return A.jobq.enqueue(pid, "voice_create", {"speaker": speaker, "name": name or speaker, "source": "reference", "ref": str(f), "ref_text": ref_text, "description": description or "supplied reference clip",
                                                     "sample_text": sample_text or voices.SAMPLE_DEFAULT, "rights_confirmed": True})

    @api.post("/api/projects/{pid}/voices/cast")
    def voice_cast(pid: str, body: dict = Body(...)):
        p = gated(pid)
        try:
            voices.get(body["voice_id"])
        except KeyError:
            raise HTTPException(404, "no such voice")
        s = speech.state(p)
        s["cast"][body["speaker"]] = body["voice_id"]
        for l in s["lines"]:                                   # a different voice means the speaker's finished lines have to be re-spoken
            if l["speaker"] == body["speaker"] and l["file"] and l.get("voice") != body["voice_id"]:
                l["status"] = "stale"
        p.save()
        return speech.cast_problems(p)

    @api.post("/api/projects/{pid}/voices/{vid}/sample")
    def voice_sample(pid: str, vid: str, body: dict = Body(default={})):
        """A new sample line in this voice (e.g. a real line from the script) to approve."""
        gated(pid)
        return A.jobq.enqueue(pid, "voice_resample", {"voice_id": vid, "text": body.get("text") or voices.SAMPLE_DEFAULT})

    @api.post("/api/voices/{vid}/approve")
    def voice_approve(vid: str, body: dict = Body(default={})):
        try:
            return voices.approve(vid, bool(body.get("approved", True)))
        except KeyError:
            raise HTTPException(404)

    @api.put("/api/voices/{vid}")
    def voice_update(vid: str, body: dict = Body(...)):
        try:
            return voices.update(vid, **body)
        except KeyError:
            raise HTTPException(404)

    @api.delete("/api/voices/{vid}")
    def voice_delete(vid: str):
        voices.delete(vid)
        return {"ok": True}

    @api.post("/api/projects/{pid}/speech/generate")
    def speech_generate(pid: str, body: dict = Body(default={})):
        """Speak every pending line through its character's voice, listen to each, retry failures (4 attempts), flag what never passes. Only unfinished lines are made."""
        p = gated(pid)
        probs = speech.cast_problems(p)
        if probs:
            raise HTTPException(409, "choose and approve a voice for every speaker first: " + "; ".join(probs))
        return A.jobq.enqueue(pid, "speech_generate", {"line_ids": body.get("line_ids")})

    @api.put("/api/projects/{pid}/speech/lines/{n}")
    def speech_line(pid: str, n: int, body: dict = Body(...)):
        """Change one line (text, spoken form, a respelling, its voice). Only this line is marked stale; after a shot's clip exists this follows the stale-asset rules (confirm)."""
        p = gated(pid)
        l = next((x for x in speech.state(p)["lines"] if x["line"] == n), None)
        if not l:
            raise HTTPException(404)
        change = {"type": "edit_dialogue", "shot_id": l["shot_id"], "line": n} if l.get("shot_id") else None
        plan = gates.plan_change(p, change) if change else None
        if plan and plan["stale"] and not body.get("confirm"):
            raise HTTPException(409, {"requires_confirmation": True, "plan": plan})
        try:
            r = speech.edit_line(p, n, body.get("text"), body.get("spoken"), body.get("respell"), body.get("voice"))
        except KeyError:
            raise HTTPException(404, "no such voice")
        if plan and plan["stale"]:
            gates.apply_change(p, change)
        job = A.jobq.enqueue(pid, "speech_generate", {"line_ids": [n]}) if body.get("regenerate", True) else None
        return {"line": r, "plan": plan, "job": job}

    @api.post("/api/projects/{pid}/speech/lines/{n}/approve")
    def speech_approve_line(pid: str, n: int):
        p = gated(pid)
        try:
            speech.approve_line(p, n)
        except (StopIteration, ValueError) as e:
            raise HTTPException(400, str(e))
        return {"ok": True}
