"""HTTP-level smoke test of the gated endpoints (no lifespan => no GPU, no models; jobs are only queued)."""
import sys, tempfile, os
import pytest
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
from fastapi.testclient import TestClient
from orchestrator import server, config
from orchestrator.store import new_shot


def client(tmp):
    os.environ["ORCH_PROJECTS"] = tmp
    api = server.create_app()
    api.state.orch.store.root = Path(tmp)
    return TestClient(api), api.state.orch


def test_gate_flow_over_http():
    c, A = client(tempfile.mkdtemp())
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    wf = c.get(f"/api/projects/{pid}/workflow").json()
    assert wf["workflow"] == "gated" and wf["stage"] == "intake"
    assert c.post(f"/api/projects/{pid}/styles/start", json={}).status_code == 409          # wrong stage
    assert c.post(f"/api/projects/{pid}/gate/brief/approve").status_code == 400            # empty brief
    c.put(f"/api/projects/{pid}/brief", json={"premise": "a raccoon heist", "must_have": "tail\nmask"})
    r = c.post(f"/api/projects/{pid}/gate/brief/approve")
    assert r.status_code == 200 and r.json()["stage"] == "script"
    jobs = c.get(f"/api/projects/{pid}/jobs").json()
    assert [j["kind"] for j in jobs] == ["script_write"] and jobs[0]["status"] == "queued" and jobs[0]["params"] == {"mode": "start"}   # the script stage comes before styles
    assert c.post(f"/api/projects/{pid}/references/start", json={}).status_code == 400    # style not approved
    assert c.post(f"/api/projects/{pid}/change/apply", json={"type": "add_shot"}).status_code == 400   # needs confirm
    assert c.get(f"/api/projects/{pid}/styles").status_code == 200


def test_script_stage_endpoints():
    c, A = client(tempfile.mkdtemp())
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    c.put(f"/api/projects/{pid}/brief", json={"premise": "a keeper loses a key"})
    assert c.post(f"/api/projects/{pid}/gate/brief/approve").json()["stage"] == "script"
    assert c.post(f"/api/projects/{pid}/styles/start", json={}).status_code == 409                    # style waits for the script gate
    assert c.post(f"/api/projects/{pid}/gate/script/approve").status_code == 400                      # nothing written yet
    assert c.post(f"/api/projects/{pid}/script/route", json={"writer": "qwen", "skip": False}).json() == {"writer": "qwen", "skip": False}
    g = c.get(f"/api/projects/{pid}/script").json()
    assert g["stage"] == "script" and g["scenes"] == [] and g["override"]["writer"] == "qwen"
    assert c.post(f"/api/projects/{pid}/script/rewrite", json={"feedback": ""}).status_code == 400
    jobs = [j["kind"] + ":" + j["params"].get("mode", "") for j in c.get(f"/api/projects/{pid}/jobs").json()]
    assert jobs == ["script_write:start"]
    assert c.post(f"/api/projects/{pid}/script/approve_treatment").status_code == 409                 # not a feature
    tm = c.get("/api/text_models").json()
    assert {m["id"] for m in tm} == {"qwen", "cydonia"}


def test_intake_override_phrases():
    from orchestrator import writing
    d = writing.detect_overrides
    assert d("Please use Cydonia for the writing") == {"writer": "cydonia"} and d("Qwen only, thanks") == {"writer": "qwen"}
    assert d("it's a music video, no script needed") == {"skip": True} and d("I'd like a short film about a fox") == {}
    assert d("use Cydonia but skip the script") == {"writer": "cydonia", "skip": True}


def test_audio_endpoints_settings_music_preview_and_export():
    import io, numpy as np, soundfile as sf
    c, A = client(tempfile.mkdtemp())
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    g = c.get(f"/api/projects/{pid}/audio").json()
    assert g["settings"]["loudness_lufs"] == -14.0 and g["settings"]["gains_db"] == {"dialogue": 0.0, "sfx": -9.0, "music": -12.0} and g["music"] == [] and not g["can_preview"]
    assert c.post(f"/api/projects/{pid}/audio/preview").status_code == 409                       # nothing to assemble yet
    assert c.post(f"/api/projects/{pid}/audio/export_stems").status_code == 409                  # no stems yet
    r = c.put(f"/api/projects/{pid}/audio/settings", json={"gains_db": {"music": -20, "bogus": 3}, "mute": ["sfx", "nope"], "solo": None, "loudness_lufs": -16})
    assert r.json()["plan"]["regenerates"] == 0 and r.json()["settings"]["gains_db"]["music"] == -20 and r.json()["settings"]["mute"] == ["sfx"] and "bogus" not in r.json()["settings"]["gains_db"]
    buf = io.BytesIO(); sf.write(buf, 0.3 * np.sin(2 * np.pi * 220 * np.arange(48000 * 4) / 48000), 48000, format="WAV"); buf.seek(0)
    m = c.post(f"/api/projects/{pid}/audio/music", files={"file": ("theme.wav", buf, "audio/wav")}, data={"start": "1.5", "gain_db": "-3"}).json()
    assert m["start"] == 1.5 and m["length_s"] == pytest.approx(4.0, abs=0.1) and m["file"].startswith("audio/music/")
    assert c.post(f"/api/projects/{pid}/audio/music", files={"file": ("x.txt", io.BytesIO(b"hi"), "text/plain")}).status_code == 400
    assert c.put(f"/api/projects/{pid}/audio/music/{m['id']}", json={"end": 3.0}).json()["end"] == 3.0
    assert [x["id"] for x in c.get(f"/api/projects/{pid}/audio").json()["music"]] == [m["id"]]
    assert c.delete(f"/api/projects/{pid}/audio/music/{m['id']}").status_code == 200 and c.get(f"/api/projects/{pid}/audio").json()["music"] == []


def test_voices_endpoints(monkeypatch, tmp_path):
    import io
    from orchestrator import voices, speech
    monkeypatch.setattr(voices, "ROOT", tmp_path / "voices")
    c, A = client(tempfile.mkdtemp())
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    p = A.store.get(pid)
    p.data["script"] = {"scenes": [1], "meta": [{"scene_id": 1, "dialogue": [{"speaker": "mara", "text": "Hello there."}, {"speaker": "tom", "text": "Hi."}]}]}
    g = c.get(f"/api/projects/{pid}/voices").json()
    assert g["needed"] and [s["speaker"] for s in g["speakers"]] == ["mara", "tom"] and g["problems"] == ["mara: no voice chosen", "tom: no voice chosen"] and [l["line"] for l in g["lines"]] == [1, 2]
    assert c.post(f"/api/projects/{pid}/voices/candidates", json={"speaker": "mara", "description": ""}).status_code == 400
    assert c.post(f"/api/projects/{pid}/voices/candidates", json={"speaker": "mara", "description": "low, dry, tired"}).json()["kind"] == "voices_candidates"
    assert c.post(f"/api/projects/{pid}/voices/create", json={"speaker": "mara", "candidate_id": "nope"}).status_code == 404
    r = c.post(f"/api/projects/{pid}/voices/reference", files={"file": ("me.wav", io.BytesIO(b"RIFF"), "audio/wav")}, data={"speaker": "mara", "rights_confirmed": "false"})
    assert r.status_code == 400                                                                      # no right to use it, no voice
    assert c.post(f"/api/projects/{pid}/voices/cast", json={"speaker": "mara", "voice_id": "ghost"}).status_code == 404
    assert c.post(f"/api/projects/{pid}/speech/generate").status_code == 409                          # voices are not chosen yet
    voices.save({"voice_id": "mara_v1", "name": "Mara", "character": "mara", "settings": {"speed": 1.0, "seed": 1}, "approved": False, "prompt": "x"})
    assert c.post(f"/api/projects/{pid}/voices/cast", json={"speaker": "mara", "voice_id": "mara_v1"}).json() == ["mara: the sample line for voice mara_v1 is not approved yet", "tom: no voice chosen"]
    assert c.post("/api/voices/mara_v1/approve").json()["approved"] is True
    (voices.ROOT / "mara_v1_sample.wav").write_bytes(b"RIFF")
    assert c.get("/api/voice_files/voices/mara_v1_sample.wav").status_code == 200
    assert c.get("/api/voice_files/../orchestrator/server.py").status_code == 404 and c.get("/api/voice_files/voices/../config.json").status_code == 404     # only the library is served
    assert c.put("/api/voices/mara_v1", json={"speed": 5}).json()["settings"]["speed"] == 1.3        # speed is clamped to something that still sounds like speech


def test_songmap_endpoints_and_the_lyric_edit_stale_plan():
    from orchestrator import songmap as SM
    c, A = client(tempfile.mkdtemp())
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    p = A.store.get(pid)
    assert c.put(f"/api/projects/{pid}/music_video", json={"enabled": True}).status_code == 409           # no song attached yet
    p.data["assets"].append({"id": "aud1", "kind": "audio", "role": "master", "path": "assets/song.wav", "name": "song.wav"})
    bars = [round(i * 2.0, 3) for i in range(0, 60)]
    lines = [{"id": 1, "start": 10.0, "end": 20.0, "text": "a", "section": "Verse"}, {"id": 2, "start": 30.0, "end": 50.0, "text": "b", "section": "Chorus"}]
    p.data["transcript"] = {"kind": "singing", "approved": None, "lines": [dict(l, words=[{"w": "a", "start": l["start"], "end": l["end"], "conf": 1, "unsure": False}], speaker=None, edited_by_user=False, unwanted=False) for l in lines]}
    p.data["songmap"] = {"duration": 60.0, "tempo": 120.0, "bars": bars, "beats": [], "sections": SM.sections_from_lyrics(lines, bars, 60.0), "slots": [], "edited": True}
    assert c.put(f"/api/projects/{pid}/music_video", json={"enabled": True}).json()["music_video"] is True and p.data["audio"]["gains_db"]["sfx"] == -18.0
    g = c.get(f"/api/projects/{pid}/songmap").json()
    assert g["music_video"] and [s["label"] for s in g["map"]["sections"]][:2] == ["intro", "verse"] and "beats" not in g["map"]
    r = c.put(f"/api/projects/{pid}/songmap/sections/sec2", json={"label": "chorus", "name": "Big hook"}).json()           # a rename is free: nothing to redo
    assert r["map"]["sections"][1]["name"] == "Big hook" and r["plan"] is None and r["map"]["slots"]
    # shots exist now: a lyric edit shows exactly which shots it would redo, and needs a confirm
    sh = []
    for i, ls in enumerate(([1], [1], [2])):
        s = new_shot(i + 1, kind="video", duration=3.0); s["lines"], s["section"] = ls, f"sec{i + 2}"
        s["stages"]["keyframe"]["status"] = s["stages"]["video"]["status"] = "done"
        s["stages"]["keyframe"]["attempts"].append({"n": 1, "file": "k.png"}); s["stages"]["video"]["attempts"].append({"n": 1, "file": "v.mp4"})
        sh.append(s)
    p.data["shots"] = sh; p.save()
    r = c.put(f"/api/projects/{pid}/transcript/lines/1", json={"text": "changed lyric"})
    assert r.status_code == 409 and {a["shot"] for a in r.json()["detail"]["plan"]["stale"]} == {"s01", "s02"}
    assert p.shot("s03")["stages"]["video"]["status"] == "done"                                             # nothing was touched without the confirm
    assert c.put(f"/api/projects/{pid}/transcript/lines/1", json={"text": "changed lyric", "confirm": True}).status_code == 200
    assert p.shot("s01")["stages"]["video"]["status"] == "pending" and p.shot("s02")["stages"]["keyframe"]["status"] == "pending" and p.shot("s03")["stages"]["video"]["status"] == "done"
    assert c.post(f"/api/projects/{pid}/transcript/lines/1/split", json={"at_word": 1}).status_code == 409   # line numbers are in use by shots
    r = c.post(f"/api/projects/{pid}/songmap/sections/sec2/merge", json={})
    assert r.status_code == 409 and r.json()["detail"]["requires_confirmation"]                              # moving boundaries under existing shots needs a confirm too


def test_style_words_endpoints():
    c, A = client(tempfile.mkdtemp())
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    assert c.get(f"/api/projects/{pid}/look/words").status_code == 409 and c.post(f"/api/projects/{pid}/look/clean").status_code == 409          # no look yet
    p = A.store.get(pid)
    p.data["look_bible"] = {"description": "d", "prefix": "dark fantasy forest, soft lighting", "suffix": "ethereal", "negative": "text", "scene": "a forest", "prefix_raw": "dark fantasy forest, soft lighting, no gore"}
    p.data["look"] = {"prefix": "dark fantasy forest, soft lighting", "suffix": "ethereal", "negative": "text"}
    g = c.get(f"/api/projects/{pid}/look/words").json()
    assert g["prefix"] == "dark fantasy forest, soft lighting" and g["scene_free"] is False and g["prefix_raw"].endswith("no gore")
    r = c.put(f"/api/projects/{pid}/look/words", json={"prefix": "soft lighting, stylized 3d"}).json()
    assert r["prefix"] == "soft lighting, stylized 3d" and p.data["look"]["prefix"] == "soft lighting, stylized 3d" and c.get(f"/api/projects/{pid}/look/words").json()["scene_free"] is True
    assert c.put(f"/api/projects/{pid}/look/words", json={"restore": True}).json()["prefix"].endswith("no gore")
    assert c.post(f"/api/projects/{pid}/look/clean").json()["kind"] == "look_clean"


def test_generate_on_a_workflow_project_goes_through_the_gates_not_the_old_pipeline():
    import time
    c, A = client(tempfile.mkdtemp())
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    p = A.store.get(pid)
    p.data["shots"] = [new_shot(1)]
    p.data.update(stage="references")
    p.data["gates"].update(brief="x", script="skipped", voices="skipped", style="x", references="x")
    p.data["entities"] = []
    p.save()
    queued, real = [], A.jobq.enqueue
    A.jobq.enqueue = lambda *a, **k: queued.append(a[1:3])
    r = c.post(f"/api/projects/{pid}/generate", json={})
    A.jobq.enqueue = real
    assert r.status_code == 200 and r.json()["started"] is True and queued == [("storyboard_draft", {})]    # shots but no characters (a failed draft): Generate drafts it again, not the escalating pipeline
    assert not any(k.startswith("pipeline:") for k in A.tasks)
    p.data["stage"] = "keyframes"
    p.data["awaiting"] = "keyframe_checkpoint"
    p.data["shots"][0]["stages"]["keyframe"]["status"] = "done"
    p.save()
    assert c.post(f"/api/projects/{pid}/generate", json={}).json()["started"] is True      # the checkpoint: Generate means "continue to the video"
    for _ in range(20):
        if [j["kind"] for j in c.get(f"/api/projects/{pid}/jobs").json()] == ["clips"]:
            break
        time.sleep(0.1)
    assert [j["kind"] for j in c.get(f"/api/projects/{pid}/jobs").json()] == ["clips"]


def test_saving_the_script_tab_persists_the_title_the_notes_and_the_known_text_for_alignment():
    c, A = client(tempfile.mkdtemp())
    pid = c.post("/api/projects", json={"title": "Untitled project"}).json()["id"]
    r = c.patch(f"/api/projects/{pid}", json={"title": "Trash Cereal", "plan": {"title": "Trash Cereal", "logline": "", "script": "0:00.0–0:02.6 Good morning.\nI want trash."}}).json()
    assert r["title"] == "Trash Cereal" and r["plan"]["script"].endswith("I want trash.")
    got = c.get(f"/api/projects/{pid}").json()
    assert got["title"] == "Trash Cereal" and got["plan"]["title"] == "Trash Cereal" and "I want trash." in got["plan"]["script"]
    assert any(p["title"] == "Trash Cereal" for p in c.get("/api/projects").json())                     # the sidebar list shows the new name
    A.store.get(pid).data["assets"].append({"id": "aud1", "kind": "audio", "name": "a.wav", "path": "assets/a.wav", "role": "master"})
    A.store.get(pid).save()
    c.post(f"/api/projects/{pid}/transcript/start", json={"known_text": "Good morning.\nI want trash."})
    job = c.get(f"/api/projects/{pid}/jobs").json()[-1]
    assert job["kind"] == "transcribe" and job["params"]["known_text"] == "Good morning.\nI want trash."


def test_the_apps_own_instructions_to_qwen_are_never_shown_as_user_messages():
    import json, asyncio
    from orchestrator.store import Store
    root = tempfile.mkdtemp()
    st = Store(root)
    p = st.create("t")
    p.data["messages"] = [{"role": "user", "content": "make a cereal ad"}, {"role": "user", "content": "[app] The brief is confirmed and the look is approved. Draft the storyboard now"}]
    p.save()
    p2 = Store(root).get(p.id)                                   # an old project saved before the fix: loaded with the app message hidden
    assert [bool(m.get("hidden")) for m in p2.data["messages"]] == [False, True]
    from orchestrator import audio_plan, brief
    assert "Draft the storyboard" not in audio_plan.user_text(p2) and "Draft the storyboard" not in brief.conversation_text(p2)
    # a planner turn started with internal=True stores the instruction hidden
    from orchestrator.planner import Planner

    class O:
        async def has_vision(s, m): return False
        async def chat_stream(s, *a, **k):
            yield {"message": {"content": "ok"}}
    class V:
        async def to_planner(s, w=""): pass
    app = type("A", (), {"ollama": O(), "vram": V(), "cfg": type("C", (), {"planner_model": "q", "planner_think": False, "planner_ctx": 1024, "planner_keep_alive": "1m", "review_max_side": 128})()})()
    pl = Planner(app)
    pl._system = lambda p: "sys"
    async def go():
        async for _ in pl.turn(p2, "[app] draft it", [], internal=True):
            pass
    asyncio.new_event_loop().run_until_complete(go())
    assert [m for m in p2.data["messages"] if m["content"] == "[app] draft it"][0]["hidden"] is True
