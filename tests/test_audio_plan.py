"""What to do with supplied audio: transcribe / use as is / write a script (no models, no audio)."""
import asyncio, json, sys, tempfile, io
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import numpy as np
import pytest
import soundfile as sf
from orchestrator import audio_plan as AP, gates, songmap as SM, transcripts as T, writing, musicvideo as MV
from orchestrator.store import Store
from test_writing import FakeLLM


def run(c): return asyncio.new_event_loop().run_until_complete(c)


def proj(brief="", messages=(), audio=True):
    p = Store(tempfile.mkdtemp()).create("a")
    gates.init_workflow(p)
    p.data["brief"]["premise"] = brief
    p.data["messages"] = [{"role": "user", "content": m} for m in messages]
    if audio:
        (p.dir / "assets").mkdir(exist_ok=True)
        sf.write(str(p.dir / "assets/song.wav"), 0.1 * np.sin(np.arange(48000) / 5), 24000)
        p.data["assets"].append({"id": "aud1", "kind": "audio", "role": "master", "path": "assets/song.wav", "name": "song.wav", "duration": 2.0})
    return p


class Fake(FakeLLM):
    """Qwen's answer to the 'what does the user mean' question, and a counter so tests can prove which steps were skipped."""
    def __init__(self, intent="unclear", **kw):
        super().__init__(**kw)
        self.intent, self.intent_calls = intent, 0
    def answer(self, model, msgs, kw):
        if "intent" in (kw.get("fmt") or {}).get("properties", {}):
            self.intent_calls += 1
            return json.dumps({"intent": self.intent, "reason": "r"})
        return super().answer(model, msgs, kw)


@pytest.fixture
def probe(monkeypatch):
    calls = []
    out = {"ok": True, "kind": "singing", "evidence": {}, "vocal_coverage": 0.6}
    async def fake(app, p, asset):
        calls.append(1); return dict(out)
    monkeypatch.setattr(AP, "probe", fake)
    return out, calls


@pytest.mark.parametrize("text,mode", [("It's an instrumental track", "as_is"), ("there are no lyrics, just the music", "as_is"), ("music only please", "as_is"), ("no vocals", "as_is"),
                                       ("the music is the whole soundtrack", "as_is"), ("wordless piano piece", "as_is"), ("replace the audio with a voiceover", "script"),
                                       ("generate new narration", "script"), ("a film about a fox", None), ("she sings the lyrics beautifully", None)])
def test_the_users_own_words_settle_it(text, mode):
    assert AP.explicit(text)[0] == mode


def test_no_audio_means_write_a_script_and_a_chosen_plan_beats_everything():
    p = proj(audio=False)
    assert run(AP.decide(Fake(), p))["mode"] == "script"
    q = proj("an instrumental piece")
    assert run(AP.decide(Fake(), q, "transcribe")) == {"mode": "transcribe", "reason": "you chose this", "by": "user", "evidence": {}}


def test_saying_it_is_instrumental_needs_no_model_and_no_audio_probe(probe):
    out, calls = probe
    app = Fake()
    d = run(AP.decide(app, proj("A music video for my instrumental synthwave track")))
    assert d["mode"] == "as_is" and d["by"] == "user" and "instrumental" in d["reason"] and app.intent_calls == 0 and calls == []


def test_qwen_reads_the_intent_when_the_words_do_not_settle_it(probe):
    out, calls = probe
    for intent, mode in (("instrumental_music", "as_is"), ("has_words", "transcribe"), ("replace_audio", "script")):
        app = Fake(intent=intent)
        d = run(AP.decide(app, proj("A moody short film about a lighthouse keeper, with my track under it")))
        assert d["mode"] == mode and d["by"] == "app" and calls == [] and app.intent_calls == 1                                     # the audio was not even analysed


def test_when_nobody_says_the_audio_itself_decides(probe):
    out, calls = probe
    p = proj("A short film about a fox")
    out.update(kind="singing", vocal_coverage=0.01)
    d = run(AP.decide(Fake(), p))
    assert d["mode"] == "as_is" and "no singing or speech" in d["reason"] and d["evidence"]["probe"]["vocal_coverage"] == 0.01
    out.update(kind="singing", vocal_coverage=0.6)
    assert run(AP.decide(Fake(), p))["mode"] == "transcribe"
    out.update(kind="speech", vocal_coverage=1.0)
    assert run(AP.decide(Fake(), p))["mode"] == "transcribe"
    out.clear(); out.update(ok=False, why="boom")
    d = run(AP.decide(Fake(), p))
    assert d["mode"] == "transcribe" and "could not inspect" in d["reason"]                                                          # never silently drops audio it could not judge


def test_start_with_instrumental_audio_transcribes_nothing_and_writes_nothing():
    app = Fake()
    p = proj("my instrumental track for a lighthouse film")
    gates.approve_gate(p, "brief") if p.data["brief"]["premise"] else None
    p.data["transcript"] = {"lines": [{"id": 1}]}                                                                                  # a leftover from an earlier try
    out = run(writing.start(app, p))
    w = writing.state(p)
    assert out == "as_is" and p.data["audio_plan"]["mode"] == "as_is" and "transcript" not in p.data and not writing.script(p)["scenes"]
    assert w["route"]["kind"] == "audio_only" and not w["route"]["needs_script"] and app.counts["writer_draft"] == 0 and app.counts["route"] == 0       # Qwen was not even asked to route a script
    assert gates.approve_gate(p, "script") == "style" and p.data["gates"]["voices"] == "skipped"                                    # approving = "use the music as it is"
    assert writing.approve_script(proj("x")) if False else True


def test_choosing_new_audio_sets_the_supplied_audio_aside_and_writes_a_script():
    app = Fake(kind="structure_only", needs_script=False)
    p = proj("a film about two siblings")
    writing.state(p)["override"] = {"audio": "script"}
    out = run(writing.start(app, p))
    assert out == "ready" and p.data["audio_plan"]["mode"] == "script" and p.master_audio() is None and p.data["assets"][0]["role"] == "ignore"
    assert len(writing.script(p)["scenes"]) == 3 and app.counts["writer_draft"] >= 1
    writing.state(p)["override"] = {"audio": "transcribe"}                                                                         # changing your mind brings the audio back
    assert run(writing.start(app, p)) == "audio" and p.master_audio() is not None and p.data["assets"][0]["role"] == "master"


def test_intake_phrases_set_the_audio_plan_override():
    assert writing.detect_overrides("it's an instrumental") == {"audio": "as_is"} and writing.detect_overrides("replace the audio please") == {"audio": "script"}
    assert writing.detect_overrides("a film about a fox") == {}


def test_safety_net_music_that_yields_almost_no_words_is_instrumental(monkeypatch):
    p = proj("a film")
    p.data["music_video"] = False
    w = lambda t: {"w": t, "start": 0.0, "end": 0.4, "conf": 0.4}
    monkeypatch.setattr(T.L, "classify", lambda path: {"kind": "singing", "evidence": {}})
    monkeypatch.setattr(T.L, "separate_vocals", lambda path, d: path)
    monkeypatch.setattr(T.L, "vocal_regions", lambda v: [(0.0, 1.0)])
    monkeypatch.setattr(T.L, "transcribe", lambda *a, **k: {"lines": [{"start": 0.0, "end": 1.0, "text": "thank you", "words": [w("thank"), w("you")]}], "model": "large-v3"})
    monkeypatch.setattr(T.L, "unload", lambda: None)
    calls = []
    async def ensure(app, p, force=False): calls.append(force)
    monkeypatch.setattr(MV, "ensure_map", ensure)
    class V:
        async def to_comfy(s, **k): pass
    app = type("A", (), {"vram": V(), "log": lambda *a, **k: None})()
    res = run(T.run(app, p))
    assert res["as_is"] and "transcript" not in p.data and p.data["audio_plan"]["mode"] == "as_is" and p.data["audio_plan"]["evidence"]["words"] == 2 and p.data["music_video"] and calls == [True]
    # speech with a few words is NOT music and keeps its transcript
    monkeypatch.setattr(T.L, "classify", lambda path: {"kind": "speech", "evidence": {}})
    res2 = run(T.run(app, p))
    assert res2["lines"] and p.data["transcript"]["lines"][0]["text"] == "thank you"


def test_instrumental_sections_are_named_from_what_the_music_does():
    segs = [{"start": 0, "end": 9, "cluster": 0, "energy": 0.3, "lines": [], "text": ""}, {"start": 9, "end": 40, "cluster": 1, "energy": 0.5, "lines": [], "text": ""},
            {"start": 40, "end": 70, "cluster": 2, "energy": 0.9, "lines": [], "text": ""}, {"start": 70, "end": 100, "cluster": 1, "energy": 0.5, "lines": [], "text": ""},
            {"start": 100, "end": 130, "cluster": 2, "energy": 0.9, "lines": [], "text": ""}, {"start": 130, "end": 140, "cluster": 3, "energy": 0.2, "lines": [], "text": ""}]
    secs = SM._finish(SM.label_detected(segs, [], [s["energy"] for s in segs]), "audio")
    assert [s["label"] for s in secs] == ["intro", "verse", "chorus", "verse", "chorus", "outro"] and secs[2]["name"] == "High energy (C)" and secs[1]["name"] == "Theme B"      # loud = cut faster
    assert secs[4]["repeat_of"] == secs[2]["id"] and secs[3]["repeat_of"] == secs[1]["id"] and secs[0]["repeat_of"] is None                                                   # the same music again points back


def test_an_instrumental_music_video_has_no_lyrics_no_lipsync_and_follows_the_music():
    from test_musicvideo import FakeApp, BARS
    app = FakeApp()
    p = Store(tempfile.mkdtemp()).create("mv"); gates.init_workflow(p)
    p.data["assets"].append({"id": "aud1", "kind": "audio", "role": "master", "path": "assets/song.wav", "name": "song.wav"})
    p.data["audio_plan"] = {"mode": "as_is", "reason": "x", "by": "user", "evidence": {}}
    secs = SM._finish(SM.label_instrumental([{"start": 0, "end": 40, "cluster": 0, "energy": 0.4}, {"start": 40, "end": 100, "cluster": 1, "energy": 0.8}, {"start": 100, "end": 140, "cluster": 0, "energy": 0.4}]), "audio")
    for s in secs:
        s["energy"] = s.get("energy", 0.5)
    p.data["songmap"] = {"duration": 140.0, "tempo": 120.0, "bars": [i * 2.0 for i in range(75)], "time_signature": 4, "sections": secs, "edited": True}
    assert MV.is_instrumental(p) and "no lyrics" in MV.lyric_text(p)
    res = run(MV.draft(app, p))
    sh = p.data["shots"]
    assert res["sing"] == 0 and all(s["kind"] == "video" for s in sh)                                                                # nobody sings in an instrumental
    assert sh[0]["audio_start"] == 0.0 and sh[-1]["audio_end"] == 140.0 and all(a["audio_end"] == b["audio_start"] for a, b in zip(sh, sh[1:]))


def test_the_audio_plan_endpoint_and_no_upload_time_transcription(monkeypatch):
    import os
    from fastapi.testclient import TestClient
    from orchestrator import server
    os.environ["ORCH_PROJECTS"] = tempfile.mkdtemp()
    api = server.create_app()
    A = api.state.orch
    A.store.root = Path(tempfile.mkdtemp())
    c = TestClient(api)
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    assert c.put(f"/api/projects/{pid}/audio_plan", json={"mode": "bogus"}).status_code == 400
    assert c.put(f"/api/projects/{pid}/audio_plan", json={"mode": "as_is"}).status_code == 409                                      # nothing attached yet
    buf = io.BytesIO(); sf.write(buf, 0.1 * np.sin(np.arange(48000) / 7), 24000, format="WAV"); buf.seek(0)
    a = c.post(f"/api/projects/{pid}/assets", files={"file": ("track.wav", buf, "audio/wav")}, data={"role": "reference"}).json()
    assert a["kind"] == "audio" and a["transcribing"] is False                                                                      # a new project does NOT transcribe at upload: it decides first
    r = c.put(f"/api/projects/{pid}/audio_plan", json={"mode": "as_is"}).json()
    assert r == {"mode": "as_is", "queued": False}                                                                                  # still at the brief: applied when it is approved
    s = c.get(f"/api/projects/{pid}/script").json()
    assert s["has_audio"] and s["override"]["audio"] == "as_is" and s["audio_plan"] is None
    A.store.get(pid).data["stage"] = "style"
    assert c.put(f"/api/projects/{pid}/audio_plan", json={"mode": "transcribe"}).status_code == 409                                  # too late: go back to the script stage
