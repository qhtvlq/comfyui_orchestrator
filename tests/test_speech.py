"""Speech generation logic with a fake voice and a fake listener (no GPU, no models)."""
import asyncio, json, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import numpy as np
import pytest
import soundfile as sf
from orchestrator import gates, listener as L, speech, voices, spoken as S
from orchestrator.store import Store, new_shot


def run(c): return asyncio.new_event_loop().run_until_complete(c)


class World:
    """A fake TTS + fake listener. `mishear` = words the listener gets wrong until they are respelled (a name the engine cannot say)."""
    def __init__(self, mishear=None, never=None):
        self.mishear, self.never = mishear or {}, never or set()
        self.spoken_calls, self.models = [], []
        outer = self

        async def speak(prompt, text, out, language="english", seed=0, **kw):
            outer.spoken_calls.append((Path(prompt).name, text, seed))
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out), 0.2 * np.sin(2 * np.pi * 200 * np.arange(int(24000 * (0.3 + 0.08 * len(text.split())))) / 24000), 24000)
            return {"path": str(out)}

        async def shutdown(): outer.models.append("tts_off")

        def transcribe(path, kind="speech", *a, **k):
            text = outer.text_for[str(path)]
            heard = []
            for w in text.split():
                if w.strip(".,?!").lower() in outer.mishear and outer.mishear[w.strip(".,?!").lower()] not in text:
                    heard.append(outer.mishear[w.strip(".,?!").lower()])
                elif w.strip(".,?!").lower() in outer.never:
                    heard.append("zzz")
                else:
                    heard.append(w)
            return {"lines": [{"text": " ".join(heard), "words": []}], "model": "fake"}
        self.speak, self.shutdown, self.transcribe, self.text_for = speak, shutdown, transcribe, {}


class FakeApp:
    def __init__(self, world, answers):
        self.world, self.answers = world, answers
        self.cfg = type("C", (), {"planner_model": "q", "planner_ctx": 4096, "planner_keep_alive": "1m"})()
        outer = self

        class V:
            async def to_comfy(s, **k): outer.world.models.append("gpu_for_tts")
            async def to_planner(s, why=""): outer.world.models.append("qwen")
        class O:
            async def chat(s, model, msgs, **kw):
                props = (kw.get("fmt") or {}).get("properties", {})
                key = next(k for k in ("respellings", "decisions", "assignments") if k in props)
                return {"content": json.dumps({key: outer.answers[key](msgs[-1]["content"])})}
        self.vram, self.ollama = V(), O()
        self.planner = type("P", (), {"_clip_limits": staticmethod(lambda p: (3.0, 8.0))})()
    def log(self, *a, **k): pass


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(voices, "ROOT", tmp_path / "voices")
    w = World(mishear={"schmellogs": "schmellox"})
    p = Store(tempfile.mkdtemp()).create("film")
    gates.init_workflow(p)
    p.data["script"] = {"scenes": [1], "meta": [
        {"scene_id": 1, "dialogue": [{"speaker": "mom", "text": "Good morning, it's 3:15 pm."}, {"speaker": "kid", "text": "I want trash."}]},
        {"scene_id": 2, "dialogue": [{"speaker": "raccoon", "text": "I got Schmellogs cereal in 1998."}]}]}
    for vid, ch in (("mom_v1", "mom"), ("kid_v1", "kid"), ("raccoon_v1", "raccoon")):
        voices.save({"voice_id": vid, "name": ch, "character": ch, "settings": {"speed": 1.0, "seed": 5, "language": "english"}, "approved": True, "prompt": "x"})
    sp = speech.state(p)
    speech.sync_lines(p)
    sp["cast"] = {"mom": "mom_v1", "kid": "kid_v1", "raccoon": "raccoon_v1"}
    monkeypatch.setattr(speech.tts, "speak", w.speak); monkeypatch.setattr(speech.tts, "shutdown", w.shutdown); monkeypatch.setattr(speech.L, "transcribe", w.transcribe)
    monkeypatch.setattr(speech.L, "unload", lambda: None)
    # the fake listener hears whatever file text we recorded: hook speak to remember it
    orig = w.speak
    async def speak2(prompt, text, out, **kw):
        r = await orig(prompt, text, out, **kw); w.text_for[str(out)] = text; return r
    monkeypatch.setattr(speech.tts, "speak", speak2)
    app = FakeApp(w, {"respellings": lambda u: [{"word": "Schmellogs", "respelling": "Shmell-logs"}], "decisions": lambda u: [{"text": "1998", "is_year": True}],
                      "assignments": lambda u: [{"line": 1, "shot_id": "s01", "on_screen": True}, {"line": 2, "shot_id": "s01", "on_screen": True}, {"line": 3, "shot_id": "s02", "on_screen": False}]})
    return app, p, w


def test_lines_come_from_the_script_and_a_project_with_dialogue_needs_speech(env):
    app, p, w = env
    assert [(l["line"], l["speaker"]) for l in speech.state(p)["lines"]] == [(1, "mom"), (2, "kid"), (3, "raccoon")] and speech.needs_speech(p)
    p.data["assets"].append({"id": "a", "kind": "audio", "role": "master", "path": "x.wav", "name": "x"})
    assert not speech.needs_speech(p)                                                    # supplied audio: nothing to generate
    assert [s["speaker"] for s in speech.speakers(p)] == ["mom", "kid", "raccoon"] and not speech.cast_problems(p)
    speech.state(p)["cast"].pop("kid"); voices.approve("mom_v1", False)
    assert speech.cast_problems(p) == ["mom: the sample line for voice mom_v1 is not approved yet", "kid: no voice chosen"]


def test_prepare_asks_qwen_only_about_ambiguous_numbers_and_names_then_saves_respellings(env):
    app, p, w = env
    asked = []
    orig = app.answers["decisions"]
    app.answers["decisions"] = lambda u: asked.append(u) or orig(u)
    out = run(speech.prepare(app, p))
    assert out["years"] == {} and asked == []                                            # "in 1998" is clearly a year: code decides, Qwen is not asked
    assert speech.pron(p) == {"Schmellogs": "Shmell-logs"}                               # only respellings that differ from the name are kept
    l = {x["line"]: x for x in speech.state(p)["lines"]}
    assert l[1]["spoken"] == "Good morning, it's three fifteen p.m." and "nineteen ninety-eight" in l[3]["spoken"]
    assert (p.dir / "voices/pronunciations.json").exists()


def test_a_misheard_name_is_respelled_then_passes_on_the_second_attempt(env):
    app, p, w = env
    out = run(speech.generate(app, p))
    ls = {l["line"]: l for l in speech.state(p)["lines"]}
    assert out == {"generated": 3, "needs_review": 0} and all(l["status"] == "generated" for l in ls.values())
    assert len(ls[3]["attempts"]) == 2 and ls[3]["attempts"][0]["wer"] > 0 and ls[3]["attempts"][1]["wer"] == 0       # attempt 1: heard 'schmellox'; Qwen respelled; attempt 2 passes
    assert "Shmell-logs" in ls[3]["spoken"] and ls[3]["text"].count("Schmellogs") == 1                              # the ORIGINAL text is untouched
    assert len(ls[1]["attempts"]) == 1 and len(ls[2]["attempts"]) == 1                                               # lines that passed were never re-recorded
    assert speech.pron(p)["Schmellogs"] == "Shmell-logs" and (p.dir / "audio/speech/line_003.wav").exists()
    assert w.models.index("qwen") > w.models.index("gpu_for_tts") and w.models.count("tts_off") == 2              # batched by model: TTS, unload, Qwen respell, TTS again


def test_a_line_that_never_passes_is_capped_at_four_attempts_and_flagged(env, monkeypatch):
    app, p, w = env
    w.never.add("trash")
    out = run(speech.generate(app, p))
    ls = {l["line"]: l for l in speech.state(p)["lines"]}
    assert out == {"generated": 2, "needs_review": 1} and ls[2]["status"] == "needs_review" and len(ls[2]["attempts"]) == 4 and ls[2]["file"]
    assert len({a["seed"] for a in ls[2]["attempts"]}) == 4                                                           # a different seed each time
    assert sum(1 for c in w.spoken_calls if c[1] == "I want trash.") == 4


def test_editing_one_line_rerecords_only_that_line_and_keeps_a_voice_change(env):
    app, p, w = env
    run(speech.generate(app, p))
    n = len(w.spoken_calls)
    speech.edit_line(p, 2, text="I want pancakes.")
    ls = {l["line"]: l for l in speech.state(p)["lines"]}
    assert ls[2]["status"] == "stale" and ls[1]["status"] == "generated" and p.data["script"]["meta"][0]["dialogue"][1]["text"] == "I want pancakes."
    run(speech.generate(app, p))
    assert len(w.spoken_calls) == n + 1 and w.spoken_calls[-1][1] == "I want pancakes."
    voices.save({"voice_id": "kid_v2", "name": "kid2", "character": "kid", "settings": {"speed": 1.0, "seed": 9, "language": "english"}, "approved": True, "prompt": "y"})
    speech.edit_line(p, 2, voice="kid_v2")
    assert speech.state(p)["cast"]["kid"] == "kid_v2" and ls[2]["status"] == "stale"


def test_lines_are_placed_in_shots_and_speech_length_sets_the_shot_length(env):
    app, p, w = env
    run(speech.generate(app, p))
    s1, s2 = new_shot(1, kind="video", duration=3.0), new_shot(2, kind="video", duration=3.0)
    s1["scene_id"], s2["scene_id"] = 1, 2
    s1["stages"]["video"]["attempts"].append({"n": 1, "file": "c.mp4"}); s1["stages"]["video"]["status"] = "done"
    p.data["shots"] = [s1, s2]
    assert run(speech.assign_to_shots(app, p)) == 3
    flags = speech.place(app, p)
    a, b = p.shot("s01"), p.shot("s02")
    assert [d["line"] for d in a["dialogue"]] == [1, 2] and a["dialogue"][0]["offset"] == pytest.approx(0.35) and a["dialogue"][1]["offset"] > a["dialogue"][0]["offset"] + a["dialogue"][0]["duration"]
    assert a["kind"] == "lipsync" and a["speech"]["on_screen"] and (p.dir / a["speech"]["file"]).exists() and b["kind"] == "video" and not b["speech"]["on_screen"]   # voice-over: no lip-sync
    total = a["dialogue"][1]["offset"] + a["dialogue"][1]["duration"] + speech.TAIL
    assert a["duration"] == pytest.approx(max(3.0, min(8.0, total)), abs=0.01) and flags == []
    assert a["stages"]["video"]["status"] == "pending"                                                                 # its clip is made from the speech, so it is redone
    info = sf.info(str(p.dir / a["speech"]["file"])); assert info.frames / info.samplerate == pytest.approx(a["duration"], abs=0.05)


def test_speech_too_long_for_a_clip_is_flagged(env, monkeypatch):
    app, p, w = env
    run(speech.generate(app, p))
    for l in speech.state(p)["lines"]:
        l["duration"] = 6.0
    s1 = new_shot(1, kind="video", duration=3.0); s1["scene_id"] = 1
    p.data["shots"] = [s1]
    for l in speech.state(p)["lines"]:
        l["shot_id"], l["on_screen"] = "s01", True
    fl = speech.place(app, p)
    assert fl and fl[0]["shot"] == "s01" and fl[0]["limit"] == 8.0 and p.shot("s01")["duration"] == 8.0


def test_a_long_exchange_spills_into_the_following_shots_instead_of_overfilling_one(env):
    app, p, w = env
    run(speech.generate(app, p))
    ls = speech.state(p)["lines"]
    for l, d in zip(ls, (4.0, 4.0, 4.0)):
        l["duration"], l["scene_id"] = d, 1
    shots = []
    for i in (1, 2, 3):
        sh = new_shot(i, kind="video", duration=3.0); sh["scene_id"] = 1; shots.append(sh)
    p.data["shots"] = shots
    app.answers["assignments"] = lambda u: [{"line": n, "shot_id": "s01", "on_screen": True} for n in (1, 2, 3)]           # Qwen dumps all three lines on the first shot
    run(speech.assign_to_shots(app, p))
    got = [l["shot_id"] for l in ls]
    assert got == ["s01", "s02", "s03"] and [l["on_screen"] for l in ls] == [True, False, False]                          # 8 s limit minus lead-in and tail leaves 7.15 s: one 4 s line per shot; moved lines are voice-over
    assert speech.place(app, p) == [] and speech.state(p).get("assign_flags") == []
    app.answers["assignments"] = lambda u: [{"line": n, "shot_id": "s01", "on_screen": True} for n in (1, 2, 3)]
    p.data["shots"] = shots[:1]                                                                                           # only one shot: the scene cannot hold 12 s of speech
    run(speech.assign_to_shots(app, p))
    assert speech.state(p)["assign_flags"] and "more speech than its shots can carry" in speech.state(p)["assign_flags"][0]["note"]
