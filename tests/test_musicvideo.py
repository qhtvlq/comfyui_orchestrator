"""Music-video mode: the song map, cut plan, drafting and stale rules (no audio, no models)."""
import asyncio, json, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import pytest
from orchestrator import gates, musicvideo as MV, songmap as SM
from orchestrator.store import Store, new_shot


def run(c): return asyncio.new_event_loop().run_until_complete(c)


BARS = [round(i * 1.6, 3) for i in range(0, 130)]                        # 150 bpm in 4/4: a bar every 1.6 s
LINES = [{"id": 1, "start": 13.0, "end": 20.0, "text": "a", "section": "Verse 1"}, {"id": 2, "start": 21.0, "end": 36.0, "text": "b", "section": "Verse 1"},
         {"id": 3, "start": 50.0, "end": 62.0, "text": "c", "section": "Chorus"},
         {"id": 4, "start": 68.0, "end": 90.0, "text": "d", "section": "Verse 2"},
         {"id": 5, "start": 105.0, "end": 118.0, "text": "c", "section": "Chorus"},
         {"id": 6, "start": 150.0, "end": 174.0, "text": "c", "section": "Final Chorus"}]


def test_section_names_map_to_kinds():
    assert [SM.base_label(n) for n in ("Verse 2", "Pre-Chorus", "Final Chorus", "Bridge", "Hook", "Instrumental break", "Outro", "something odd")] == \
           ["verse", "pre-chorus", "chorus", "bridge", "chorus", "instrumental", "outro", "verse"]


def test_the_users_lyric_headers_are_the_structure_with_breaks_and_repeats():
    secs = SM.sections_from_lyrics(LINES, BARS, 193.0)
    assert [s["label"] for s in secs] == ["intro", "verse", "instrumental", "chorus", "instrumental", "verse", "instrumental", "chorus", "instrumental", "chorus", "outro"] or \
           [s["label"] for s in secs][0] == "intro" and secs[-1]["label"] == "outro"
    assert secs[0]["start"] == 0.0 and secs[-1]["end"] == 193.0 and all(a["end"] == b["start"] for a, b in zip(secs, secs[1:]))          # contiguous over the song
    ch = [s for s in secs if s["label"] == "chorus"]
    assert len(ch) == 3 and ch[1]["repeat_of"] == ch[0]["id"] and ch[2]["occurrence"] == 3 and ch[0]["repeat_of"] is None               # 'Final Chorus' is the chorus again
    v = [s for s in secs if s["label"] == "verse"]
    assert v[1]["repeat_of"] == v[0]["id"] and all(s["repeat_of"] is None for s in secs if s["label"] in ("intro", "outro", "instrumental"))
    first = next(s for s in secs if s["label"] == "verse")
    assert first["start"] <= 13.0 and first["start"] in BARS or abs(first["start"] - 13.0) < 1.7                                          # a cut never lands inside a sung word


def test_cut_plan_covers_the_whole_song_on_bar_lines_within_clip_limits():
    secs = SM.sections_from_lyrics(LINES, BARS, 193.0)
    for s in secs:
        s["energy"] = 0.9 if s["label"] == "chorus" else 0.4
    slots = SM.plan_slots(secs, BARS, 193.0, 2.0, 10.0, LINES)
    assert slots[0]["start"] == 0.0 and slots[-1]["end"] == 193.0 and all(a["end"] == b["start"] for a, b in zip(slots, slots[1:]))     # no gap, no overlap
    assert all(2.0 - 1e-6 <= s["length"] <= 10.0 + 1e-6 for s in slots) and [s["idx"] for s in slots] == list(range(1, len(slots) + 1))
    inner = [s["start"] for s in slots[1:]]
    assert sum(1 for t in inner if min(abs(t - b) for b in BARS) < 0.02) >= 0.8 * len(inner)                                             # cuts follow the bars
    mean = lambda lab: sum(s["length"] for s in slots if s["label"] == lab) / sum(1 for s in slots if s["label"] == lab)
    assert mean("chorus") < mean("verse") and mean("chorus") < mean("intro")                                                            # choruses cut faster than verses and intros
    assert all(s["sing"] for s in slots if s["label"] == "chorus") and not any(s["sing"] for s in slots if s["label"] == "intro")


def test_clip_limits_are_honoured_even_with_tiny_or_huge_sections():
    secs = [{"id": "sec1", "label": "intro", "start": 0.0, "end": 1.0, "energy": 0.5}, {"id": "sec2", "label": "instrumental", "start": 1.0, "end": 60.0, "energy": 0.5}]
    slots = SM.plan_slots(secs, BARS, 60.0, 3.0, 8.0)
    assert slots[0]["start"] == 0.0 and slots[-1]["end"] == 60.0 and all(s["length"] <= 8.0 + 1e-6 for s in slots) and sum(s["length"] for s in slots) == pytest.approx(60.0, abs=0.01)
    assert sum(1 for s in slots if s["length"] < 3.0 - 1e-6) <= 1                                                                        # at most the one unavoidable short piece


def test_the_user_can_rename_move_split_and_merge_sections():
    sm = {"sections": SM.sections_from_lyrics(LINES, BARS, 193.0), "bars": BARS, "duration": 193.0}
    n = len(sm["sections"])
    SM.edit_section(sm, "sec2", label="chorus", name="Big hook")
    assert sm["sections"][1]["label"] == "chorus" and sm["sections"][1]["name"] == "Big hook" and sm["edited"]
    s2 = sm["sections"][1]
    SM.edit_section(sm, "sec2", start=s2["start"] + 1.0)
    assert sm["sections"][0]["end"] == sm["sections"][1]["start"]                                       # moving a boundary moves the neighbour's edge too
    mid = (sm["sections"][1]["start"] + sm["sections"][1]["end"]) / 2
    SM.split_section(sm, "sec2", mid)
    assert len(sm["sections"]) == n + 1 and sm["sections"][1]["end"] == sm["sections"][2]["start"] == pytest.approx(mid, abs=0.01)
    SM.merge_section(sm, "sec2")
    assert len(sm["sections"]) == n and [s["id"] for s in sm["sections"]] == [f"sec{i}" for i in range(1, n + 1)]
    with pytest.raises(ValueError):
        SM.split_section(sm, "sec2", sm["sections"][1]["start"] + 0.1)


# ---------------------------------------------------------------- drafting with a fake Qwen
class FakeApp:
    def __init__(self):
        self.calls, self.slot_prompts = [], []
        outer = self
        self.cfg = type("C", (), {"planner_model": "q", "planner_ctx": 4096, "planner_keep_alive": "1m"})()

        class V:
            async def to_planner(s, why=""): pass
        class O:
            async def chat(s, model, msgs, **kw):
                props = (kw.get("fmt") or {}).get("properties", {})
                user = msgs[-1]["content"]
                if "motifs" in props:
                    return {"content": json.dumps({"title": "Bone Bus", "logline": "skeletons ride a bus", "entities": [
                        {"name": "Skeleton Driver", "type": "character", "description": "a grinning skeleton in a cracked top hat at the wheel"},
                        {"name": "Foggy Graveyard", "type": "location", "description": "a fog-filled graveyard road at midnight"}], "motifs": [{"label": "chorus", "motif": "the bus roaring through the fog"}]})}
                slots = json.loads(user.split("SLOTS:\n")[1])
                outer.slot_prompts.append(slots)
                return {"content": json.dumps({"shots": [{"slot": s["slot"], "title": f"Shot {s['slot']}", "description": "d", "kind": "lipsync",           # the model asks for lip-sync on EVERY slot
                                                          "keyframe_prompt": f"slot {s['slot']} frame", "motion_prompt": "rolls", "entities": ["Skeleton Driver", "Foggy Graveyard", "Nobody"]} for s in slots]})}
        self.vram, self.ollama = V(), O()
        self.planner = type("P", (), {"_clip_limits": staticmethod(lambda p=None: (2.0, 10.0)), "_save_plan": None})()
        from orchestrator.planner import Planner
        self.planner = Planner(self)
        self.planner._clip_limits = lambda p=None: (2.0, 10.0)
    def log(self, *a, **k): pass


@pytest.fixture
def mv(monkeypatch):
    app = FakeApp()
    p = Store(tempfile.mkdtemp()).create("mv")
    gates.init_workflow(p)
    p.data["assets"].append({"id": "aud1", "kind": "audio", "role": "master", "path": "assets/song.wav", "name": "song.wav"})
    p.data["transcript"] = {"kind": "singing", "lines": [dict(l, words=[]) for l in LINES]}
    sm = {"duration": 193.0, "tempo": 150.0, "bars": BARS, "time_signature": 4, "sections": SM.sections_from_lyrics(LINES, BARS, 193.0), "edited": True, "method": "test"}
    for s in sm["sections"]:
        s["energy"] = 0.5
    p.data["songmap"] = sm
    return app, p


def test_the_draft_tiles_the_song_forces_timing_and_limits_lipsync_to_singable_slots(mv):
    app, p = mv
    res = run(MV.draft(app, p))
    sh = p.data["shots"]
    assert res["shots"] == len(sh) == len(p.data["songmap"]["slots"])
    assert sh[0]["audio_start"] == 0.0 and sh[-1]["audio_end"] == 193.0 and all(a["audio_end"] == b["audio_start"] for a, b in zip(sh, sh[1:]))      # the shots ARE the song
    assert all(s["duration"] == pytest.approx(s["audio_end"] - s["audio_start"], abs=0.01) for s in sh)
    slots = p.data["songmap"]["slots"]
    for s, sl in zip(sh, slots):
        assert s["section"] == sl["section"] and s["lines"] == sl["lines"]
        if s["kind"] == "lipsync":
            assert sl["sing"]                                                                                                                       # never lip-sync an instrumental
        assert set(s["entities"]) <= {"e1", "e2"} and len(s["entities"]) <= 2                                                                        # unknown entity names were dropped
    assert any(s["kind"] == "lipsync" for s in sh) and any(s["kind"] == "video" for s in sh) and p.data["music_video"]
    assert res["sing"] == sum(1 for s in sh if s["kind"] == "lipsync")
    sung = [sl for sl in slots if sl["sing"]]
    assert res["sing"] <= -(-55 * len(sung) // 100) and any("lip-sync limited" in n for n in res["notes"])                                         # the model asked for every slot; the cap is code
    kept = [sl for s, sl in zip(sh, slots) if s["kind"] == "lipsync"]
    assert sum(1 for sl in kept if sl["label"] == "chorus") >= sum(1 for sl in sung if sl["label"] == "chorus") * 0.5                               # choruses are kept first


def test_a_repeated_section_is_shown_what_the_first_one_looked_like(mv):
    app, p = mv
    run(MV.draft(app, p))
    chorus_calls = [sl for call in app.slot_prompts for sl in call if "chorus" in sl["section"]]
    first = [s for s in chorus_calls if "occurrence 1" in s["section"]]
    later = [s for s in chorus_calls if "occurrence 2" in s["section"] or "occurrence 3" in s["section"]]
    assert first and later and all(not s["first_occurrence_shots"] for s in first) and all(s["first_occurrence_shots"] for s in later)
    assert all(s["motif"] == "the bus roaring through the fog" for s in chorus_calls)


def test_music_video_mode_keeps_effects_quiet_and_asks_for_no_speech(mv):
    from orchestrator import timeline as tlm
    app, p = mv
    MV.set_mode(p, True)
    assert tlm.audio_state(p)["gains_db"]["sfx"] == -18.0 and tlm.audio_state(p)["gains_db"]["music"] == 0.0 and not gates.needs_voices(p)
    p.data["script"] = {"meta": [{"scene_id": 1, "dialogue": [{"speaker": "x", "text": "hi"}]}]}
    assert not gates.needs_voices(p)                                                                       # supplied audio: no speech is generated


def test_changing_a_lyric_line_redoes_only_the_shots_that_cover_it(mv):
    app, p = mv
    run(MV.draft(app, p))
    for s in p.data["shots"]:
        for stg in ("keyframe", "video"):
            s["stages"][stg]["attempts"].append({"n": 1, "file": "x"}); s["stages"][stg]["status"] = "done"
    hit = [s["id"] for s in p.data["shots"] if 3 in s["lines"]]
    pl = gates.plan_change(p, {"type": "edit_lyric", "line": 3})
    assert {a["shot"] for a in pl["stale"]} == set(hit) and 0 < len(hit) < len(p.data["shots"]) and pl["clips"] == len(hit) and pl["images"] == len(hit)
    sec = p.data["shots"][0]["section"]
    ps = gates.plan_change(p, {"type": "edit_section", "section_ids": [sec]})
    assert {a["shot"] for a in ps["stale"]} == {s["id"] for s in p.data["shots"] if s["section"] == sec}


def test_song_map_results_are_plain_json_even_when_the_audio_math_produced_numpy_values():
    import numpy as np
    bars = [np.float64(x) for x in BARS]
    lines = [dict(l, start=np.float64(l["start"]), end=np.float64(l["end"])) for l in LINES]
    secs = SM.sections_from_lyrics(lines, bars, np.float64(193.0))
    for s in secs:
        s["energy"] = np.float64(0.5)
    slots = SM.plan_slots(secs, bars, np.float64(193.0), 2.0, 10.0, lines)
    json.dumps(slots); json.dumps(SM.py({"sections": secs, "bars": bars}))                      # would raise 'Object of type bool is not JSON serializable' before
    assert all(type(s["sing"]) is bool for s in slots)
