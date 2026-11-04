"""Transcript editing and approval at the project level (no models)."""
import json, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import pytest
from orchestrator import gates, listener as L, transcripts as T, writing
from orchestrator.store import Store
from test_writing import FakeLLM, run


def mk():
    p = Store(tempfile.mkdtemp()).create("song")
    gates.init_workflow(p)
    words = lambda ws, t0: [{"w": w, "start": t0 + i * 0.5, "end": t0 + i * 0.5 + 0.45, "conf": 0.9} for i, w in enumerate(ws)]
    lines = [{"start": 0.0, "end": 2.0, "text": "at midnight hear that roll", "words": words("at midnight hear that roll".split(), 0.0)},
             {"start": 3.0, "end": 5.0, "text": "down the graveyard road", "words": words("down the graveyard road".split(), 3.0)},
             {"start": 6.0, "end": 8.0, "text": "oh yeah", "words": words("oh yeah".split(), 6.0)}]
    lines[1]["words"][2]["conf"] = 0.3
    p.data["transcript"] = L.to_transcript("assets/song.wav", "singing", lines, {"model": "large-v2", "approved": None})
    return p


def test_edit_retimes_words_and_cancels_any_earlier_approval():
    p = mk()
    T.approve(p)
    assert p.data["transcript"]["approved"]
    ln = T.edit_line(p, 2, text="down the graveyard road we go", speaker="singer")
    assert ln["edited_by_user"] and ln["speaker"] == "singer" and len(ln["words"]) == 6 and ln["words"][0]["start"] == 3.0 and ln["words"][-1]["end"] == pytest.approx(5.0, abs=0.02)
    assert all(not w["unsure"] for w in ln["words"]) and p.data["transcript"]["approved"] is None           # editing re-opens the approval
    assert T.unsure_words(p.data["transcript"]) == 0


def test_split_merge_renumber_and_keep_timing():
    p = mk()
    T.split(p, 1, 2)
    t = p.data["transcript"]
    assert [l["text"] for l in t["lines"]][:2] == ["at midnight", "hear that roll"] and [l["id"] for l in t["lines"]] == [1, 2, 3, 4]
    assert t["lines"][1]["start"] == 1.0
    T.merge_next(p, 1)
    assert [l["text"] for l in p.data["transcript"]["lines"]][0] == "at midnight hear that roll" and len(p.data["transcript"]["lines"]) == 3
    with pytest.raises(ValueError):
        T.merge_next(p, 3)


def test_approval_writes_only_wanted_lines_to_the_file_later_stages_read():
    p = mk()
    T.edit_line(p, 3, unwanted=True)
    out = T.approve(p)
    f = json.loads((p.dir / "audio/transcript.json").read_text())
    assert f == out and [l["id"] for l in f["lines"]] == [1, 2] and f["source"] == "assets/song.wav" and f["kind"] == "singing"
    assert all({"w", "start", "end", "conf"} <= set(w) for w in f["lines"][0]["words"])
    assert T.unsure_words(p.data["transcript"]) == 1                                                       # the 0.3-confidence word is highlighted, never dropped


def test_script_gate_accepts_an_approved_transcript_for_audio_driven_projects():
    p = mk()
    p.data["brief"]["premise"] = "a music video"; gates.approve_gate(p, "brief")
    assert p.data["stage"] == "script"
    assert writing.approve_script(p) == "style" and p.data["transcript"]["approved"] and (p.dir / "audio/transcript.json").exists()


def test_lyrics_in_the_conversation_are_found_and_a_project_with_audio_routes_to_transcription():
    p = mk()
    p.data["messages"] = [{"role": "user", "content": "A music video for Midnight Bone Bus.\n\nHere are the lyrics:\n\n[Verse 1]\nAt midnight, hear that roll\nDown the graveyard road\n\n[Chorus]\nMidnight bone bus"}]
    k = T.find_known_text(p)
    assert k.startswith("[Verse 1]") and "Midnight bone bus" in k and "music video" not in k
    assert [l["section"] for l in L.parse_known_text(k)] == ["Verse 1", "Verse 1", "Chorus"]
    p.data["messages"] = [{"role": "user", "content": "Make a film about a fox."}]
    assert T.find_known_text(p) is None
    p2 = Store(tempfile.mkdtemp()).create("m"); gates.init_workflow(p2); p2.data["brief"]["premise"] = "music video"; gates.approve_gate(p2, "brief")
    p2.data["assets"].append({"id": "aud1", "kind": "audio", "name": "song.wav", "path": "assets/song.wav", "role": "master"})
    assert run(writing.start(FakeLLM(kind="structure_only", needs_script=False), p2)) == "audio" and p2.data["stage"] == "script"          # not skipped: the transcript is what gets approved here
