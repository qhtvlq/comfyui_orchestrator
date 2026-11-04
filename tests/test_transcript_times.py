"""Editing when a transcript line starts and ends."""
import os, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from fastapi.testclient import TestClient
from orchestrator import listener as L, server, transcripts as T
from orchestrator.store import Store


def project(duration=30.0):
    p = Store(tempfile.mkdtemp()).create("t")
    p.data["assets"].append({"id": "aud1", "kind": "audio", "name": "a.wav", "path": "assets/a.wav", "role": "master", "duration": duration})
    def ln(i, s, e, text):
        ws = L.retime_words(text, s, e)
        return {"id": i, "speaker": None, "start": s, "end": e, "text": text, "words": ws, "edited_by_user": False, "unwanted": False}
    p.data["transcript"] = {"source": "assets/a.wav", "kind": "speech", "approved": 123.0, "lines": [ln(1, 0.0, 2.6, "Good morning what do you want"), ln(2, 3.2, 5.0, "I want trash"), ln(3, 6.9, 12.3, "Trash you cannot eat trash")]}
    return p


def test_moving_the_end_stretches_the_words_with_it_and_the_approval_no_longer_holds():
    p = project()
    ln = T.edit_line(p, 2, start=3.0, end=6.0)
    assert (ln["start"], ln["end"]) == (3.0, 6.0) and ln["edited_by_user"] and "_warn" not in ln
    ws = ln["words"]
    assert ws[0]["start"] == 3.0 and ws[-1]["end"] == 6.0 and all(a["end"] <= b["start"] + 0.011 for a, b in zip(ws, ws[1:]))
    assert p.data["transcript"]["approved"] is None


def test_only_the_start_can_move_and_confidence_flags_are_kept():
    p = project()
    p.data["transcript"]["lines"][1]["words"][1]["unsure"] = True
    ln = T.edit_line(p, 2, start=4.0)
    assert ln["start"] == 4.0 and ln["end"] == 5.0 and ln["words"][1]["unsure"] is True and ln["words"][0]["start"] == 4.0


def test_a_retyped_line_is_re_timed_over_its_new_span():
    p = project()
    ln = T.edit_line(p, 2, text="I really want trash", start=3.0, end=7.0)
    assert [w["w"] for w in ln["words"]] == ["I", "really", "want", "trash"] and ln["words"][0]["start"] == 3.0 and ln["words"][-1]["end"] == pytest.approx(7.0, abs=0.02)


def test_impossible_times_are_refused_with_a_reason():
    p = project()
    for kw, msg in (({"start": -1.0}, "before the audio"), ({"start": 5.0, "end": 5.05}, "at least"), ({"end": 31.0}, "only 30.0 s long")):
        with pytest.raises(ValueError, match=msg):
            T.edit_line(p, 2, **kw)
    assert (p.data["transcript"]["lines"][1]["start"], p.data["transcript"]["lines"][1]["end"]) == (3.2, 5.0)        # nothing changed


def test_the_lines_stay_in_order_but_may_overlap_a_neighbour_with_a_warning():
    p = project()
    with pytest.raises(ValueError, match="cannot start after it"):
        T.edit_line(p, 2, start=7.0, end=9.0)               # would start after line 3 starts
    with pytest.raises(ValueError, match="cannot start before it"):
        T.edit_line(p, 3, start=2.0)                        # would start before line 2 starts
    ln = T.edit_line(p, 2, end=7.5)
    assert "overlaps line 3 by 0.6 s" in ln["_warn"] and ln["end"] == 7.5
    ln = T.edit_line(p, 2, start=2.0)
    assert "overlaps line 1 by 0.6 s" in ln["_warn"]


def test_rescale_words_keeps_proportions():
    ws = L.retime_words("one two three four", 10.0, 14.0)
    out = L.rescale_words(ws, (10.0, 14.0), (20.0, 22.0))
    assert out[0]["start"] == 20.0 and out[-1]["end"] == 22.0 and out[1]["end"] - out[1]["start"] == pytest.approx((ws[1]["end"] - ws[1]["start"]) / 2, abs=0.02)


def test_the_times_can_be_edited_over_http_and_an_approved_transcript_stays_approved(tmp_path):
    os.environ["ORCH_PROJECTS"] = str(tmp_path)
    api = server.create_app()
    A = api.state.orch
    A.store.root = Path(tmp_path)
    c = TestClient(api)
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    p = A.store.get(pid)
    src = project()
    p.data["assets"] = src.data["assets"]; p.data["transcript"] = src.data["transcript"]
    (p.dir / "assets").mkdir(exist_ok=True)
    p.save()
    T.approve(p)
    r = c.put(f"/api/projects/{pid}/transcript/lines/2", json={"start": 3.0, "end": 6.5})
    assert r.status_code == 200 and (r.json()["start"], r.json()["end"]) == (3.0, 6.5)
    assert c.get(f"/api/projects/{pid}").json()["transcript"]["approved"]               # re-approved with the edit, so later stages read the new times
    bad = c.put(f"/api/projects/{pid}/transcript/lines/2", json={"start": 5.0, "end": 4.0})
    assert bad.status_code == 400 and "at least" in bad.json()["detail"]
    assert c.get(f"/api/projects/{pid}").json()["transcript"]["lines"][1]["end"] == 6.5
