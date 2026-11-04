"""Rewind to an earlier step: everything made after it is removed (moved aside), that step is open again."""
import sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from orchestrator import gates, rewind as R
from orchestrator.store import Store, new_shot, new_entity


class Bus:
    def emit(self, *a, **k):
        pass


class App:
    busy = None
    tasks: dict = {}
    cfg = type("C", (), {"auto_answer_s": 120, "auto_gates": None})()

    def bus(self, pid):
        return Bus()

    def log(self, *a, **k):
        pass


def touch(p, rel):
    f = p.dir / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"x")


def project(stage="clips"):
    p = Store(tempfile.mkdtemp()).create("t")
    gates.init_workflow(p)
    d = p.data
    d["brief"].update(premise="a film", confirmed=True)
    d["gates"].update(brief=1.0, script="skipped", voices="skipped", style=2.0, references=3.0, keyframes=4.0)
    d["stage"] = stage
    d["look_bible"] = {"prefix": "x", "suffix": "y"}
    d["look"] = {"model": "m"}
    d["styles"] = {"scene": "s", "rounds": [{"id": "r1", "samples": [{"id": "st1"}]}], "chosen": "st1"}
    e = new_entity("e1", "character", "Mom", "a mom")
    e["stages"]["keyframe"].update(status="done", selected=0, attempts=[{"file": "entities/e1/a.png"}])
    e["chosen"] = "e1_c1"
    e["candidates"] = [{"id": "e1_c1", "file": "entities/e1/c1.png"}]
    s = new_shot(1, entities=["e1"])
    s["stages"]["keyframe"].update(status="done", selected=0, attempts=[{"file": "shots/s01/keyframe_a1.png"}])
    s["stages"]["video"].update(status="done", selected=0, attempts=[{"file": "shots/s01/video_a1.mp4"}])
    d["entities"], d["shots"] = [e], [s]
    for rel in ("entities/e1/a.png", "entities/e1/c1.png", "shots/s01/keyframe_a1.png", "shots/s01/video_a1.mp4", "output/final.mp4", "look_bible.json"):
        touch(p, rel)
    d["final"] = {"file": "output/final.mp4"}
    gates.JobLog(p.dir).add("clips", {})
    p.save()
    return p


def test_the_plan_says_what_goes_and_what_stays():
    pl = R.plan(project(), "style")
    text = " | ".join(pl["removes"])
    assert "chosen style" in text and "1 shot" in text and "1 reference image" in text and "film" in text and "samples" in pl["keeps"][0]


def test_rewind_to_style_removes_everything_after_but_keeps_the_style_samples():
    p = project()
    R.apply(App(), p, "style")
    d = p.data
    assert d["stage"] == "style" and d["shots"] == [] and d["entities"] == [] and "look_bible" not in d and "look" not in d and d["final"] is None
    assert d["styles"]["rounds"] and d["styles"]["chosen"] is None
    assert [d["gates"][g] for g in ("style", "references", "keyframes")] == [None, None, None] and d["gates"]["brief"] == 1.0
    for rel in ("shots", "entities", "output/final.mp4", "look_bible.json"):
        assert not (p.dir / rel).exists()
    assert list((p.dir / "rewound").glob("*/entities/e1/a.png")) and list((p.dir / "rewound").glob("*/shots/s01/video_a1.mp4"))   # moved aside, not erased
    assert all(j["status"] == "cancelled" for j in gates.JobLog(p.dir).load())
    assert d.get("gate_hold") and any("Rewound" in m.get("content", "") for m in d["messages"])      # the timer will not pick the style for you


def test_rewind_to_references_keeps_storyboard_and_options_but_unpicks():
    p = project()
    R.apply(App(), p, "references")
    d = p.data
    e, s = d["entities"][0], d["shots"][0]
    assert d["stage"] == "references" and d["look_bible"] and len(d["shots"]) == 1
    assert e["candidates"] and "chosen" not in e and not gates.reference_chosen(e)
    assert s["stages"]["keyframe"]["attempts"] == [] and s["stages"]["video"]["attempts"] == [] and not (p.dir / "shots" / "s01").exists()
    assert d["gates"]["style"] == 2.0 and d["gates"]["references"] is None


def test_rewind_to_clips_keeps_keyframes():
    p = project("review")
    R.apply(App(), p, "clips")
    s = p.data["shots"][0]
    assert p.data["stage"] == "clips" and s["stages"]["keyframe"]["attempts"] and s["stages"]["video"]["attempts"] == []
    assert (p.dir / "shots/s01/keyframe_a1.png").exists() and not (p.dir / "shots/s01/video_a1.mp4").exists() and p.data["gates"]["keyframes"]


def test_you_can_only_go_back_to_an_earlier_known_step():
    p = project("references")
    with pytest.raises(ValueError, match="earlier"):
        R.plan(p, "keyframes")
    with pytest.raises(ValueError, match="cannot rewind"):
        R.plan(p, "script")


def test_the_endpoint_asks_first_refuses_while_busy_then_rewinds(tmp_path):
    import os
    from pathlib import Path as P
    from fastapi.testclient import TestClient
    from orchestrator import server
    os.environ["ORCH_PROJECTS"] = str(tmp_path)
    api = server.create_app(); A = api.state.orch
    A.store.root = P(tmp_path)
    c = TestClient(api)
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    p = A.store.get(pid)
    gates.init_workflow(p)
    p.data["stage"] = "references"
    p.data["gates"].update(brief=1.0, script="skipped", voices="skipped", style=2.0)
    p.data["look_bible"] = {"prefix": "a", "suffix": "b"}
    p.save()
    r = c.post(f"/api/projects/{pid}/rewind", json={"target": "style"})
    assert r.status_code == 409 and r.json()["detail"]["requires_confirmation"] and "chosen style" in r.json()["detail"]["plan"]["removes"][0]
    A.busy = "job:keyframes:x"
    assert c.post(f"/api/projects/{pid}/rewind", json={"target": "style", "confirm": True}).status_code == 409
    assert A.store.get(pid).data["stage"] == "references"
    A.busy = None
    r = c.post(f"/api/projects/{pid}/rewind", json={"target": "style", "confirm": True})
    assert r.status_code == 200 and r.json()["stage"] == "style" and "look_bible" not in A.store.get(pid).data
    assert c.post(f"/api/projects/{pid}/rewind", json={"target": "keyframes", "confirm": True}).status_code == 400
