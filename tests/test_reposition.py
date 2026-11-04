"""Fixing a keyframe's arrangement by animating it (no GPU: ComfyUI, the vision model and the critic are fakes; ffmpeg makes the clip)."""
import asyncio, subprocess, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from PIL import Image
from orchestrator import reposition as R
from orchestrator.store import Store, new_shot
from orchestrator.workflows import Workflow


def run(c): return asyncio.new_event_loop().run_until_complete(c)


class Comfy:
    def __init__(self): self.vals = None
    async def upload(self, path, subfolder=""): return f"{subfolder}/{Path(path).name}"
    async def queue(self, graph): return "p1"
    async def wait(self, pid, prog): return {"outputs": {"75": {"images": [{"filename": "c.mp4", "subfolder": "", "type": "output"}]}}}
    async def download(self, item, dest):
        # a clip whose colour changes over time: red -> blue
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=128x72:r=24:d=2.5", "-f", "lavfi", "-i", "color=c=blue:s=128x72:r=24:d=2.5", "-filter_complex", "[0][1]concat=n=2:v=1:a=0",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dest)], check=True)


class Ollama:
    def __init__(self, vision): self.vision = vision
    async def has_vision(self, m): return self.vision


def setup(vision=False, pick=None):
    wf = Workflow("ltx25_i2v", {}, {"stage": "video", "family": "ltx25", "limits": {"min_seconds": 2, "max_seconds": 10}, "params": {"negative": []}, "negative_base": "ugly", "output": "75"})
    class WL:
        items = {"ltx25_i2v": wf}
        def video_for(self, fam): return [wf]
    calls = []
    class Vram:
        async def to_comfy(self, *a, **k): calls.append("comfy")
        async def to_planner(self, *a, **k): calls.append("planner")
    class Critic:
        async def _call(s, prompt, images, schema):
            calls.append(("pick", len(images), prompt))
            return pick
        async def review_keyframe(s, p, shot, att):
            return {"verdict": "pass", "score": 0.9, "issues": [], "critical": 0, "minor": 0, "failed_check": None, "fixes": [], "checks": []}
    app = type("A", (), {"workflows": WL(), "comfy": Comfy(), "vram": Vram(), "ollama": Ollama(vision), "critic": Critic(), "cfg": type("C", (), {"video_family": "ltx25", "planner_model": "q"})(),
                         "log": lambda s, *a, **k: None, "bus": lambda s, pid: type("B", (), {"emit": lambda *a, **k: None})()})()
    p = Store(tempfile.mkdtemp()).create("t")
    p.data["settings"]["video_family"] = "ltx25"
    shot = new_shot(1, keyframe_prompt="A raccoon sits on top of a wooden table.", motion_prompt="He eats.")
    p.data["shots"] = [shot]
    f = p.dir / "shots/s01/keyframe_a1.png"
    f.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (640, 360), "grey").save(f)
    shot["stages"]["keyframe"].update(status="done", attempts=[{"n": 1, "file": "shots/s01/keyframe_a1.png"}])
    shot["stages"]["video"].update(status="done", attempts=[{"n": 1, "file": "shots/s01/video_a1.mp4"}])
    return app, p, shot, calls


def test_sources_resolve_or_explain():
    app, p, shot, _ = setup()
    assert R.resolve_source(p, shot, None)[0] == "shots/s01/keyframe_a1.png"
    assert R.resolve_source(p, shot, "attempt:1")[1] == "keyframe attempt 1" and R.resolve_source(p, shot, "1")[0].endswith("keyframe_a1.png")
    for bad in ("attempt:7", "img9", "shot:s09"):
        with pytest.raises(ValueError, match="no image to animate"):
            R.resolve_source(p, shot, bad)


def test_fit_to_canvas_crops_to_the_project_aspect(tmp_path):
    Image.new("RGB", (400, 400), "red").save(tmp_path / "sq.png")
    out = R.fit_to_canvas(tmp_path / "sq.png", tmp_path / "o" / "f.png", (320, 160))
    assert Image.open(out).size == (320, 160)


def test_without_vision_the_last_frame_becomes_the_keyframe_and_the_old_clip_is_stale():
    app, p, shot, calls = setup(vision=False)
    att = run(R.run(app, p, "s01", "The raccoon climbs onto the table and sits.", None, None, None))
    st = shot["stages"]["keyframe"]
    assert len(st["attempts"]) == 2 and st["selected"] == 1 and st["status"] == "done" and att["strategy"] == "reposition"
    r = att["reposition"]
    assert r["frame"] == 7 == r["frames"] and r["reason"].startswith("picked the last frame") and r["motion"].startswith("The raccoon climbs")
    assert Image.open(p.dir / att["file"]).getpixel((60, 30))[2] > 150                      # the last frame of the red -> blue clip is blue
    assert all((p.dir / c).exists() for c in r["candidates"]) and (p.dir / r["clip"]).exists()
    assert shot["stages"]["video"]["status"] == "pending"                                    # the clip made from the old keyframe is stale
    assert "Locked-off camera" in R.move_prompt("X moves.") and att["review"]["verdict"] == "pass"
    assert any("moved the pieces into place" in m.get("content", "") for m in p.data["messages"])


def test_with_vision_the_frame_qwen_picks_is_used_and_a_mismatch_flags_it():
    app, p, shot, calls = setup(vision=True, pick={"frame": 3, "matches": False, "reason": "closest, but he is still beside the table"})
    att = run(R.run(app, p, "s01", "He climbs up.", "current", "the raccoon on top of the table", 3.0))
    assert att["reposition"]["frame"] == 3 and att["reposition"]["matches"] is False and shot["stages"]["keyframe"]["unresolved"] is True
    pick = next(c for c in calls if isinstance(c, tuple))
    assert pick[1] == 7 and "the raccoon on top of the table" in pick[2] and calls.index("comfy") < calls.index("planner")
    app2, p2, shot2, _ = setup(vision=True, pick={"frame": 99, "matches": True, "reason": "x"})
    assert run(R.run(app2, p2, "s01", "He climbs up.", None, None, None))["reposition"]["frame"] == 7        # a nonsense frame number falls back to the last


def test_it_refuses_empty_or_unknown_requests():
    app, p, shot, _ = setup()
    with pytest.raises(ValueError, match="what should move"):
        run(R.run(app, p, "s01", "  ", None, None, None))
    with pytest.raises(ValueError, match="no shot"):
        run(R.run(app, p, "s99", "x", None, None, None))


def test_the_planner_tool_validates_and_queues():
    from orchestrator.planner import Planner, TOOLS
    app, p, shot, _ = setup()
    jobs = []
    app.jobq = type("Q", (), {"enqueue": lambda s, pid, kind, params: jobs.append((kind, params)) or {"id": "j9"}})()
    pl = Planner(app)
    assert "reposition_keyframe" in {t["function"]["name"] for t in TOOLS}
    ok, info = pl._reposition(p, {"shot_id": "s01", "motion": "He climbs onto the table.", "target": "on the table"})
    assert ok.startswith("Queued") and jobs[0][0] == "kf_reposition" and jobs[0][1]["motion"].startswith("He climbs") and jobs[0][1]["target"] == "on the table"
    assert pl._reposition(p, {"shot_id": "s01", "motion": ""})[0].startswith("error")
    assert pl._reposition(p, {"shot_id": "s01", "motion": "x", "source": "img9"})[0].startswith("error: no image to animate")
    assert pl._reposition(p, {"shot_id": "s77", "motion": "x"})[0].startswith("error: no shot")
    p.data["workflow"] = "gated"
    for stage, allowed in (("references", False), ("keyframes", True), ("clips", True), ("review", True)):
        p.data["stage"] = stage
        assert ("reposition_keyframe" in {t["function"]["name"] for t in Planner.tools_for(p)}) == allowed
