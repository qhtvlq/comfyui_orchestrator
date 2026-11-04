"""Longer and seamless shots (no GPU: ffmpeg makes the clips, the render call is a fake)."""
import asyncio, subprocess, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from orchestrator import continuity as C, media
from orchestrator.store import Store, new_shot
from orchestrator.workflows import Workflow


def run(c): return asyncio.new_event_loop().run_until_complete(c)


def clip(path, secs=1.0, color="red", audio=True):
    args = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s=128x72:r=24:d={secs}"]
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=f=440:d={secs}", "-c:a", "aac", "-shortest"]
    subprocess.run(args + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)


def test_segment_plan_uses_the_fewest_equal_segments():
    assert C.segment_plan(5, 2, 10) == [5.0]
    assert C.segment_plan(18, 2, 10) == [9.0, 9.0]
    assert C.segment_plan(25, 2, 10) == [8.33, 8.33, 8.33]
    assert C.segment_plan(1, 2, 10) == [2.0]                       # never shorter than the model's minimum
    assert len(C.segment_plan(500, 2, 10)) == 9                    # capped at MAX_TOTAL_S


def test_mode_only_applies_to_video_shots_and_end_spec_defaults():
    s = new_shot(1)
    assert C.mode(s) == "single" and C.end_spec(s) is None
    s.update(continuity="first_last")
    assert C.mode(s) == "first_last" and C.end_spec(s) == "next_shot"
    s.update(continuity="extend", end_from="s05")
    assert C.end_spec(s) == "s05"
    s["kind"] = "lipsync"
    assert C.mode(s) == "single"                                   # lip-sync is driven by its audio segment


def test_beats_fall_back_to_the_motion_prompt_told_to_carry_on():
    s = new_shot(1, motion_prompt="The stag walks along the cliff.")
    b = C.beats(s, 3)
    assert b[0] == "The stag walks along the cliff." and all("carries on without a cut" in x and "The stag walks" in x for x in b[1:])
    s["segment_prompts"] = ["a", "b"]
    assert C.beats(s, 3)[:2] == ["a", "b"] and len(C.beats(s, 3)) == 3
    assert C.beats(s, 1) == ["a"]


def test_problems_catch_what_cannot_work():
    class W:
        def __init__(self, **m): self.meta, self.lipsync, self.problems = m, False, []; self.limits = m.get("limits", {})
    class WL:
        items = {"ltx25_flf": object()}
        def video_for(self, fam): return [W(limits={"min_seconds": 2, "max_seconds": 10})]
    app = type("A", (), {"workflows": WL(), "cfg": type("C", (), {"video_family": "ltx25"})()})()
    st = Store(tempfile.mkdtemp())
    p = st.create("t")
    a, b = new_shot(1, duration=14.0), new_shot(2)
    p.data["shots"] = [a, b]
    assert "longer than one clip" in C.problems(app, p, a)[0]
    a["continuity"] = "extend"
    assert C.problems(app, p, a) == []
    a.update(continuity="first_last", end_from="generate", duration=5)
    assert "needs end_change" in C.problems(app, p, a)[0]
    b.update(continuity="first_last", end_from="next_shot", duration=5)
    assert "last shot" in C.problems(app, p, b)[0]
    a.update(end_from="s09", end_change="x")
    assert "not a shot" in C.problems(app, p, a)[0]
    assert C.dependents(p, b) == [] and C.dependents(p, a) == []
    a["end_from"] = "next_shot"
    assert [s["id"] for s in C.dependents(p, b)] == ["s01"]        # re-rendering s02's keyframe makes s01's clip stale


def test_stitch_drops_the_repeated_frame_and_keeps_audio_and_last_frame_is_the_end():
    d = Path(tempfile.mkdtemp())
    clip(d / "a.mp4", 1.0, "red"); clip(d / "b.mp4", 1.0, "blue"); clip(d / "c.mp4", 1.0, "green")
    run(C.stitch([d / "a.mp4", d / "b.mp4", d / "c.mp4"], d / "out.mp4"))
    info = run(media.probe(d / "out.mp4"))
    assert info["has_audio"] and info["duration"] == pytest.approx(3.0 - 2 / 24, abs=0.15)      # two repeated frames dropped
    run(C.last_frame(d / "out.mp4", d / "last.png"))
    from PIL import Image
    r, g, b = Image.open(d / "last.png").convert("RGB").getpixel((60, 30))
    assert g > 100 and r < 90 and b < 90                                                             # the last frame is the last clip's colour (green)
    run(C.stitch([d / "a.mp4"], d / "one.mp4"))
    assert (d / "one.mp4").exists()
    clip(d / "n1.mp4", 1.0, "red", audio=False); clip(d / "n2.mp4", 1.0, "blue", audio=False)
    run(C.stitch([d / "n1.mp4", d / "n2.mp4"], d / "n.mp4"))
    assert not run(media.probe(d / "n.mp4")).get("has_audio")


class WF:
    def __init__(self, name, end=False, lo=2, hi=10):
        self.name, self.problems, self.lipsync = name, [], False
        self.meta = {"limits": {"min_seconds": lo, "max_seconds": hi}, "params": {"negative": []}, "negative_base": "ugly", **({"end_image": True} if end else {})}
        self.limits = self.meta["limits"]


class Runner:
    async def pick_workflow(self, shot, stage, c): return c[0]
    async def triage(self, *a): return {"action": "give_up", "reason": ""}


def pipe(tmp, shots, with_end=True):
    st = Store(tmp)
    p = st.create("t")
    p.data["shots"] = shots
    plain, flf = WF("ltx25_i2v"), WF("ltx25_flf", end=True)
    class WLib:
        items = {"ltx25_flf": flf, "ltx25_i2v": plain}
        def video_for(self, fam): return [plain, flf] if with_end else [plain]
    app = type("A", (), {"workflows": WLib(), "runner": Runner(), "cfg": type("C", (), {"video_family": "ltx25"})(), "comfy": None})()
    class PL:
        events = []
        def __init__(s): s.p, s.app, s.sent = p, app, []
        def log(s, *a, **k): pass
        def emit(s, *a, **k): pass
        def set_status(s, shot, stage, status): shot["stages"][stage]["status"] = status
        def _look_negative(s): return "blurry"
        async def _upload(s, path): return str(path)
        def _pick_candidates(s, shot, stage, end_image=False):
            return ([plain] + ([flf] if end_image and with_end else [])), {}
    return PL(), p


def test_an_extended_shot_chains_segments_from_the_last_frame_and_joins_them(monkeypatch):
    tmp = tempfile.mkdtemp()
    s1 = new_shot(1, duration=18.0, motion_prompt="The stag walks on.")
    s1.update(continuity="extend", segment_prompts=["It walks up the path.", "It reaches the cliff edge."])
    pl, p = pipe(tmp, [s1])
    kf = p.dir / "shots" / "s01" / "keyframe_a1.png"
    kf.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    Image.new("RGB", (128, 72), "white").save(kf)
    s1["stages"]["keyframe"].update(status="done", attempts=[{"n": 1, "file": "shots/s01/keyframe_a1.png"}])
    calls = []
    async def fake_render(pl_, wf, shot, vals, dest, on_prog):
        calls.append((wf.name, dict(vals)))
        clip(dest, 1.0, ["red", "green"][len(calls) - 1])
    monkeypatch.setattr(C, "_render_one", fake_render)
    run(C.generate(pl, s1))
    st = s1["stages"]["video"]
    assert st["status"] == "generated" and len(calls) == 2
    assert calls[0][1]["duration"] == 9.0 and calls[0][1]["prompt"] == "It walks up the path." and calls[1][1]["prompt"] == "It reaches the cliff edge."
    assert calls[0][1]["image"].endswith("keyframe_a1.png") and calls[1][1]["image"].endswith("video_a1_seg1_last.png")      # segment 2 starts on segment 1's last frame
    att = st["attempts"][0]
    assert [x["n"] for x in att["segments"]] == [1, 2] and (p.dir / att["file"]).exists() and att["continuity"] == "extend"
    assert run(media.probe(p.dir / att["file"]))["duration"] > 1.8


def test_first_last_uses_the_two_frame_workflow_with_the_next_shots_keyframe(monkeypatch):
    tmp = tempfile.mkdtemp()
    s1, s2 = new_shot(1, duration=6.0, motion_prompt="She turns."), new_shot(2)
    s1.update(continuity="first_last", end_from="next_shot")
    pl, p = pipe(tmp, [s1, s2])
    from PIL import Image
    for s in (s1, s2):
        f = p.dir / "shots" / s["id"] / "keyframe_a1.png"
        f.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (128, 72), "white").save(f)
        s["stages"]["keyframe"].update(status="done", attempts=[{"n": 1, "file": f"shots/{s['id']}/keyframe_a1.png"}])
    calls = []
    async def fake_render(pl_, wf, shot, vals, dest, on_prog):
        calls.append((wf.name, dict(vals)))
        clip(dest, 1.0)
    monkeypatch.setattr(C, "_render_one", fake_render)
    run(C.generate(pl, s1))
    assert [c[0] for c in calls] == ["ltx25_flf"] and calls[0][1]["end_image"].endswith("s02/keyframe_a1.png") and calls[0][1]["image"].endswith("s01/keyframe_a1.png")
    assert s1["stages"]["video"]["attempts"][0]["end_image"] == "shots/s02/keyframe_a1.png"
    s2["stages"]["keyframe"]["status"] = "pending"                                           # the next shot has no keyframe yet: a clear failure, not a bad clip
    s1["stages"]["video"].update(status="pending", attempts=[])
    run(C.generate(pl, s1))
    assert s1["stages"]["video"]["status"] == "failed" and "not ready" in s1["stages"]["video"]["attempts"][0]["error"]


def test_without_a_two_frame_workflow_it_still_renders_and_says_so(monkeypatch):
    tmp = tempfile.mkdtemp()
    s1, s2 = new_shot(1, duration=5.0, motion_prompt="x"), new_shot(2)
    s1.update(continuity="first_last", end_from="next_shot")
    pl, p = pipe(tmp, [s1, s2], with_end=False)
    from PIL import Image
    for s in (s1, s2):
        f = p.dir / "shots" / s["id"] / "keyframe_a1.png"
        f.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (128, 72), "white").save(f)
        s["stages"]["keyframe"].update(status="done", attempts=[{"n": 1, "file": f"shots/{s['id']}/keyframe_a1.png"}])
    async def fake_render(pl_, wf, shot, vals, dest, on_prog): clip(dest, 1.0)
    monkeypatch.setattr(C, "_render_one", fake_render)
    run(C.generate(pl, s1))
    att = s1["stages"]["video"]["attempts"][0]
    assert s1["stages"]["video"]["status"] == "generated" and att["end_image"] is None and "does not end on the chosen picture" in att["notes"][0]


def test_guide_plan_speeds_the_arc_up_to_fit_one_clip_and_frames_are_8n_plus_1():
    g = C.guide_plan(20, 2, 10)
    assert g == {"n": 2, "seg_s": 10.0, "total": 20.0, "guide_s": 10.0, "speed": 2.0}
    assert C.guide_plan(30, 2, 10)["n"] == 3 and C.guide_plan(30, 2, 10)["speed"] == 3.0
    assert C.frames_for(10) == 241 and C.frames_for(3) == 73 and C.frames_for(2.7) == 65


def test_retime_cuts_the_fast_clip_in_pieces_and_slows_each_to_the_right_length(tmp_path):
    # a 4 s guide in which a counter runs at 2x; cut in 2 and slowed 2x each piece is 4 s (97 frames) and plays the first / second half of the action
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=24:d=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(tmp_path / "g.mp4")], check=True)
    parts = run(C.retime_parts(tmp_path / "g.mp4", 2, 2.0, 4.0, tmp_path / "out", "a1"))
    assert [p.name for p in parts] == ["a1_part1.mp4", "a1_part2.mp4"]
    for p_ in parts:
        info = run(media.probe(p_))
        assert info["duration"] == pytest.approx(97 / 24, abs=0.05) and info["width"] == 128 and not info.get("has_audio")
    cnt = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(parts[1])], capture_output=True, text=True).stdout.strip()
    assert cnt == "97"


def test_a_guided_shot_renders_the_arc_once_then_steers_each_segment_and_chains_their_frames(monkeypatch):
    tmp = tempfile.mkdtemp()
    s1 = new_shot(1, duration=20.0, motion_prompt="The gull flies across the bay.")
    s1.update(continuity="guided", guide_prompt="The gull flies the whole bay in one quick sweep.", segment_prompts=["It leaves the cliff.", "It reaches the lighthouse."])
    pl, p = pipe(tmp, [s1])
    ctl = WF("ltx25_control"); ctl.meta["negative_base"] = "ugly"
    pl.app.workflows.items["ltx25_control"] = ctl
    from PIL import Image
    kf = p.dir / "shots" / "s01" / "keyframe_a1.png"
    kf.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1280, 704), "white").save(kf)
    s1["stages"]["keyframe"].update(status="done", attempts=[{"n": 1, "file": "shots/s01/keyframe_a1.png"}])
    calls = []
    async def fake_render(pl_, wf, shot, vals, dest, on_prog):
        calls.append((wf.name, dict(vals)))
        if wf.name == "ltx25_control":
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=green:s=128x72:r=24:d=1", "-f", "lavfi", "-i", "sine=f=440:d=1", "-c:a", "aac", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dest)], check=True)
        else:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=24:d=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dest)], check=True)
    monkeypatch.setattr(C, "_render_one", fake_render)
    run(C.generate(pl, s1))
    st = s1["stages"]["video"]
    assert st["status"] == "generated", st["attempts"][-1].get("error")
    assert [c[0] for c in calls] == ["ltx25_i2v", "ltx25_control", "ltx25_control"]                         # one fast guide, then one render per segment
    guide = calls[0][1]
    assert guide["prompt"] == "The gull flies the whole bay in one quick sweep." and guide["duration"] == 10.0 and guide["width"] == 1280 and guide["height"] == 704
    seg1, seg2 = calls[1][1], calls[2][1]
    assert seg1["prompt"] == "It leaves the cliff." and seg2["prompt"] == "It reaches the lighthouse."
    assert seg1["image"].endswith("keyframe_a1.png") and seg2["image"].endswith("video_a1_seg1_last.png")   # segment 2 starts on segment 1's last frame
    assert seg1["control"].endswith("a1_part1.mp4") and seg2["control"].endswith("a1_part2.mp4")
    att = st["attempts"][0]
    assert att["continuity"] == "guided" and att["guide"]["speed"] == 2.0 and len(att["segments"]) == 2 and (p.dir / att["file"]).exists()
    assert s1["guide"]["file"] == att["guide"]["file"]
    st.update(status="retry", attempts=st["attempts"])                                                    # a critic retry reuses the guide: only the two segment renders run again
    calls.clear()
    run(C.generate(pl, s1))
    assert [c[0] for c in calls] == ["ltx25_control", "ltx25_control"]


def test_guided_problems_and_fallback():
    class WL:
        items = {"ltx25_flf": object()}
        def video_for(self, fam): return [WF("ltx25_i2v")]
    app = type("A", (), {"workflows": WL(), "cfg": type("C", (), {"video_family": "ltx25"})()})()
    p = Store(tempfile.mkdtemp()).create("t")
    s = new_shot(1, duration=6.0)
    s["continuity"] = "guided"
    p.data["shots"] = [s]
    t = " ".join(C.problems(app, p, s))
    assert "use single" in t and "not available" in t
    s["duration"] = 25.0
    assert C.render_count(app, p, s) == 4                                                                  # 3 segments + the guide clip
