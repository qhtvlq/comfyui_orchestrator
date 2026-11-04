"""Choreographed motion: the plan maths (no GPU), the clip stage with fake renders, and one real Blender smoke test (skipped when Blender is not installed)."""
import asyncio, json, subprocess, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import numpy as np
import pytest
from PIL import Image, ImageDraw
from orchestrator import choreo as CH, continuity as C, media, motiongfx as M
from orchestrator.store import Store, new_shot


def run(c): return asyncio.new_event_loop().run_until_complete(c)


def clip(path, secs=1.0):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c=red:s=128x72:r=24:d={secs}", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)


def scene(path, w=640, h=360):
    """A person-shaped figure on a two-tone background (sky above a horizon, sand below)."""
    im = Image.new("RGB", (w, h), (200, 210, 230))
    d = ImageDraw.Draw(im)
    d.rectangle([0, int(h * 0.45), w, h], fill=(190, 160, 120))
    d.ellipse([w * 0.45, h * 0.12, w * 0.5, h * 0.22], fill=(210, 160, 130))                 # head
    d.rectangle([w * 0.44, h * 0.22, w * 0.51, h * 0.62], fill=(70, 70, 80))                  # coat
    d.rectangle([w * 0.445, h * 0.62, w * 0.505, h * 0.88], fill=(20, 20, 25))                # legs
    im.save(path)
    return path


PLAN = {"summary": "He walks right.", "horizon_y": 0.45, "subjects": [{"label": "man", "kind": "person", "height_m": 1.75, "pace": "walk", "bbox": [0.43, 0.1, 0.52, 0.9],
                                                                          "track": [{"t": 0, "x": 0, "y": 0, "scale": 1, "rotate": 0}, {"t": 1, "x": 0.3, "y": 0, "scale": 1, "rotate": 0}]}],
        "camera": [{"t": 0, "zoom": 1, "pan_x": 0, "pan_y": 0}, {"t": 1, "zoom": 1.1, "pan_x": 0, "pan_y": 0}]}


# ------------------------------------------------------------------ the plan
def test_a_plan_is_completed_and_kept_inside_the_picture_even_after_the_zoom():
    raw = {"summary": "s", "subjects": [{"label": "man", "bbox_1000": [325, 65, 455, 965], "track": [{"t": 0.5, "x": 0.3}, {"t": 1, "x": 0.9}]}],
           "camera": [{"t": 0, "zoom": 1}, {"t": 1, "zoom": 1.15}]}
    plan = M.normalize_plan(raw)
    sub = plan["subjects"][0]
    assert sub["kind"] == "person" and sub["height_m"] == 1.75 and sub["pace"] == "auto"           # defaults for what Qwen left out
    assert sub["track"][0]["t"] == 0 and sub["track"][-1]["t"] == 1                                   # anchored at both ends
    x1 = sub["bbox"][2] + sub["track"][-1]["x"]
    assert 0.5 + (x1 - 0.5) * 1.15 <= 0.951                                                           # still in frame at the end of the push-in
    assert plan["horizon_y"] == 0.45


def test_a_plan_with_no_usable_subject_is_refused():
    with pytest.raises(ValueError):
        M.normalize_plan({"subjects": [{"label": "x", "bbox": [0.5, 0.5, 0.5, 0.5], "track": []}], "camera": []})


def test_the_palette_comes_from_the_subjects_own_colours(tmp_path):
    img = M.fit_cover(__import__("cv2").imread(str(scene(tmp_path / "k.png"))), 640, 360)
    bb = PLAN["subjects"][0]["bbox"]
    pal = M.analyze_person(img, M.cutout(img, bb), bb)
    coat = np.array(pal["coat"])
    assert coat[2] > coat[0] and coat.max() < 0.5                                                      # a dark bluish-grey coat, not the sand or the sky
    assert np.array(pal["legs"]).max() < 0.2


def test_the_flat_2d_styles_still_render_the_right_number_of_frames(tmp_path):
    k = scene(tmp_path / "k.png")
    plan = M.normalize_plan(PLAN)
    for style in ("plate", "silhouette"):
        fr = M.render_frames(k, plan, style, 320, 192, 9)
        assert len(fr) == 9 and fr[0].shape == (192, 320, 3)
    fr = M.render_frames(k, plan, "silhouette", 320, 192, 9)
    assert not np.array_equal(fr[0], fr[-1])                                                           # the subject moved


# ------------------------------------------------------------------ the engines
def test_engine_defaults_and_frame_grids():
    app = type("A", (), {"cfg": type("C", (), {"choreo_engine": "ltx"})()})()
    s = new_shot(1)
    assert CH.engine(app, s) == "ltx"
    s["motion_engine"] = "h3"
    assert CH.engine(app, s) == "h3"
    s["motion_engine"] = "nonsense"
    assert CH.engine(app, s) == "ltx"
    assert CH.frames_for("ltx", 5) % 8 == 1                              # LTX works in 8n+1 frames
    assert (CH.frames_for("h3", 5) - 5) % 17 == 0 and CH.frames_for("h3", 5) >= 120   # MiniMax H3: 17k+5 at 24 fps
    assert "<Picture 1>" in CH.prompt_for("h3", "He walks.") and "<Video 1>" in CH.prompt_for("h3", "He walks.")
    assert "<Picture" not in CH.prompt_for("ltx", "He walks.")


class WF:
    def __init__(self, name, lo=2, hi=10, ok=True):
        self.name, self.problems, self.lipsync = name, ([] if ok else ["missing"]), False
        self.meta = {"limits": {"min_seconds": lo, "max_seconds": hi}, "params": {"negative": []}, "negative_base": "ugly"}
        self.limits = self.meta["limits"]


def fake_app(engine="ltx", h3=True):
    ltx, h3w = WF("ltx25_control"), WF("h3_motion_ref", 3, 15, ok=h3)
    class WLib:
        items = {"ltx25_control": ltx, "h3_motion_ref": h3w}
        def video_for(self, fam): return [ltx]
    class VRam:
        calls = []
        async def to_planner(s, why=""): s.calls.append("planner")
        async def to_comfy(s, with_runner=False): s.calls.append("comfy")
    return type("A", (), {"workflows": WLib(), "vram": VRam(), "ollama": None, "cfg": type("C", (), {"video_family": "ltx25", "choreo_engine": engine, "planner_model": "q", "planner_ctx": 16384})()})()


def test_problems_name_what_is_missing(monkeypatch):
    app = fake_app("h3", h3=False)
    p = Store(tempfile.mkdtemp()).create("t")
    s = new_shot(1, duration=20.0, motion_prompt="")
    s["continuity"] = "choreographed"
    msgs = " | ".join(CH.problems(app, p, s))
    assert "h3_motion_ref" in msgs and "use motion_engine=ltx" in msgs and "longer than one" in msgs and "motion_prompt" in msgs
    assert not CH.problems(fake_app("ltx"), p, {**s, "duration": 5.0, "motion_prompt": "He walks."})
    assert C.mode(s) == "choreographed" and C.problems(app, p, s)       # routed through continuity


def shot_with_keyframe(tmp, **kw):
    st = Store(tmp)
    p = st.create("t")
    s = new_shot(1, duration=5.0, motion_prompt="The man walks left to right.")
    s.update(continuity="choreographed", **kw)
    p.data["shots"] = [s]
    kf = p.dir / "shots" / "s01" / "keyframe_a1.png"
    kf.parent.mkdir(parents=True, exist_ok=True)
    scene(kf)
    s["stages"]["keyframe"].update(status="done", attempts=[{"n": 1, "file": "shots/s01/keyframe_a1.png"}])
    return p, s


def pipeline(app, p):
    class PL:
        def __init__(s): s.p, s.app = p, app
        def log(s, *a, **k): pass
        def emit(s, *a, **k): pass
        def set_status(s, shot, stage, status): shot["stages"][stage]["status"] = status
        def _look_negative(s): return "blurry"
        async def _upload(s, path): return str(path)
    return PL()


@pytest.mark.parametrize("eng", ["ltx", "h3"])
def test_the_clip_is_planned_drawn_and_repainted_and_the_plan_is_reused_on_retry(monkeypatch, eng):
    tmp = tempfile.mkdtemp()
    app = fake_app(eng)
    p, s = shot_with_keyframe(tmp)
    pl = pipeline(app, p)
    plans, draws, renders = [], [], []

    async def fake_plan(ollama, model, kf, brief, secs, num_ctx=16384):
        plans.append((brief, secs))
        return M.normalize_plan(PLAN)

    def fake_style(keyframe, plan, style, out, w, h, fps, n, secs):
        draws.append((style, w, h, fps, n))
        clip(out, 1.0)
        return []

    async def fake_render(pl_, wf, shot, vals, dest, on_prog):
        renders.append((wf.name, dict(vals)))
        clip(dest, 1.0)
    monkeypatch.setattr(M, "plan_motion", fake_plan)
    monkeypatch.setattr(M, "render_style", fake_style)
    monkeypatch.setattr(C, "_render_one", fake_render)
    run(C.generate(pl, s))
    st = s["stages"]["video"]
    assert st["status"] == "generated" and app.vram.calls == ["planner", "comfy"]                          # Qwen planned, then the GPU went back to ComfyUI
    assert plans == [("The man walks left to right.", 5.0)]
    style, w, h, fps, n = draws[0]
    assert style == "blender_detailed" and fps == 24 and n == CH.frames_for(eng, 5.0)
    wf_name, vals = renders[0]
    assert wf_name == CH.WORKFLOWS[eng] and vals["control"].endswith(".mp4") and vals["image"].endswith("keyframe_a1.png")
    assert ("<Video 1>" in vals["prompt"]) == (eng == "h3") and ("duration" in vals) == (eng == "h3")
    att = st["attempts"][0]
    assert att["continuity"] == "choreographed" and att["engine"] == eng and att["choreo"]["summary"] == "He walks right." and (p.dir / att["choreo"]["control"]).exists()
    # a retry only re-renders the clip: the plan and the animatic are kept
    st["status"] = "pending"
    run(C.generate(pl, s))
    assert len(plans) == 1 and len(draws) == 1 and len(renders) == 2 and len(st["attempts"]) == 2
    # a changed motion prompt plans again
    s["motion_prompt"] = "He runs."
    run(C.generate(pl, s))
    assert len(plans) == 2 and len(draws) == 2


def test_an_unavailable_engine_falls_back_to_the_other_and_says_so(monkeypatch):
    tmp = tempfile.mkdtemp()
    app = fake_app("h3", h3=False)
    p, s = shot_with_keyframe(tmp)
    pl = pipeline(app, p)
    async def fake_plan(*a, **k): return M.normalize_plan(PLAN)
    async def fake_render(pl_, wf, shot, vals, dest, on_prog): clip(dest, 1.0)
    monkeypatch.setattr(M, "plan_motion", fake_plan)
    monkeypatch.setattr(M, "render_style", lambda keyframe, plan, style, out, *a: (clip(out, 1.0), [])[1])
    monkeypatch.setattr(C, "_render_one", fake_render)
    run(C.generate(pl, s))
    att = s["stages"]["video"]["attempts"][0]
    assert att["engine"] == "ltx" and att["workflow"] == "ltx25_control" and "LTX 2.5" in att["notes"][0]


# ------------------------------------------------------------------ the real Blender scene
@pytest.mark.skipif(not CH.blender_ok(), reason="Blender is not installed")
def test_blender_draws_the_animatic_with_the_subject_walking_over_the_real_background(tmp_path):
    k = scene(tmp_path / "k.png")
    plan = M.normalize_plan(PLAN)
    out = tmp_path / "c.mp4"
    frames = M.render_style(k, plan, "blender_detailed", out, 320, 192, 24, 9, 1.0)
    assert out.exists() and len(frames) == 9 and frames[0].shape == (192, 320, 3)
    assert (tmp_path / "c_palette.json").exists()
    diff = np.abs(frames[0].astype(int) - frames[-1].astype(int)).mean()
    assert diff > 1.0                                                                                    # the figure (and the camera) moved
    assert abs(float(frames[0][5, 5].mean()) - float(frames[-1][5, 5].mean())) < 40                      # the sky corner is still the picture's own background
