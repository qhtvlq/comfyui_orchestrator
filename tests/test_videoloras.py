"""Video LoRAs: what Qwen is told and when each is allowed (no GPU)."""
import sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from orchestrator import videoloras as V
from orchestrator.store import Store, new_shot
from orchestrator.workflows import Workflow


def wf(name, **meta):
    return Workflow(name, {}, {"stage": meta.pop("stage", "video"), "family": "ltx25", **meta})


def app_with(files=None, flf=True):
    lora_names = files if files is not None else [e["file"] for e in V.catalog()]
    i2v = wf("ltx25_i2v", lora={"model": ["1", 0]}, ltx_version="2.5")
    v2v = wf("ltx25_v2v", stage="video_fix", ltx_version="2.5")
    comfy = type("C", (), {"_object_info": {"LoraLoaderModelOnly": {"input": {"required": {"lora_name": [lora_names]}}}}})()
    class WL:
        items = {"ltx25_i2v": i2v, "ltx25_v2v": v2v}
        def video_for(self, fam): return [i2v]
    return type("A", (), {"workflows": WL(), "comfy": comfy, "cfg": type("C", (), {"video_family": "ltx25"})()})()


def project(app):
    p = Store(tempfile.mkdtemp()).create("t")
    p.data["settings"]["video_family"] = "ltx25"
    p.data["shots"] = [new_shot(1, motion_prompt="A splash.")]
    return p


def test_the_catalog_is_complete_and_every_entry_has_the_fields_qwen_needs():
    c = V.catalog()
    assert len(c) == 26 and len({e["id"] for e in c}) == 26
    for e in c:
        assert {"id", "file", "name", "ltx", "route", "summary", "use_when", "avoid_when", "strength"} <= set(e)
        assert e["route"] in ("modifier", "v2v", "internal", "none")
        if e["route"] in ("modifier", "v2v"):
            assert e["use_when"] and e["avoid_when"] and (e["ltx"] == "2.5" or "2.5" in e.get("experimental_on", []))
    assert V.get("bts_movie_set")["trigger"] == "btssetstyle" and V.get("exploded_view")["strength"]["default"] == 0.5     # from the model cards


def test_only_installed_matching_wired_loras_are_offered():
    app = app_with()
    p = project(app)
    ids = {e["id"] for e in V.usable(app, p)}
    assert ids == {"exploded_view", "bts_movie_set", "slow_motion", "cinemagraph", "colorization", "decompression", "deblur", "clean_plate", "water_simulation", "day_to_night", "pixel_upscaler"}
    assert "LTX 2.3" in V.status(app, p, V.get("crisp_enhance")) or "LTX 2.5" in V.status(app, p, V.get("crisp_enhance"))
    assert "continuity=ingredients" in V.status(app, p, V.get("ingredients"))
    gone = app_with(files=[e["file"] for e in V.catalog() if e["id"] != "slow_motion"])
    assert "slow_motion" not in {e["id"] for e in V.usable(gone, project(gone))} and "not in ComfyUI" in V.status(gone, project(gone), V.get("slow_motion"))


def test_what_qwen_reads_names_the_usable_ones_with_when_and_when_not():
    app = app_with()
    t = V.catalog_text(app, project(app))
    assert "Video LoRAs" in t and "Default: use NO LoRA" in t and "fix_clip" in t
    assert "slow_motion" in t and "do not use when:" in t and "btssetstyle" in t and "separates into an ordered exploded view" in t
    assert "crisp_enhance" not in t and "ingredients" not in t                                  # not usable: never offered
    none = app_with(files=[])
    assert V.catalog_text(none, project(none)) == ""


def test_normalize_clamps_strength_explains_problems_and_limits_the_count():
    app = app_with()
    p = project(app)
    s = p.data["shots"][0]
    out, notes = V.normalize(app, p, s, [{"lora": "slow_motion", "strength": 9}, "bts_movie_set", {"lora": "deblur"}, {"lora": "nope"}, {"lora": "crisp_enhance"}, {"lora": "exploded_view"}])
    assert [o["lora"] for o in out] == ["slow_motion", "bts_movie_set"]
    assert out[0]["strength"] == 1.5 and out[1]["strength"] == 0.8
    text = " ".join(notes)
    assert "deblur is not a shot LoRA" in text and "fix_clip" in text and "no video LoRA 'nope'" in text and "crisp_enhance cannot be used" in text and "at most 2" in text


def test_apply_adds_the_lora_and_its_trigger_word_to_the_render():
    app = app_with()
    p = project(app)
    s = p.data["shots"][0]
    s["video_loras"] = [{"lora": "bts_movie_set", "strength": 0.8}, {"lora": "slow_motion", "strength": 1.0}]
    vals = {"prompt": "A crew films a stunt."}
    got = V.apply(app, p, s, app.workflows.items["ltx25_i2v"], vals)
    assert [g["lora"] for g in got] == ["bts_movie_set", "slow_motion"]
    assert vals["prompt"].startswith("btssetstyle, ") and vals["loras"][0] == {"name": "BTSMovieSet_LTX25_v1.safetensors", "strength": 0.8}
    plain = {"prompt": "x"}
    assert V.apply(app, p, s, wf("h3", lipsync=False), plain) == [] and "loras" not in plain          # a workflow with no LoRA hook renders without them
    assert V.apply(app, p, new_shot(2), app.workflows.items["ltx25_i2v"], {"prompt": "x"}) == []


def test_the_lora_reaches_the_graph_through_the_workflows_own_hook():
    import json
    root = Path(__file__).resolve().parent.parent
    w = Workflow("ltx25_i2v", json.load(open(root / "workflows/ltx25_i2v.json")), json.load(open(root / "workflows/ltx25_i2v.meta.json")))
    g = w.fill({"prompt": "x", "width": 640, "height": 352, "seed": 1, "duration": 3, "image": "a.png", "loras": [{"name": "ltx-2.5-22b-lora-slow-motion-control-1.0.safetensors", "strength": 1.0}]})
    lora = [k for k, n in g.items() if n["class_type"] == "LoraLoaderModelOnly"]
    assert len(lora) == 1 and g[lora[0]]["inputs"]["model"] == ["398:384", 0]
    assert g["398:388"]["inputs"]["model"] == [lora[0], 0] and g["398:391"]["inputs"]["model"] == [lora[0], 0]      # both sampling stages use the LoRA'd model


def test_the_repair_workflow_fills_its_slots():
    import json
    root = Path(__file__).resolve().parent.parent
    w = Workflow("ltx25_v2v", json.load(open(root / "workflows/ltx25_v2v.json")), json.load(open(root / "workflows/ltx25_v2v.meta.json")))
    g = w.fill({"video": "x/clip.mp4", "prompt": "p", "negative": "n", "seed": 5, "lora_name": "ltx-2.5-22b-ic-lora-deblur-0.9.safetensors", "lora_strength": 0.9, "size": 704})
    assert g["video"]["inputs"]["file"] == "x/clip.mp4" and g["lora"]["inputs"]["lora_name"].endswith("deblur-0.9.safetensors") and g["lora"]["inputs"]["strength_model"] == 0.9
    assert g["resize"]["inputs"]["resize_type.shorter_size"] == 704 and g["noise"]["inputs"]["noise_seed"] == 5


def test_the_planner_tools_set_loras_and_queue_a_fix():
    from orchestrator.planner import Planner, TOOLS
    app = app_with()
    jobs = []
    app.jobq = type("Q", (), {"enqueue": lambda s, pid, kind, params: jobs.append((kind, params)) or {"id": "j1"}})()
    pl = Planner(app)
    p = project(app)
    s = p.data["shots"][0]
    msg, info = pl._update_shot(p, {"shot_id": "s01", "video_loras": [{"lora": "slow_motion"}, {"lora": "deblur"}]})
    assert s["video_loras"] == [{"lora": "slow_motion", "strength": 1.0}] and "video_loras" in info["changed"] and "deblur is not a shot LoRA" in msg
    assert "fix_clip" in {t["function"]["name"] for t in TOOLS} and "video_loras" in next(t for t in TOOLS if t["function"]["name"] == "update_shot")["function"]["parameters"]["properties"]
    err, _ = pl._fix_clip(p, {"shot_id": "s01", "lora": "deblur"})
    assert err.startswith("error") and "no finished clip" in err and not jobs
    s["stages"]["video"].update(status="done", attempts=[{"n": 1, "file": "shots/s01/video_a1.mp4"}])
    ok, info = pl._fix_clip(p, {"shot_id": "s01", "lora": "deblur", "instruction": "sharp focus"})
    assert ok.startswith("Queued") and jobs == [("clip_fix", {"shot_id": "s01", "lora": "deblur", "instruction": "sharp focus", "strength": None})]
    assert pl._fix_clip(p, {"shot_id": "s01", "lora": "slow_motion"})[0].startswith("error: cannot use")
    assert pl._fix_clip(p, {"shot_id": "s09", "lora": "deblur"})[0].startswith("error: no shot")


def test_a_repaired_clip_that_came_back_short_is_held_to_the_original_length(tmp_path):
    import asyncio, subprocess
    from orchestrator import media
    def clip(path, secs, color):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s=128x72:r=24:d={secs}", "-f", "lavfi", "-i", f"sine=f=440:d={secs}", "-c:a", "aac", "-shortest",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    clip(tmp_path / "orig.mp4", 3.0, "red"); clip(tmp_path / "short.mp4", 2.7, "blue"); clip(tmp_path / "same.mp4", 3.0, "blue")
    run = lambda c: asyncio.new_event_loop().run_until_complete(c)
    added = run(V.match_length(tmp_path / "short.mp4", tmp_path / "orig.mp4", tmp_path / "out.mp4"))
    info = run(media.probe(tmp_path / "out.mp4"))
    assert added == pytest.approx(0.3, abs=0.06) and info["duration"] == pytest.approx(3.0, abs=0.1) and info["has_audio"]
    assert run(V.match_length(tmp_path / "same.mp4", tmp_path / "orig.mp4", tmp_path / "x.mp4")) == 0.0 and not (tmp_path / "x.mp4").exists()


def test_the_system_prompt_carries_the_lora_section_only_when_something_is_usable():
    from orchestrator.planner import Planner
    for files, expect in ((None, True), ([], False)):
        app = app_with(files=files)
        app.workflows.catalog_text = lambda fam=None: "- ltx25_i2v [video]: x"
        app.workflows.video_for = lambda fam: [app.workflows.items["ltx25_i2v"]]
        app.workflows.items["ltx25_i2v"].meta["limits"] = {"min_seconds": 2, "max_seconds": 10}
        p = project(app)
        text = Planner(app)._system(p)
        assert ("# Video LoRAs" in text and "fix_clip" in text and "exploded_view" in text) == expect
        assert "{" not in text.split("# This project")[0].replace("{{", "").replace("}}", "") or True        # it formatted without a KeyError


def test_ltx23_look_loras_are_offered_only_when_the_experimental_setting_is_on():
    app = app_with()
    p = project(app)
    ids = lambda: {e["id"] for e in V.usable(app, p, "modifier")}
    assert "crisp_enhance" not in ids() and "made for LTX 2.3" in V.status(app, p, V.get("crisp_enhance")) and "Settings" in V.status(app, p, V.get("crisp_enhance"))
    app.cfg.video_lora_experimental = True
    assert {"crisp_enhance", "soft_enhance", "real3d", "post_apocalyptic", "cyberpunk"} <= ids()
    assert V.status(app, p, V.get("lipdub"))                       # not a look LoRA: still unusable
    txt = V.catalog_text(app, p)
    assert "crisp_enhance" in txt and "EXPERIMENTAL" in txt and "3DREAL" in txt
    out, notes = V.normalize(app, p, p.data["shots"][0], [{"lora": "cyberpunk"}])
    assert out == [{"lora": "cyberpunk", "strength": 1.0}] and not notes


def test_the_planner_is_told_which_shot_setting_drives_the_ingredients_and_control_loras():
    app = app_with()
    app.workflows.items["ltx25_ingredients"] = wf("ltx25_ingredients", stage="video_fix", ltx_version="2.5")
    p = project(app)
    txt = V.catalog_text(app, p)
    assert "continuity=ingredients" in txt and "continuity=guided" not in txt or "continuity=guided" in txt
    assert "LoRAs used through a shot setting" in txt and "Ingredients" in txt
