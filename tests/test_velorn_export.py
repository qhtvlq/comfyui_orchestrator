"""Export to a Velorn project (ffmpeg makes small real clips; no GPU)."""
import asyncio, json, subprocess, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from PIL import Image
from orchestrator import velorn_export as V
from orchestrator.store import Store, new_shot


def run(c): return asyncio.new_event_loop().run_until_complete(c)


def mp4(path, secs, color, audio=True):
    a = ["-f", "lavfi", "-i", f"sine=f=440:d={secs}", "-c:a", "aac", "-shortest"] if audio else []
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s=128x72:r=24:d={secs}", *a, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)


def wav(path, secs):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=f=330:d={secs}", str(path)], check=True)


def make_project():
    st = Store(tempfile.mkdtemp())
    p = st.create("Winged Stag")
    p.data["plan"]["title"] = "The Winged Stag"
    shots = [new_shot(1, title="Forest"), new_shot(2, title="Cliff"), new_shot(3, title="Title card")]
    for s in shots:
        d = p.dir / "shots" / s["id"]
        d.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (128, 72), "white").save(d / "keyframe_a1.png")
        s["stages"]["keyframe"].update(status="done", attempts=[{"n": 1, "file": f"shots/{s['id']}/keyframe_a1.png"}])
    mp4(p.dir / "shots/s01/video_a1.mp4", 4.0, "red")
    mp4(p.dir / "shots/s02/video_a1.mp4", 3.0, "blue", audio=False)
    shots[0]["stages"]["video"].update(status="done", attempts=[{"n": 1, "file": "shots/s01/video_a1.mp4"}])
    shots[1]["stages"]["video"].update(status="done", attempts=[{"n": 1, "file": "shots/s02/video_a1.mp4"}])
    shots[1]["trim"] = [0.5, 2.5]
    shots[2]["kind"] = "image"; shots[2]["duration"] = 2.0
    wav(p.dir / "line1.wav", 1.5); wav(p.dir / "sfx1.wav", 2.0); wav(p.dir / "song.wav", 20.0)
    shots[0]["dialogue"] = [{"line": 1, "file": "line1.wav", "offset": 0.5, "duration": 1.5}]
    shots[1]["sfx"] = "sfx1.wav"
    p.data["shots"] = shots
    p.data["audio"] = {"music": [{"id": "m1", "name": "Theme", "file": "song.wav", "start": 1.0, "end": None, "src_start": 2.0, "gain_db": -3.0, "fade_in": 0.5, "fade_out": 0.8}], "mute": ["sfx"]}
    p.save()
    return p


def app(home):
    return type("A", (), {"cfg": type("C", (), {"final_audio": "clips", "velorn_dir": str(home)})()})()


def test_the_project_has_picture_in_order_sound_on_tracks_and_markers():
    p = make_project()
    home = Path(tempfile.mkdtemp())
    res = run(V.build(app(home), p))
    folder = Path(res["path"])
    assert folder.parent == home and folder.name == "The Winged Stag" and res["shots"] == 3 and (folder / "project.comfystudio").exists()
    d = json.loads((folder / "project.comfystudio").read_text())
    assert d["settings"]["fps"] == 24 and d["settings"]["width"] == p.canvas()[0] and d["currentTimelineId"] == d["timelines"][0]["id"]
    tl = d["timelines"][0]
    assert [(t["id"], t["name"], t["muted"]) for t in tl["tracks"]] == [("video-1", "Video 1", False), ("audio-1", "Dialogue", False), ("audio-2", "Sound effects", True), ("audio-3", "Music", False)]
    pic = [c for c in tl["clips"] if c["trackId"] == "video-1"]
    assert [c["type"] for c in pic] == ["video", "video", "image"] and [c["name"] for c in pic] == ["s01 · Forest", "s02 · Cliff", "s03 · Title card"]
    assert pic[0]["startTime"] == 0 and pic[0]["duration"] == pytest.approx(4.0, abs=0.05)
    assert pic[1]["startTime"] == pytest.approx(pic[0]["duration"], abs=1e-6) and pic[1]["trimStart"] == 0.5 and pic[1]["duration"] == pytest.approx(2.0, abs=0.05) and pic[1]["trimEnd"] == pytest.approx(2.5, abs=0.05)   # trim kept non-destructive
    assert pic[2]["startTime"] == pytest.approx(pic[1]["startTime"] + pic[1]["duration"], abs=1e-6) and pic[2]["duration"] == 2.0
    assert tl["duration"] == pytest.approx(8.0, abs=0.1)
    dlg = [c for c in tl["clips"] if c["trackId"] == "audio-1"]
    assert len(dlg) == 1 and dlg[0]["startTime"] == pytest.approx(0.5) and dlg[0]["duration"] == 1.5 and dlg[0]["gainDb"] == 0.0 and dlg[0]["type"] == "audio"
    sfx = [c for c in tl["clips"] if c["trackId"] == "audio-2"]
    assert sfx[0]["startTime"] == pytest.approx(pic[1]["startTime"]) and sfx[0]["gainDb"] == -9.0
    mus = [c for c in tl["clips"] if c["trackId"] == "audio-3"]
    assert mus[0]["startTime"] == 1.0 and mus[0]["trimStart"] == 2.0 and mus[0]["gainDb"] == -15.0 and mus[0]["fadeIn"] == 0.5 and mus[0]["duration"] == pytest.approx(7.0, abs=0.1)     # -12 mix gain + -3 placement gain
    assert [m["label"] for m in tl["markers"]] == ["s01 · Forest", "s02 · Cliff", "s03 · Title card"] and tl["markerCounter"] == 4 and tl["clipCounter"] == len(tl["clips"]) + 1
    # no picture clip carries its own sound: the app's mix is what plays
    assert not any(c.get("linkGroupId") for c in tl["clips"])


def test_assets_are_copied_and_described_the_way_velorn_reads_them():
    p = make_project()
    folder = Path(run(V.build(app(tempfile.mkdtemp()), p))["path"])
    d = json.loads((folder / "project.comfystudio").read_text())
    ids = {a["id"] for a in d["assets"]}
    assert all(c["assetId"] in ids for c in d["timelines"][0]["clips"])
    for a in d["assets"]:
        assert Path(a["absolutePath"]).exists() and a["path"].startswith("assets/") and (folder / a["path"]).exists() and a["isImported"] and a["size"] > 0
        assert {"id", "name", "type", "path", "absolutePath", "mimeType", "duration", "width", "height", "fps"} <= set(a)
    vid = next(a for a in d["assets"] if a["type"] == "video" and a["name"].startswith("s01"))
    assert vid["hasAudio"] and vid["fps"] == 24 and vid["width"] == 128 and vid["videoCodec"] == "h264" and vid["audioCodec"] == "aac" and vid["path"].startswith("assets/video/")
    assert next(a for a in d["assets"] if a["type"] == "image")["path"].startswith("assets/images/") and next(a for a in d["assets"] if a["type"] == "audio")["path"].startswith("assets/audio/")
    assert not next(a for a in d["assets"] if a["type"] == "video" and a["name"].startswith("s02"))["hasAudio"]
    for sub in ("autosave", "cache", "renders", "thumbnails"):
        assert (folder / sub).is_dir()


def test_it_never_writes_into_an_existing_project_and_can_add_the_models_own_audio():
    p = make_project()
    home = Path(tempfile.mkdtemp())
    r1 = run(V.build(app(home), p))
    r2 = run(V.build(app(home), p, model_audio=True))
    assert Path(r1["path"]).name == "The Winged Stag" and Path(r2["path"]).name == "The Winged Stag (2)"
    d = json.loads((Path(r2["path"]) / "project.comfystudio").read_text())
    tl = d["timelines"][0]
    assert tl["tracks"][-1]["name"] == "Video model audio"
    linked = [c for c in tl["clips"] if c.get("linkGroupId")]
    assert len(linked) == 2 and {c["type"] for c in linked} == {"video", "audio"} and len({c["linkGroupId"] for c in linked}) == 1       # only s01 has audio: a video clip + its audio clip, linked
    assert (Path(r1["path"]) / "project.comfystudio").exists()


def test_an_empty_project_is_refused_and_missing_files_are_reported():
    st = Store(tempfile.mkdtemp())
    p = st.create("x")
    with pytest.raises(ValueError, match="nothing to export"):
        run(V.build(app(tempfile.mkdtemp()), p))
    q = make_project()
    (q.dir / "line1.wav").unlink()
    r = run(V.build(app(tempfile.mkdtemp()), q))
    assert any("missing its audio file" in n for n in r["notes"])
