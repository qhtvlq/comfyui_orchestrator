"""Timeline + mix with real ffmpeg on synthetic media (no GPU, no models)."""
import asyncio, subprocess, sys, tempfile, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import numpy as np
import pytest
import soundfile as sf
from PIL import Image
from orchestrator import mix, timeline as tlm, media
from orchestrator.store import Store, new_shot

pytestmark = pytest.mark.skipif(not media.have_ffmpeg(), reason="ffmpeg not installed")


def run(c): return asyncio.new_event_loop().run_until_complete(c)


def ff(*a):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *a], check=True)


def tone(path, hz, secs, vol=0.4):
    ff("-f", "lavfi", "-i", f"sine=frequency={hz}:duration={secs}:sample_rate=48000", "-af", f"volume={vol}", "-ac", "2", str(path))


def energy(wav, hz, t0, t1):
    """Spectral energy near `hz` in [t0, t1) seconds of a wav."""
    x, sr = sf.read(wav)
    x = x.mean(axis=1) if x.ndim > 1 else x
    seg = x[int(t0 * sr):int(t1 * sr)] * np.hanning(int(t1 * sr) - int(t0 * sr))
    spec = np.abs(np.fft.rfft(seg)) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / sr)
    return float(spec[(f > hz - 15) & (f < hz + 15)].sum())


def db(a, b): return 10 * np.log10(max(a, 1e-12) / max(b, 1e-12))


@pytest.fixture
def proj():
    st = Store(tempfile.mkdtemp())
    p = st.create("mix")
    d = p.dir
    (d / "shots" / "s01").mkdir(parents=True); (d / "shots" / "s02").mkdir(parents=True); (d / "audio").mkdir()
    ff("-f", "lavfi", "-i", "testsrc=duration=4:size=320x180:rate=24", "-f", "lavfi", "-i", "sine=frequency=1000:duration=4", "-shortest", "-pix_fmt", "yuv420p", str(d / "shots/s01/clip.mp4"))
    Image.new("RGB", (320, 180), (30, 90, 160)).save(d / "shots/s02/kf.png")
    s1, s2 = new_shot(1, kind="video", duration=4.0), new_shot(2, kind="image", duration=3.0)
    for s, rel, stg in ((s1, "shots/s01/clip.mp4", "video"), (s2, "shots/s02/kf.png", "keyframe")):
        s["stages"][stg]["attempts"].append({"n": 1, "file": rel}); s["stages"][stg]["status"] = "done"; s["stages"][stg]["selected"] = 0
    s1["stages"]["keyframe"]["status"] = "done"
    p.data["shots"] = [s1, s2]
    tone(d / "audio/line1.wav", 440, 1.5)
    tone(d / "audio/music.wav", 220, 9.0, 0.5)
    s1["dialogue"] = [{"line": 1, "file": "audio/line1.wav", "offset": 0.5, "duration": 1.5}]
    tlm.audio_state(p)["music"].append({"id": "m1", "name": "theme", "file": "audio/music.wav", "start": 0.0, "end": None, "src_start": 0, "gain_db": -12})
    return p


def test_preview_is_built_from_the_timeline_and_passes_its_checks(proj):
    rep = run(mix.render(proj))
    assert rep["ok"], [c for c in rep["checks"] if not c["ok"]]
    info = run(media.probe(proj.dir / "output/preview.mp4"))
    assert info["has_audio"] and abs(info["duration"] - 7.0) < 0.2 and abs(rep["length"] - 7.0) < 0.2
    import json
    tl = json.loads((proj.dir / "timeline.json").read_text())
    assert [s["id"] for s in tl["shots"]] == ["s01", "s02"] and tl["shots"][1]["start"] == pytest.approx(4.0, abs=0.1) and tl["shots"][0]["dialogue"][0]["offset"] == 0.5
    assert rep["loudness"]["output_i"] == pytest.approx(-14.0, abs=1.0) and rep["loudness"]["output_tp"] <= -0.1          # loudness normalised, no clipping
    mixwav = proj.dir / "output/stems/mix.wav"
    assert energy(mixwav, 1000, 0, 3.5) < energy(mixwav, 440, 0.6, 1.9) * 1e-3                                           # the video model's own 1 kHz audio is not in the mix


def test_music_ducks_under_dialogue_and_recovers(proj):
    run(mix.render(proj))
    w = proj.dir / "output/stems/mix.wav"
    during = energy(w, 220, 0.8, 1.8)         # dialogue plays 0.5-2.0 s
    after = energy(w, 220, 3.0, 4.0)          # no dialogue
    assert db(after, during) > 6              # music is at least 6 dB lower while someone speaks
    assert energy(w, 440, 0.8, 1.8) > energy(w, 440, 3.0, 4.0) * 100


def test_mute_solo_and_gain_only_rerun_the_final_mix(proj):
    run(mix.render(proj))
    stems = {t: (proj.dir / f"output/stems/{t}.wav").stat().st_mtime_ns for t in ("dialogue", "music")}
    a = tlm.audio_state(proj)
    a["mute"] = ["music"]
    run(mix.render(proj))
    w = proj.dir / "output/stems/mix.wav"
    assert energy(w, 220, 3.0, 4.0) < 1e-6 * max(1.0, energy(w, 440, 0.8, 1.8))                                          # music muted
    a["mute"], a["solo"] = [], "music"
    run(mix.render(proj))
    assert energy(w, 440, 0.8, 1.8) < energy(w, 220, 0.8, 1.8) * 1e-3                                                      # solo: only the music
    a["solo"] = None
    a["gains_db"]["music"] = -24.0
    rep = run(mix.render(proj))
    assert rep["ok"]
    assert {t: (proj.dir / f"output/stems/{t}.wav").stat().st_mtime_ns for t in ("dialogue", "music")} == stems         # the stems were NOT re-rendered
    assert db(energy(w, 220, 3.0, 4.0), energy(w, 220, 3.0, 4.0) / 10) > 0                                                  # sanity for the helper


def test_changing_one_dialogue_line_rerenders_only_the_dialogue_stem(proj):
    run(mix.render(proj))
    m0 = (proj.dir / "output/stems/music.wav").stat().st_mtime_ns
    d0 = (proj.dir / "output/stems/dialogue.wav").stat().st_mtime_ns
    time.sleep(1.1)
    tone(proj.dir / "audio/line1.wav", 660, 1.5)
    run(mix.render(proj))
    assert (proj.dir / "output/stems/music.wav").stat().st_mtime_ns == m0 and (proj.dir / "output/stems/dialogue.wav").stat().st_mtime_ns != d0


def test_a_project_with_no_audio_still_assembles_silent(proj):
    proj.data["shots"][0]["dialogue"] = []
    tlm.audio_state(proj)["music"] = []
    rep = run(mix.render(proj))
    assert rep["ok"] and run(media.probe(proj.dir / "output/preview.mp4"))["has_audio"] and rep["stems"] == {}


def test_trim_shortens_the_assembled_shot_only(proj):
    proj.data["shots"][0]["trim"] = [1.0, 3.0]
    rep = run(mix.render(proj))
    assert abs(rep["length"] - 5.0) < 0.25 and proj.abs("shots/s01/clip.mp4").exists()


def test_timeline_checks_catch_overflowing_and_overlapping_dialogue(proj):
    s = proj.data["shots"][0]
    s["dialogue"] = [{"line": 1, "file": "audio/line1.wav", "offset": 3.5, "duration": 1.5}, {"line": 2, "file": "audio/line1.wav", "offset": 3.0, "duration": 1.0}]
    tl = tlm.build_timeline(proj, {"s01": 4.0, "s02": 3.0})
    res = {c["check"]: c for c in tlm.check_timeline(proj, tl, lambda rel: True)}
    assert not res["dialogue_inside_shot"]["ok"] and "line 1" in res["dialogue_inside_shot"]["detail"] and not res["dialogue_no_overlap"]["ok"]
    s["dialogue"][1]["overlap_ok"] = True
    tl = tlm.build_timeline(proj, {"s01": 4.0, "s02": 3.0})
    assert {c["check"]: c for c in tlm.check_timeline(proj, tl, lambda rel: True)}["dialogue_no_overlap"]["ok"]


def test_filter_scripts_are_what_the_spec_asks_for():
    fs = mix.final_script({"dialogue": 0, "sfx": 1, "music": 2}, {"dialogue": 0, "sfx": -9, "music": -12}, {"threshold": 0.03, "ratio": 8, "attack_ms": 20, "release_ms": 350}, ["dialogue", "sfx", "music"])
    assert "sidechaincompress" in fs and "alimiter" in fs and "volume=-12dB" in fs and "amix=inputs=3:normalize=0" in fs
    assert "sidechaincompress" not in mix.final_script({"music": 0}, {"music": -12}, {"threshold": 0.03, "ratio": 8, "attack_ms": 20, "release_ms": 350}, ["music"])      # nothing to duck under
    assert tlm.enabled_tracks({"mute": ["sfx"], "solo": None}) == ["dialogue", "music"] and tlm.enabled_tracks({"mute": [], "solo": "sfx"}) == ["sfx"]
    assert "measured_I" in mix.norm_filter(-14, {"input_i": -20, "input_tp": -3, "input_lra": 5, "input_thresh": -30, "target_offset": 0.1})


def test_keep_model_audio_is_opt_in(proj):
    tlm.audio_state(proj)["music"] = []
    proj.data["shots"][0]["dialogue"] = []
    run(mix.render(proj))
    w = proj.dir / "output/stems/mix.wav"
    assert not (proj.dir / "output/stems/sfx.wav").exists()                                      # default: the video model's own audio is muted
    tlm.audio_state(proj)["keep_model_audio"] = True
    run(mix.render(proj))
    assert (proj.dir / "output/stems/sfx.wav").exists() and energy(w, 1000, 0.5, 3.5) > 1e3     # the user chose to keep it: the clip's 1 kHz sound is heard


def test_music_analysis_finds_loud_and_quiet_sections_and_collisions(tmp_path):
    from orchestrator import audio_tools
    x = np.concatenate([0.05 * np.sin(2 * np.pi * 220 * np.arange(48000 * 3) / 48000), 0.5 * np.sin(2 * np.pi * 220 * np.arange(48000 * 3) / 48000)])
    sf.write(tmp_path / "m.wav", x, 48000)
    an = audio_tools.analyze_file(tmp_path / "m.wav")
    assert an["length_s"] == pytest.approx(6.0, abs=0.1) and [s["level"] for s in an["sections"]] == ["quiet", "loud"]
    spans = audio_tools.loud_spans_on_timeline({"start": 2.0, "end": None, "src_start": 0}, an, 20.0)
    assert spans == [(5.0, 8.0)]                                                                    # the loud half lands 3 s after the placement start
    tl = {"shots": [{"start": 6.0, "dialogue": [{"offset": 0.0, "duration": 2.0}]}]}
    col = tlm.music_collisions(tl, {"m1": spans})
    assert col and col[0]["dialogue_overlap_s"] == pytest.approx(2.0)


def test_music_import_keeps_the_file_untouched_and_rejects_non_audio(proj):
    from orchestrator import audio_tools
    raw = (proj.dir / "audio/music.wav").read_bytes()
    info = audio_tools.import_music(proj, "My Theme.wav", raw)
    assert (proj.dir / info["rel"]).read_bytes() == raw and info["rel"].startswith("audio/music/")
    with pytest.raises(ValueError):
        audio_tools.import_music(proj, "notes.txt", b"hello")
