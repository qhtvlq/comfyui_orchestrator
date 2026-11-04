"""Beats, onsets and the energy curve that drive the timing (audio_features.py): real signal processing on a synthetic click track, and the pure maths on hand-made features."""
import sys, json
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import numpy as np
import pytest
from orchestrator import audio_features as AF, songmap as SM

SR = 22050


def click_track(path, secs=24.0, bpm=120.0):
    """Clicks on every beat; from half way on also a louder off-beat hit (twice the density, much louder)."""
    import soundfile as sf
    y = np.zeros(int(secs * SR), np.float32)
    beat = 60.0 / bpm
    t = 0.0
    while t < secs - 0.1:
        loud = t >= secs / 2
        for off, amp in ((0.0, 0.9 if loud else 0.25), (beat / 2, 0.7 if loud else 0.0)):
            if amp and t + off < secs - 0.1:
                i = int((t + off) * SR)
                n = int(0.03 * SR)
                y[i:i + n] += (amp * np.hanning(n) * np.sin(2 * np.pi * 1500 * np.arange(n) / SR)).astype(np.float32)
        t += beat
    sf.write(str(path), y, SR)
    return path


@pytest.fixture(scope="module")
def feats(tmp_path_factory):
    p = click_track(tmp_path_factory.mktemp("a") / "clicks.wav")
    return AF.analyze(p)


# ------------------------------------------------------------------ the analysis itself (librosa; this also guards the scipy / librosa incompatibility that silently killed beat tracking)
def test_beat_tracking_runs_with_the_installed_scipy_and_finds_the_tempo(feats):
    assert feats["beats"], "librosa's beat tracker returned nothing (scipy.signal.hann missing?)"
    gaps = np.diff(feats["beats"])
    assert abs(float(np.median(gaps)) - 0.5) < 0.06, f"beats are not every half second: {gaps[:6]}"
    assert abs(feats["tempo"] - 120) < 8
    assert len(feats["bars"]) >= 4 and abs(float(np.median(np.diff(feats["bars"]))) - 2.0) < 0.3     # four beats to a bar


def test_onsets_are_found_at_the_hits_and_louder_hits_are_stronger(feats):
    ot, os_ = np.array(feats["onsets"]["t"]), np.array(feats["onsets"]["s"])
    hits = np.arange(0.0, 23.8, 0.5)
    found = sum(1 for h in hits if len(ot) and np.min(np.abs(ot - h)) < 0.07)
    assert found >= 0.85 * len(hits)
    assert os_[ot > 12].mean() > os_[ot < 12].mean()                  # the second half hits harder
    assert ((os_ >= 0) & (os_ <= 1)).all()


def test_the_energy_curve_follows_how_loud_it_is(feats):
    e = feats["energy"]
    assert e["fps"] == AF.FPS and abs(len(e["v"]) / e["fps"] - feats["duration"]) < 1.0
    first, second = AF.mean_energy(feats, 1, 11), AF.mean_energy(feats, 13, 23)
    assert second > 1.3 * first
    assert 0.0 <= min(e["v"]) and max(e["v"]) <= 1.5
    json.dumps(feats)                                                  # plain JSON, no numpy scalars


def test_features_are_cached_next_to_the_audio_and_reused(tmp_path, monkeypatch):
    a = click_track(tmp_path / "clicks.wav", secs=8.0)
    f1 = AF.load_or_analyze(tmp_path, a)
    assert (tmp_path / "audio" / "features.json").exists()
    monkeypatch.setattr(AF, "analyze", lambda *x, **k: (_ for _ in ()).throw(AssertionError("analysed again")))
    assert AF.load_or_analyze(tmp_path, a) == f1                      # second call is read from the cache
    with pytest.raises(AssertionError):
        AF.load_or_analyze(tmp_path, a, force=True)                   # force re-analyses


# ------------------------------------------------------------------ the maths on hand-made features
def made(beats_bpm=120.0, secs=60.0, loud_from=30.0):
    b = 60.0 / beats_bpm
    beats = [round(i * b, 3) for i in range(int(secs / b))]
    bars = beats[::4]
    onsets = {"t": beats[:], "s": [0.6] * len(beats)}
    fps = 20
    v = [0.25 if i / fps < loud_from else 1.0 for i in range(int(secs * fps))]
    return {"duration": secs, "tempo": beats_bpm, "beats": beats, "bars": bars, "onsets": onsets, "energy": {"fps": fps, "v": v}}


def test_a_bar_line_beats_a_beat_which_beats_an_off_beat_onset():
    f = made()
    f["onsets"] = {"t": [10.2, 10.5], "s": [0.9, 0.9]}               # a strong onset 0.2 s after the bar line at 10.0 (a bar), one on the beat at 10.5
    assert AF.snap(f, 10.25, tol=0.6) == (10.0, "bar")                # the bar line wins over the nearer on-beat onset
    t, kind = AF.snap(f, 11.2, tol=0.3)
    assert kind in ("bar", "beat", "onset+beat") and abs(t - 11.2) <= 0.3
    assert AF.snap(f, 11.2, tol=0.01)[1] in ("free", "beat", "bar", "onset+beat")
    assert AF.snap({**f, "beats": [], "bars": [], "onsets": {"t": [], "s": []}}, 5.0, 0.5) == (5.0, "free")   # nothing near: left alone


def test_louder_music_gets_shorter_shots_and_the_cuts_sit_on_the_music():
    f = made()
    quiet, loud = AF.cut_times(f, 0.0, 30.0, 5.0, 2.0, 10.0), AF.cut_times(f, 30.0, 60.0, 5.0, 2.0, 10.0)
    assert len(loud) > len(quiet)                                      # same length of music, more cuts when it is loud
    assert AF.target_length(5.0, 1.0, 2.0, 10.0) < 5.0 < AF.target_length(5.0, 0.0, 2.0, 10.0)
    for cuts in (quiet, loud):
        assert cuts[0] in (0.0, 30.0) and all(y > x for x, y in zip(cuts, cuts[1:]))       # in order, covering the stretch
        for c in cuts[1:-1]:
            assert AF.snap(f, c, tol=0.01)[1] != "free"               # every inner cut is on a bar, a beat or an onset


def test_one_swell_inside_a_section_bunches_the_cuts_where_it_gets_loud():
    f = made(secs=40.0, loud_from=20.0)
    cuts = AF.cut_times(f, 0.0, 40.0, 5.0, 2.0, 10.0)
    gaps = [(x, y - x) for x, y in zip(cuts, cuts[1:])]
    early = np.mean([g for x, g in gaps if x < 18]); late = np.mean([g for x, g in gaps if x >= 22])
    assert late < 0.9 * early


def test_the_cut_plan_uses_the_curve_when_it_has_one_and_is_unchanged_without():
    f = made(secs=60.0)
    secs = [{"id": "sec1", "label": "verse", "start": 0.0, "end": 30.0, "energy": 0.3}, {"id": "sec2", "label": "chorus", "start": 30.0, "end": 60.0, "energy": 0.9}]
    old = SM.plan_slots(secs, f["bars"], 60.0, 2.0, 10.0)
    new = SM.plan_slots(secs, f["bars"], 60.0, 2.0, 10.0, features=f)
    for slots in (old, new):
        assert slots[0]["start"] == 0.0 and slots[-1]["end"] == 60.0
        assert all(a["end"] == b["start"] for a, b in zip(slots, slots[1:]))          # tiles the whole song
        assert all(2.0 - 0.01 <= s["length"] <= 10.0 + 0.01 for s in slots)
    assert sum(1 for s in new if s["section"] == "sec2") > sum(1 for s in new if s["section"] == "sec1")
    assert SM.plan_slots(secs, f["bars"], 60.0, 2.0, 10.0, features={"beats": f["beats"]}) == old   # a map without the curve falls back to bar lines exactly as before
    assert AF.has(f) and not AF.has({"beats": []}) and not AF.has(None)


# ------------------------------------------------------------------ over HTTP
def test_features_and_snap_endpoints(tmp_path):
    import os, shutil
    from fastapi.testclient import TestClient
    from orchestrator import server
    os.environ["ORCH_PROJECTS"] = str(tmp_path)
    api = server.create_app()
    api.state.orch.store.root = tmp_path
    c = TestClient(api)
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    assert c.get(f"/api/projects/{pid}/audio/features").status_code == 409                       # no audio yet
    p = api.state.orch.store.get(pid)
    wav = click_track(p.dir / "assets" / "song.wav", secs=10.0)
    p.data["assets"].append({"id": "aud1", "kind": "audio", "role": "master", "path": "assets/song.wav", "name": "song.wav"})
    p.save()
    r = c.get(f"/api/projects/{pid}/audio/features")
    assert r.status_code == 200 and r.json()["beats"] and r.json()["energy"]["v"] and r.json()["onsets"]["t"]
    assert (p.dir / "audio" / "features.json").exists()
    s = c.get(f"/api/projects/{pid}/audio/snap", params={"t": 4.13, "tol": 0.4}).json()
    assert s["kind"] != "free" and abs(s["t"] - 4.13) <= 0.4 and 0 <= s["energy"] <= 1.5 and s["moved"] == pytest.approx(s["t"] - 4.13, abs=0.002)
