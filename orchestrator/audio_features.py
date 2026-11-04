"""Audio features that drive the timing: beats, bars, onsets and an energy curve, from plain signal processing (librosa). No language model is involved anywhere in here.

  beats    beat times (librosa beat tracking on the onset-strength envelope)
  bars     bar-line times: every 4th beat from the phase whose accents are strongest, extended back to 0 and forward past the end
  onsets   the moments something is struck / starts: {"t": [...], "s": [...]} with a strength 0..1 (the onset envelope at that moment over its 95th percentile)
  energy   how loud it is over time: {"fps": 20, "v": [...]}, RMS averaged into 1/fps-second bins, smoothed over about 0.4 s and divided by the 95th percentile, so 1.0 is "as loud as this
           music gets" and quiet passages sit well below 0.5

The result is one plain-JSON dict (`analyze`), cached on disk next to the audio (`load_or_analyze`) and stored in the song map. Everything below `analyze` is pure maths on that dict, so
it is tested without any audio file:

  energy_at / mean_energy   the curve at a time / over a span
  candidates / snap         where a cut may land: a bar line beats an on-beat strong onset, which beats a plain beat, which beats a strong off-beat onset; `snap` moves a time to the best one
                            within a tolerance
  cut_times                 the cuts for one stretch of music: how many comes from the energy curve (the louder the music, the shorter the shots), where they fall is the same curve
                            (cuts are evenly spaced in "cut budget", so they bunch up where the music swells), and each is then snapped to the music
"""
from __future__ import annotations

import json
from pathlib import Path

VERSION = 1
FPS = 20                      # energy curve resolution (frames per second)
HOP = 512
SMOOTH_S = 0.4
BEAT_ON_TOL = 0.07            # an onset this close to a beat counts as being on the beat


def py(o):
    """Plain-Python copy (numpy scalars -> int / float): the result goes into JSON."""
    if isinstance(o, dict):
        return {k: py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [py(v) for v in o]
    if hasattr(o, "item") and type(o).__module__ == "numpy":
        return o.item()
    return o


# ====================================================================== analysis (librosa, blocking: run it in a thread)
def ensure_librosa_compat() -> None:
    """librosa 0.10 calls scipy.signal.hann, which scipy removed in 1.13; with a newer scipy its beat tracker raises AttributeError (found 2026-10-18, after scipy went to 1.17: the music
    analysis had been returning no tempo and no beats, silently). The window is the same function under scipy.signal.windows, so put it back where librosa looks. Idempotent."""
    import scipy.signal as ss
    if not hasattr(ss, "hann"):
        from scipy.signal import windows
        ss.hann = windows.hann


def analyze(path: Path | None = None, y=None, sr: int | None = None, fps: int = FPS) -> dict:
    """The features of one audio file (or of an already loaded signal `y` at sample rate `sr`)."""
    ensure_librosa_compat()
    import librosa
    import numpy as np
    if y is None:
        y, sr = librosa.load(str(path), sr=22050, mono=True)
    duration = len(y) / sr
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo)[0])
    beats = [float(t) for t in librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP)]
    # bars: the beat position (0-3) whose accents are strongest starts the bar
    from .songmap import bar_grid
    strength = [float(env[min(len(env) - 1, f)]) for f in beat_frames]
    phase = max(range(4), key=lambda k: np.mean(strength[k::4]) if strength[k::4] else 0) if strength else 0
    bars = bar_grid(beats, tempo, duration, phase)
    # onsets with a strength
    top = float(np.percentile(env, 95)) or 1.0
    o_frames = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=HOP, backtrack=False)
    o_t = [float(t) for t in librosa.frames_to_time(o_frames, sr=sr, hop_length=HOP)]
    o_s = [round(min(1.0, float(env[min(len(env) - 1, f)]) / top), 3) for f in o_frames]
    # energy curve: RMS into 1/fps bins, smoothed, normalised by the 95th percentile
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    t = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=HOP)
    n = max(1, int(np.ceil(duration * fps)))
    bins = np.minimum((t * fps).astype(int), n - 1)
    sums, counts = np.bincount(bins, weights=rms, minlength=n), np.bincount(bins, minlength=n)
    curve = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
    k = max(1, int(round(SMOOTH_S * fps)))
    curve = np.convolve(np.pad(curve, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    ref = float(np.percentile(curve, 95)) or 1.0
    curve = np.clip(curve / ref, 0.0, 1.5)
    return py({"version": VERSION, "duration": round(duration, 3), "tempo": round(tempo, 1), "beats": [round(b, 3) for b in beats], "bars": bars,
               "onsets": {"t": [round(x, 3) for x in o_t], "s": o_s}, "energy": {"fps": fps, "v": [round(float(v), 2) for v in curve]}})


def load_or_analyze(project_dir: Path, audio: Path, force: bool = False) -> dict:
    """The features of `audio`, cached as <project>/audio/features.json for as long as the file (path, size, modification time) is the same."""
    f = project_dir / "audio" / "features.json"
    st = audio.stat()
    key = f"{audio.name}|{st.st_size}|{int(st.st_mtime)}"
    if not force and f.exists():
        try:
            c = json.loads(f.read_text())
            if c.get("key") == key and c.get("features", {}).get("version") == VERSION:
                return c["features"]
        except (OSError, ValueError):
            pass
    feats = analyze(audio)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"key": key, "features": feats}))
    return feats


def has(f: dict | None) -> bool:
    """True when `f` (a features dict or a song map) carries the onsets and the energy curve."""
    return bool(f and f.get("energy", {}).get("v") and f.get("onsets", {}).get("t") is not None)


# ====================================================================== the energy curve
def energy_at(f: dict, t: float) -> float:
    e = f["energy"]
    v = e["v"]
    if not v:
        return 0.5
    x = max(0.0, t) * e["fps"] - 0.5
    i = int(x // 1)
    a, b = v[min(max(i, 0), len(v) - 1)], v[min(max(i + 1, 0), len(v) - 1)]
    return a + (b - a) * (x - i)


def mean_energy(f: dict, a: float, b: float) -> float:
    e = f["energy"]
    v = e["v"]
    if not v:
        return 0.5
    i0, i1 = max(0, int(a * e["fps"])), min(len(v), max(int(a * e["fps"]) + 1, int(b * e["fps"])))
    seg = v[i0:i1] or [v[min(i0, len(v) - 1)]]
    return sum(seg) / len(seg)


# ====================================================================== where a cut may land
def candidates(f: dict, a: float, b: float) -> list[tuple[float, str, float]]:
    """(time, kind, score) of every place a cut could land in [a, b]: bar lines (3.0), a strong onset ON a beat (1.8 + strength), a beat (1.5), a strong onset between beats (0.4 + strength)."""
    out: dict[float, tuple[str, float]] = {}
    beats = f.get("beats", [])
    ot, os_ = f["onsets"]["t"], f["onsets"]["s"]

    def near_beat(t):
        return any(abs(t - x) <= BEAT_ON_TOL for x in beats)
    for t in beats:
        if a <= t <= b:
            out[round(t, 3)] = ("beat", 1.5)
    for t, s in zip(ot, os_):
        if a <= t <= b and s >= 0.25:
            if near_beat(t):
                out[round(t, 3)] = ("onset+beat", 1.8 + s)
            elif round(t, 3) not in out:
                out[round(t, 3)] = ("onset", 0.4 + s)
    for t in f.get("bars", []):
        if a <= t <= b:
            out[round(t, 3)] = ("bar", 3.0)
    return sorted((t, k, sc) for t, (k, sc) in out.items())


def snap(f: dict, t: float, tol: float = 0.6, lo: float | None = None, hi: float | None = None) -> tuple[float, str]:
    """Move `t` to the best cut position within `tol` seconds (and inside [lo, hi] when given): the score of a position minus how far it is. Returns (time, kind); kind is "free" when
    nothing is near enough and the time is left alone."""
    best, kind, bs = t, "free", -1e9
    for c, k, sc in candidates(f, t - tol, t + tol):
        if (lo is not None and c < lo) or (hi is not None and c > hi):
            continue
        s = sc - 2.0 * abs(c - t) / tol
        if s > bs:
            best, kind, bs = c, k, s
    return best, kind


# ====================================================================== the cuts for one stretch of music
def target_length(base: float, energy: float, lo: float, hi: float) -> float:
    """The shot length wanted at this energy: `base` at half energy, 30% shorter at full energy, 30% longer in near silence, always inside [lo, hi]."""
    factor = 1.0 - 0.6 * (min(1.2, max(0.0, energy)) - 0.5)
    return min(hi, max(lo, base * min(1.4, max(0.6, factor))))


def cut_times(f: dict, a: float, b: float, base: float, lo: float, hi: float) -> list[float]:
    """The cut positions for the music between a and b, including both ends. The number of shots is the integral of 1/target-length over the stretch (a swell into a chorus gets
    more cuts than the same length of verse), the cuts are evenly spaced in that budget (so they bunch up where the music is loud) and each one snaps to a bar line / strong onset /
    beat within 30% of the local shot length (at most 1.2 s). Pieces end up inside [lo, hi]: a piece too short is merged, one too long is split."""
    span = b - a
    if span <= 0:
        return [a, b]
    fps = f["energy"]["fps"]
    steps = max(2, int(span * fps))
    ts = [a + span * (i + 0.5) / steps for i in range(steps)]
    rate = [1.0 / target_length(base, energy_at(f, t), lo, hi) for t in ts]
    dt = span / steps
    total = sum(rate) * dt
    n = max(1, round(total))
    while span / n > hi:
        n += 1
    while n > 1 and span / n < lo:
        n -= 1
    cuts, acc, k = [a], 0.0, 1
    for t, r in zip(ts, rate):
        acc += r * dt
        while k < n and acc >= k * total / n:
            cuts.append(t)
            k += 1
    cuts.append(b)
    local = span / n
    out = [a]
    for c in cuts[1:-1]:
        s, _ = snap(f, c, tol=min(1.2, 0.3 * local), lo=out[-1] + lo * 0.6, hi=b - lo * 0.6)
        out.append(s if s >= out[-1] + lo * 0.6 else c)
    out.append(b)
    return out
