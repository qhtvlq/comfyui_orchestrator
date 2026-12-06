"""Music import and analysis (audio and assembly spec: Music, supplied by the user).

The app never generates music. It stores the user's files untouched under audio/music/ and, so she can see where music will collide with
dialogue, reports each file's length, tempo and loud / quiet sections. That is information, not a creative decision."""
from __future__ import annotations

import asyncio
import re
import shutil
import uuid
from pathlib import Path

from .store import Project

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".aif", ".aiff"}


def analyze_file(path: Path, win_s: float = 1.0, loud_ratio: float = 1.15) -> dict:
    """{length_s, tempo_bpm, sections: [{start, end, level: 'loud'|'quiet'}], beats}. Runs librosa (CPU); call it in a thread."""
    from .audio_features import ensure_librosa_compat
    ensure_librosa_compat()                                  # librosa's beat tracker needs scipy.signal.hann, gone from new scipy
    import librosa
    import numpy as np
    y, sr = librosa.load(str(path), sr=22050, mono=True)
    length = len(y) / sr
    if length <= 0:
        return {"length_s": 0.0, "tempo_bpm": None, "sections": [], "beats": []}
    hop = int(sr * win_s)
    rms = np.array([float(np.sqrt(np.mean(y[i:i + hop] ** 2))) if len(y[i:i + hop]) else 0.0 for i in range(0, len(y), hop)])
    ref = float(np.median(rms[rms > 1e-5])) if (rms > 1e-5).any() else 1.0
    level = ["loud" if r > ref * loud_ratio else "quiet" for r in rms]
    sections: list[dict] = []
    for i, lv in enumerate(level):
        t0, t1 = i * win_s, min(length, (i + 1) * win_s)
        if sections and sections[-1]["level"] == lv:
            sections[-1]["end"] = round(t1, 2)
        else:
            sections.append({"start": round(t0, 2), "end": round(t1, 2), "level": lv})
    try:
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        tempo = float(np.atleast_1d(tempo)[0])
        beat_t = [round(float(b), 2) for b in librosa.frames_to_time(beats, sr=sr)][:400]
    except Exception:
        tempo, beat_t = None, []
    return {"length_s": round(length, 2), "tempo_bpm": round(tempo, 1) if tempo else None, "sections": sections, "beats": beat_t}


async def analyze(path: Path) -> dict:
    return await asyncio.get_running_loop().run_in_executor(None, analyze_file, path)


def loud_spans_on_timeline(m: dict, analysis: dict, total: float) -> list[tuple[float, float]]:
    """The loud sections of a music file where they will actually fall on the film's timeline (placement start, offset into the file, trim to the window)."""
    start = float(m.get("start") or 0.0)
    end = float(m["end"]) if m.get("end") is not None else total
    src = float(m.get("src_start") or 0.0)
    out = []
    for s in analysis.get("sections", []):
        if s["level"] != "loud":
            continue
        a, b = start + max(0.0, s["start"] - src), start + (s["end"] - src)
        a, b = max(a, start), min(b, end, total)
        if b > a:
            out.append((a, b))
    return out


def import_music(p: Project, filename: str, data: bytes) -> dict:
    """Store an uploaded music file untouched under audio/music/ and return its project-relative path."""
    ext = Path(filename).suffix.lower()
    if ext not in AUDIO_EXT:
        raise ValueError(f"unsupported audio type {ext or '(none)'}; use one of {', '.join(sorted(AUDIO_EXT))}")
    d = p.dir / "audio" / "music"
    d.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).stem)[:60] or "music"
    dest = d / f"{stem}{ext}"
    if dest.exists():
        dest = d / f"{stem}_{uuid.uuid4().hex[:6]}{ext}"
    dest.write_bytes(data)
    return {"rel": dest.relative_to(p.dir).as_posix(), "name": Path(filename).name}


def remove_music_file(p: Project, rel: str) -> None:
    f = p.abs(rel)
    if f.exists() and f.parent == p.dir / "audio" / "music":
        f.unlink()
