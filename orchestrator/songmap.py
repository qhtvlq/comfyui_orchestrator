"""Music-video mode, part 1: the song map (audio and assembly spec: Music-video mode).

When the supplied audio is a song and the project is a music video, the SONG drives the edit. This module understands the song:

  beats / bars   standard audio analysis (librosa beat tracking; the bar phase is chosen where the accents fall)
  sections       intro / verse / pre-chorus / chorus / bridge / instrumental / outro. If the user's lyrics carry [Verse]/[Chorus] headers those ARE the structure
                 (aligned to the audio, extended to bar lines); otherwise sections are detected from the audio (beat-synchronous self-similarity) and repeated sections
                 are recognised by repeated lyrics. Repeated sections point at their first occurrence so the storyboard can reuse a visual motif
  cut plan       shot slots that follow the music: cuts land on bar lines / strong onsets / beats, shorter where the energy curve is high (choruses, swells), longer in intros and
                 outros and quiet passages, always inside the video model's clip limits, covering the whole song with no gap. The beats, bars, onsets and energy curve come from
                 audio_features.py (plain signal processing, no language model); a map made before that existed has none of them and is cut on bar lines as before

The song map is saved as audio/songmap.json and is user-editable (rename, move, split, merge a section). The pure functions (cut planning, lyric sections, edits) have no
audio dependency and are tested without a song."""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import audio_features as AF

LABEL_ALIASES = {"verse": "verse", "chorus": "chorus", "hook": "chorus", "refrain": "chorus", "pre-chorus": "pre-chorus", "prechorus": "pre-chorus", "pre chorus": "pre-chorus",
                 "bridge": "bridge", "intro": "intro", "outro": "outro", "interlude": "instrumental", "instrumental": "instrumental", "solo": "instrumental", "break": "instrumental",
                 "breakdown": "instrumental", "drop": "chorus"}
LABELS = ["intro", "verse", "pre-chorus", "chorus", "bridge", "instrumental", "outro"]
# target shot length in seconds by section kind (energy shortens it): music-video editing follows the song, so choruses cut faster than verses and intros breathe
TARGET_S = {"intro": 7.0, "outro": 7.0, "instrumental": 6.0, "verse": 5.0, "pre-chorus": 4.0, "chorus": 3.5, "bridge": 5.0}


def base_label(name: str | None) -> str:
    """'Verse 2' -> 'verse', 'Pre-Chorus' -> 'pre-chorus', anything unknown -> 'verse'."""
    n = re.sub(r"[\d:]+", "", (name or "").lower()).strip(" -_/()")
    for k in sorted(LABEL_ALIASES, key=len, reverse=True):                 # longest alias first, anywhere in the name: 'Final Chorus' -> chorus, 'Pre-Chorus' -> pre-chorus
        if re.search(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", n):
            return LABEL_ALIASES[k]
    return "verse"


# ====================================================================== beats and bars
def bar_grid(beats: list[float], tempo: float, duration: float, phase: int = 0, per_bar: int = 4) -> list[float]:
    """Bar start times: every `per_bar`-th beat from the chosen phase, extrapolated back to 0 and forward to the end so cuts can land anywhere in the song."""
    if not beats:
        bar = (60.0 / (tempo or 120.0)) * per_bar
        return [round(i * bar, 3) for i in range(int(duration / bar) + 1)]
    beat = (beats[-1] - beats[0]) / max(1, len(beats) - 1) if len(beats) > 1 else 60.0 / (tempo or 120.0)
    bars = list(beats[phase::per_bar])
    first = bars[0] if bars else beats[0]
    pre = []
    t = first - beat * per_bar
    while t > -beat * per_bar * 0.25:
        pre.append(t)
        t -= beat * per_bar
    post = []
    t = (bars[-1] if bars else first) + beat * per_bar
    while t < duration + beat * per_bar:
        post.append(t)
        t += beat * per_bar
    return [round(max(0.0, x), 3) for x in sorted(set(pre + bars + post))]


def py(o):
    """Plain-Python copy of a structure (numpy scalars -> int/float/bool): comparisons of numpy floats yield numpy bools, which JSON cannot write."""
    if isinstance(o, dict):
        return {k: py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [py(v) for v in o]
    if hasattr(o, "item") and type(o).__module__ == "numpy":
        return o.item()
    return o


def nearest(grid: list[float], t: float) -> float:
    return min(grid, key=lambda g: abs(g - t)) if grid else t


# ====================================================================== sections from the user's lyrics (authoritative)
def sections_from_lyrics(lines: list[dict], bars: list[float], duration: float, min_gap: float = 4.0) -> list[dict]:
    """The structure the user wrote: consecutive aligned lyric lines with the same section header make a section. Boundaries move to the nearest bar line, the
    time before the first section is an intro, a long gap between sections is an instrumental break, and what follows the last line is an outro."""
    groups: list[dict] = []
    for ln in lines:
        if ln.get("unwanted") or not ln.get("section"):
            continue
        if groups and groups[-1]["name"] == ln["section"]:
            groups[-1]["end"] = ln["end"]
            groups[-1]["lines"].append(ln["id"])
        else:
            groups.append({"name": ln["section"], "start": ln["start"], "end": ln["end"], "lines": [ln["id"]]})
    if not groups:
        return []
    secs: list[dict] = []
    cur = 0.0
    for i, g in enumerate(groups):
        start = max(cur, nearest(bars, g["start"] - 0.15) if bars else g["start"])
        if start > g["start"] + 0.5:                                    # never cut into a sung word: step back to the previous bar
            start = max([b for b in bars if b <= g["start"] + 0.1] or [g["start"]])
        if start - cur >= min_gap:
            secs.append({"label": "intro" if not secs else "instrumental", "name": "Intro" if not secs else "Instrumental", "start": cur, "end": start, "lines": []})
        elif secs:
            secs[-1]["end"] = start
        elif start > 0.01:
            start = 0.0
        nxt = groups[i + 1]["start"] if i + 1 < len(groups) else None
        end = (nearest(bars, g["end"] + 0.2) if bars else g["end"])
        if end < g["end"]:
            end = min([b for b in bars if b >= g["end"] - 0.05] or [g["end"]])
        if nxt is not None:
            end = min(end, max(nearest(bars, nxt - 0.15) if bars else nxt, g["end"]))
        secs.append({"label": base_label(g["name"]), "name": g["name"], "start": start, "end": max(end, start + 0.5), "lines": g["lines"]})
        cur = secs[-1]["end"]
    if duration - cur >= min_gap:
        secs.append({"label": "outro", "name": "Outro", "start": cur, "end": duration, "lines": []})
    elif secs:
        secs[-1]["end"] = duration
    return _finish(secs, "lyrics")


def _finish(secs: list[dict], source: str) -> list[dict]:
    """Ids, contiguity, repeat bookkeeping (a repeated section points at its first occurrence so the storyboard can reuse a motif)."""
    secs = sorted(secs, key=lambda s: s["start"])
    for i, s in enumerate(secs):
        if i:
            s["start"] = secs[i - 1]["end"]
        s["start"], s["end"] = round(s["start"], 3), round(s["end"], 3)
    seen: dict[str, str] = {}
    count: dict[str, int] = {}
    for i, s in enumerate(secs, 1):
        s["id"] = f"sec{i}"
        s["source"] = source
        key = s["label"] + (":" + s.get("sig", "") if s.get("sig") else "")
        count[key] = count.get(key, 0) + 1
        s["occurrence"] = count[key]
        motif = s["label"] in ("verse", "chorus", "pre-chorus", "bridge")          # intros, outros and breaks have no motif worth reusing
        s["repeat_of"] = seen.get(key) if motif else None
        seen.setdefault(key, s["id"])
        s.pop("sig", None)
    return secs


# ====================================================================== sections detected from the audio (when no headers exist)
def label_detected(raw: list[dict], lines: list[dict], energy: list[float]) -> list[dict]:
    """Name segments found by audio similarity. `raw` = [{start, end, cluster}] (the same cluster = the same music). Chorus = the repeated, loudest cluster that carries lyrics;
    lyrics that repeat across segments also mark choruses. Segments with no lyrics at the start / end are the intro / outro, in the middle an instrumental."""
    from rapidfuzz import fuzz
    segs = []
    for i, r in enumerate(raw):
        ls = [l for l in lines if not l.get("unwanted") and l["start"] < r["end"] - 0.2 and l["end"] > r["start"] + 0.2]
        segs.append({**r, "lines": [l["id"] for l in ls], "text": " ".join(l["text"].lower() for l in ls), "energy": energy[i] if i < len(energy) else 0.5})
    if not any(s["lines"] for s in segs):                      # no words anywhere: the structure can only come from the music itself
        return label_instrumental(segs)
    clusters: dict[int, list[int]] = {}
    for i, s in enumerate(segs):
        clusters.setdefault(s["cluster"], []).append(i)
    # lyric repetition links segments the audio missed: when at least half of one segment's lines repeat (near-verbatim) in the other, it is the same section
    line_text = {l["id"]: re.sub(r"[^a-z' ]+", "", l["text"].lower()).strip() for l in lines}

    def overlap(a: dict, b: dict) -> float:
        la, lb = [line_text[i] for i in a["lines"] if line_text.get(i)], [line_text[i] for i in b["lines"] if line_text.get(i)]
        if len(la) < 2 or len(lb) < 2:
            return 0.0
        return sum(1 for x in la if any(fuzz.ratio(x, y) > 85 for y in lb)) / len(la)
    for i in range(len(segs)):
        for j in range(i):
            if segs[i]["cluster"] != segs[j]["cluster"] and max(overlap(segs[i], segs[j]), overlap(segs[j], segs[i])) >= 0.5:
                old = segs[i]["cluster"]
                for s in segs:
                    if s["cluster"] == old:
                        s["cluster"] = segs[j]["cluster"]
    clusters = {}
    for i, s in enumerate(segs):
        clusters.setdefault(s["cluster"], []).append(i)
    sung = {c: [i for i in idx if segs[i]["lines"]] for c, idx in clusters.items()}
    cand = [c for c, idx in sung.items() if len(idx) >= 2]
    chorus_c = max(cand, key=lambda c: (len(sung[c]), sum(segs[i]["energy"] for i in sung[c]))) if cand else None
    out = []
    for i, s in enumerate(segs):
        if not s["lines"]:
            lab = "intro" if i == 0 else "outro" if i == len(segs) - 1 else "instrumental"
        elif s["cluster"] == chorus_c:
            lab = "chorus"
        else:
            earlier_sung = any(segs[k]["lines"] and segs[k]["cluster"] != chorus_c for k in range(i))
            nxt_chorus = i + 1 < len(segs) and segs[i + 1]["cluster"] == chorus_c
            lab = "pre-chorus" if (nxt_chorus and earlier_sung and s["end"] - s["start"] < 18) else ("bridge" if (earlier_sung and chorus_c is not None and i > len(segs) * 0.55 and len(clusters[s["cluster"]]) == 1) else "verse")
        out.append({"label": lab, "name": lab.title(), "start": s["start"], "end": s["end"], "lines": s["lines"], "energy": s["energy"], "sig": str(s["cluster"]) if lab in ("verse", "bridge", "pre-chorus", "instrumental") else ""})
    return out


def label_instrumental(segs: list[dict]) -> list[dict]:
    """Sections of music with no words, named from what the music does. Nothing says what a section 'is' except how it sounds and how loud it is, so:
    segments that sound alike (the same cluster) share a theme letter and point back at their first occurrence; the high-energy sections (clearly louder than the
    typical one) are labelled chorus-like so they are cut faster; a quiet start is an intro and a quiet ending an outro; everything else is a verse-like section."""
    order: list[int] = []
    for s in segs:
        if s["cluster"] not in order:
            order.append(s["cluster"])
    letter = {c: chr(65 + i) if i < 26 else str(i) for i, c in enumerate(order)}
    med = sorted(s["energy"] for s in segs)[len(segs) // 2]
    out = []
    for i, s in enumerate(segs):
        quiet = s["energy"] < 0.85 * med
        short = s["end"] - s["start"] < 14
        if i == 0 and (quiet or short) and len(segs) > 2:
            lab, name = "intro", "Intro"
        elif i == len(segs) - 1 and (quiet or short) and len(segs) > 2:
            lab, name = "outro", "Outro"
        elif s["energy"] >= 1.12 * med:
            lab, name = "chorus", f"High energy ({letter[s['cluster']]})"
        else:
            lab, name = "verse", f"Theme {letter[s['cluster']]}"
        out.append({"label": lab, "name": name, "start": s["start"], "end": s["end"], "lines": [], "energy": s["energy"], "sig": str(s["cluster"]) if lab in ("verse", "chorus") else ""})
    return out


# ====================================================================== the cut plan
def plan_slots(sections: list[dict], bars: list[float], duration: float, lo: float, hi: float, lines: list[dict] | None = None, features: dict | None = None) -> list[dict]:
    """Shot slots that follow the music. Per section: the number of shots from a target length for that kind of section (energy shortens it), cuts on the nearest bar
    lines, every slot inside [lo, hi], contiguous over the whole song. `lines` (timed lyric lines) only decide `sing` (a lyric line covers most of the slot) and `lines`.
    With `features` (a song map or audio_features dict carrying onsets and the energy curve) the pacing follows the music moment by moment: more cuts where the energy is high, and each
    cut snaps to the best bar line / strong onset / beat nearby (audio_features.cut_times). Without them it is the section's energy and the bar lines, as before."""
    slots: list[dict] = []
    use_curve = AF.has(features)
    for sec in sections:
        a, b = float(sec["start"]), float(sec["end"])
        span = b - a
        if span <= 0:
            continue
        if use_curve:
            cuts = _repair(AF.cut_times(features, a, b, TARGET_S.get(sec["label"], 5.0), lo, hi), lo, hi)
            for x, y in zip(cuts, cuts[1:]):
                slots.append({"section": sec["id"], "label": sec["label"], "start": round(x, 3), "end": round(y, 3)})
            continue
        tgt = TARGET_S.get(sec["label"], 5.0) * (1.0 - 0.25 * max(0.0, min(1.0, float(sec.get("energy", 0.5)) - 0.5) * 2))
        tgt = min(hi, max(lo, tgt))
        n = max(1, round(span / tgt))
        while span / n > hi:
            n += 1
        while n > 1 and span / n < lo:
            n -= 1
        cuts = [a]
        for k in range(1, n):
            ideal = a + span * k / n
            c = nearest([x for x in bars if a + lo * 0.6 < x < b - lo * 0.6], ideal) if bars else ideal
            cuts.append(c if cuts[-1] + lo * 0.6 <= c else ideal)
        cuts.append(b)
        cuts = _repair(cuts, lo, hi)
        for x, y in zip(cuts, cuts[1:]):
            slots.append({"section": sec["id"], "label": sec["label"], "start": round(x, 3), "end": round(y, 3)})
    # contiguity and the exact song length
    for i in range(1, len(slots)):
        slots[i]["start"] = slots[i - 1]["end"]
    if slots:
        slots[0]["start"], slots[-1]["end"] = 0.0, round(duration, 3)
    for i, s in enumerate(slots, 1):
        s["idx"] = i
        s["length"] = round(s["end"] - s["start"], 3)
        ls = [l for l in (lines or []) if not l.get("unwanted") and l["end"] > s["start"] + 0.05 and l["start"] < s["end"] - 0.05]
        s["lines"] = [l["id"] for l in ls]
        cover = sum(min(l["end"], s["end"]) - max(l["start"], s["start"]) for l in ls)
        s["sing"] = bool(ls and cover >= 0.5 * s["length"])
    return py(slots)


def _repair(cuts: list[float], lo: float, hi: float) -> list[float]:
    """Make every piece fit [lo, hi]: merge a piece that is too short into its neighbour, split one that is too long."""
    c = sorted(set(round(x, 3) for x in cuts))
    changed = True
    while changed and len(c) > 2:
        changed = False
        for i in range(len(c) - 1):
            if c[i + 1] - c[i] < lo - 1e-6:
                del c[i + 1 if i + 1 < len(c) - 1 else i]
                changed = True
                break
    out = [c[0]]
    for x in c[1:]:
        while x - out[-1] > hi + 1e-6:
            k = int((x - out[-1]) // hi) + 1
            out.append(out[-1] + (x - out[-1]) / k)
        out.append(x)
    return out


# ====================================================================== editing the map (the user fixes sections)
def edit_section(sm: dict, sid: str, label: str | None = None, name: str | None = None, start: float | None = None, end: float | None = None) -> dict:
    secs = sm["sections"]
    i = next(k for k, s in enumerate(secs) if s["id"] == sid)
    s = secs[i]
    if label:
        s["label"] = base_label(label)
        s["name"] = name or label.title()
    elif name:
        s["name"] = name
    if start is not None and i > 0:
        secs[i - 1]["end"] = s["start"] = max(secs[i - 1]["start"] + 0.5, min(float(start), s["end"] - 0.5))
    if end is not None and i + 1 < len(secs):
        s["end"] = secs[i + 1]["start"] = min(secs[i + 1]["end"] - 0.5, max(float(end), s["start"] + 0.5))
    return _renumber(sm)


def split_section(sm: dict, sid: str, at: float) -> dict:
    secs = sm["sections"]
    i = next(k for k, s in enumerate(secs) if s["id"] == sid)
    s = secs[i]
    if not s["start"] + 0.5 < at < s["end"] - 0.5:
        raise ValueError("split inside the section, at least half a second from either end")
    secs[i:i + 1] = [{**s, "end": at, "lines": s.get("lines", [])}, {**s, "start": at, "name": s["name"] + " (2)"}]
    return _renumber(sm)


def merge_section(sm: dict, sid: str) -> dict:
    secs = sm["sections"]
    i = next(k for k, s in enumerate(secs) if s["id"] == sid)
    if i + 1 >= len(secs):
        raise ValueError("this is the last section")
    a, b = secs[i], secs[i + 1]
    secs[i:i + 2] = [{**a, "end": b["end"], "lines": a.get("lines", []) + b.get("lines", [])}]
    return _renumber(sm)


def _renumber(sm: dict) -> dict:
    old = {s["id"]: s for s in sm["sections"]}
    secs = sm["sections"]
    for i, s in enumerate(secs, 1):
        s["start"], s["end"] = round(s["start"], 3), round(s["end"], 3)
    seen, count = {}, {}
    for i, s in enumerate(secs, 1):
        s["id"] = f"sec{i}"
        key = s["label"]
        count[key] = count.get(key, 0) + 1
        s["occurrence"], s["repeat_of"] = count[key], (seen.get(key) if key in ("verse", "chorus", "pre-chorus", "bridge") else None)
        seen.setdefault(key, s["id"])
    sm["edited"] = True
    return sm


# ====================================================================== analysis of a real song (needs librosa)
def analyze(path: Path, lines: list[dict], lo: float = 2.0, hi: float = 10.0) -> dict:
    """The whole song map for a file + its approved transcript lines. Blocking (librosa): run it in a thread."""
    import librosa
    import numpy as np
    y, sr = librosa.load(str(path), sr=22050, mono=True)
    duration = len(y) / sr
    feats = AF.analyze(y=y, sr=sr)                                    # beats, bars, onsets, energy curve: one pass over the audio
    tempo, beats, bars = feats["tempo"], feats["beats"], feats["bars"]
    sm = {"duration": round(duration, 3), "tempo": round(tempo, 1), "beats": [round(b, 3) for b in beats], "bars": bars, "time_signature": 4,
          "onsets": feats["onsets"], "energy": feats["energy"]}
    ls = [l for l in lines if not l.get("unwanted")]
    secs = sections_from_lyrics(ls, bars, duration)
    if secs:
        hop = 512
        rms = librosa.feature.rms(y=y, hop_length=hop)[0]
        t = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
        top = float(np.percentile(rms, 95)) or 1.0
        for s in secs:
            m = (t >= s["start"]) & (t < s["end"])
            s["energy"] = round(float(np.mean(rms[m]) / top), 3) if m.any() else 0.5
        sm["sections"] = secs
        sm["method"] = "the section headers in your lyrics, aligned to the audio"
    else:
        sm["sections"] = _detect(y, sr, beats, bars, duration, ls, sim=0.93 if ls else 0.97)       # no lyrics: only genuinely repeated music counts as "the same theme"
        sm["method"] = "detected from the audio (beat-synchronous self-similarity), repeats recognised by their lyrics"
    sm["slots"] = plan_slots(sm["sections"], bars, duration, lo, hi, ls, features=sm)
    return py(sm)


def _detect(y, sr, beats: list[float], bars: list[float], duration: float, lines: list[dict], sim: float = 0.93) -> list[dict]:
    import librosa
    import numpy as np
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    frames = librosa.time_to_frames(np.array(beats), sr=sr)
    feat = np.vstack([librosa.util.normalize(librosa.util.sync(chroma, frames, aggregate=np.median), axis=0), librosa.util.normalize(librosa.util.sync(mfcc[1:], frames, aggregate=np.mean), axis=0)])
    k = int(max(4, min(14, round(duration / 24))))
    bounds = librosa.segment.agglomerative(feat, k)
    times = [0.0] + [float(librosa.frames_to_time(frames[min(b, len(frames) - 1)], sr=sr)) for b in bounds[1:]] + [duration]
    times = sorted(set([0.0] + [nearest(bars, t) for t in times[1:-1]] + [duration]))
    raw = []
    for a, b in zip(times, times[1:]):
        if b - a < 4.0 and raw:
            raw[-1]["end"] = b
        else:
            raw.append({"start": a, "end": b})
    # similarity of segments by their mean features -> clusters of "the same music"
    idx = lambda t: int(np.searchsorted(beats, t))
    means = [feat[:, idx(r["start"]):max(idx(r["start"]) + 1, idx(r["end"]))].mean(axis=1) for r in raw]
    means = [m / (np.linalg.norm(m) + 1e-9) for m in means]
    cluster = []
    for i, m in enumerate(means):
        for j in range(i):
            if float(m @ means[j]) > sim:
                cluster.append(cluster[j])
                break
        else:
            cluster.append(max(cluster, default=-1) + 1)
    hop = 512
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    t = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
    top = float(np.percentile(rms, 95)) or 1.0
    energy = [round(float(np.mean(rms[(t >= r["start"]) & (t < r["end"])]) / top), 3) if ((t >= r["start"]) & (t < r["end"])).any() else 0.5 for r in raw]
    for r, c in zip(raw, cluster):
        r["cluster"] = c
    return _finish(label_detected(raw, lines, energy), "audio")


def save(project_dir: Path, sm: dict) -> None:
    f = project_dir / "audio" / "songmap.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(sm, indent=2))
