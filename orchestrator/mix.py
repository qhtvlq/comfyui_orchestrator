"""Mix and assembly (audio and assembly spec): ordinary code (ffmpeg and a timeline file), not a model.

  picture   every shot normalised to the project canvas WITHOUT its own sound, concatenated  -> output/stems/picture_no_audio.mp4
  stems     dialogue.wav / sfx.wav / music.wav, each time-aligned to the timeline and rendered once (cached)
  mix       dialogue first at the reference level, effects below it, music below both and ducked under dialogue (sidechain compression),
            a limiter, then two-pass loudness normalisation to the project's target (default -14 LUFS)
  preview   picture + mix -> output/preview.mp4 (the same render, kept as output/final.mp4 once the user approves)

Changing a gain, a mute or the loudness target only re-runs the final mix from the cached stems; changing one shot re-renders only what it touches.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Callable, TYPE_CHECKING

from . import media, timeline as tlm
from .store import Project

SR = 48000
FADE = tlm.CUT_FADE


# ====================================================================== pure filtergraph builders (tested without ffmpeg)
def _f(x: float) -> str:
    return f"{x:.4f}".rstrip("0").rstrip(".") or "0"


def stem_script(entries: list[dict]) -> str:
    """filter_complex for one stem. Input 0 is a silent base of the full length; inputs 1..N are the entries, each
    {path, delay, length, trim_start, fade_in, fade_out}: trimmed, faded, delayed to its place on the timeline, then mixed without level changes."""
    lines = ["[0:a]anull[a0]"]
    for i, e in enumerate(entries, 1):
        chain = [f"aformat=sample_fmts=fltp:channel_layouts=stereo", f"aresample={SR}"]
        ts = float(e.get("trim_start") or 0)
        length = float(e["length"])
        if ts > 0 or e.get("trim_len") is not None:
            chain.append(f"atrim=start={_f(ts)}:duration={_f(length)}")
            chain.append("asetpts=PTS-STARTPTS")
        fi, fo = float(e.get("fade_in", FADE)), float(e.get("fade_out", FADE))
        if fi > 0:
            chain.append(f"afade=t=in:st=0:d={_f(min(fi, length))}")
        if fo > 0:
            chain.append(f"afade=t=out:st={_f(max(0.0, length - fo))}:d={_f(min(fo, length))}")
        ms = max(0, round(float(e["delay"]) * 1000))
        chain.append(f"adelay={ms}|{ms}")
        lines.append(f"[{i}:a]{','.join(chain)}[a{i}]")
    ins = "".join(f"[a{i}]" for i in range(len(entries) + 1))
    lines.append(f"{ins}amix=inputs={len(entries) + 1}:normalize=0:duration=first:dropout_transition=0[out]")
    return ";\n".join(lines)


def final_script(have: dict[str, int], gains: dict[str, float], duck: dict, enabled: list[str]) -> str:
    """filter_complex for the final mix. `have` maps a track to its input index; only enabled tracks that exist are used.
    Music is ducked by the dialogue (sidechain) whenever both are present."""
    use = [t for t in tlm.TRACKS if t in have and t in enabled]
    if not use:
        raise ValueError("no audio tracks to mix")
    lines, outs = [], []
    duck_ok = "dialogue" in use and "music" in use
    for t in use:
        g = float(gains.get(t, 0.0))
        i = have[t]
        if t == "dialogue" and duck_ok:
            lines.append(f"[{i}:a]volume={_f(g)}dB,asplit=2[dlg][dlgsc]")
            outs.append("[dlg]")
        elif t == "music" and duck_ok:
            lines.append(f"[{i}:a]volume={_f(g)}dB[musraw]")
            lines.append(f"[musraw][dlgsc]sidechaincompress=threshold={_f(duck['threshold'])}:ratio={_f(duck['ratio'])}:attack={_f(duck['attack_ms'])}:release={_f(duck['release_ms'])}[mus]")
            outs.append("[mus]")
        else:
            lines.append(f"[{i}:a]volume={_f(g)}dB[{t[:3]}]")
            outs.append(f"[{t[:3]}]")
    lines.append(f"{''.join(outs)}amix=inputs={len(outs)}:normalize=0:duration=longest:dropout_transition=0,alimiter=limit=0.97:level=false[mixed]")
    return ";\n".join(lines)


def parse_loudnorm(stderr: str) -> dict:
    """The JSON block that ffmpeg's loudnorm filter prints (print_format=json)."""
    m = list(re.finditer(r"\{[^{}]*\}", stderr, re.S))
    if not m:
        raise ValueError("no loudnorm statistics in ffmpeg output")
    j = json.loads(m[-1].group(0))
    return {k: float(v) for k, v in j.items() if k != "normalization_type"}


def loudnorm_type(stderr: str) -> str:
    """'linear' (one static gain, dynamics untouched) or 'dynamic' (loudnorm lifts quiet passages, which would undo the ducking)."""
    m = list(re.finditer(r"\{[^{}]*\}", stderr, re.S))
    return json.loads(m[-1].group(0)).get("normalization_type", "") if m else ""


def norm_filter(target: float, measured: dict | None, tp: float = -1.5, lra: float = 11.0) -> str:
    base = f"loudnorm=I={_f(target)}:TP={_f(tp)}:LRA={_f(lra)}"
    if not measured:
        return base + ":print_format=json"
    return (base + f":measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}"
            f":offset={measured['target_offset']}:linear=true:print_format=json")


# ====================================================================== ffmpeg plumbing
async def _ff(*args: str, timeout: float = 1800) -> str:
    rc, out, err = await media._run("ffmpeg", "-y", "-hide_banner", "-nostats", "-v", "info", *args, timeout=timeout)
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed: {err[-600:]}")
    return err


def _key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _sig(path: Path) -> list:
    try:
        st = path.stat()
        return [str(path), st.st_size, int(st.st_mtime)]
    except OSError:
        return [str(path), None, None]


class Cache:
    """Render cache: a stem or picture is rebuilt only when the key of its inputs changes."""
    def __init__(self, path: Path):
        self.path = path
        try:
            self.d = json.loads(path.read_text())
        except Exception:
            self.d = {}

    def fresh(self, name: str, key: str, dest: Path) -> bool:
        return self.d.get(name) == key and dest.exists()

    def set(self, name: str, key: str) -> None:
        self.d[name] = key
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.d))


# ====================================================================== picture
async def render_picture(p: Project, shots: list[dict], w: int, h: int, fps: int, cache: Cache, emit: Callable) -> tuple[Path, dict[str, float]]:
    """Every shot normalised without sound and concatenated. Returns (file, {shot id: measured length})."""
    pic_dir = p.dir / "output" / "picture"
    pic_dir.mkdir(parents=True, exist_ok=True)
    lengths: dict[str, float] = {}
    files: list[Path] = []
    for s in shots:
        if not s["video"]:
            continue
        src = p.abs(s["video"])
        dest = pic_dir / f"{s['id']}.mp4"
        key = _key(_sig(src), s["trim"], w, h, fps, s["length"] if s["still"] else None, s["still"])
        if not cache.fresh(f"picture:{s['id']}", key, dest):
            emit("log", msg=f"picture: {s['id']}", level="info")
            await media.normalize_clip(src, dest, w, h, fps, s["length"] if s["still"] else None, s["still"], tuple(s["trim"]) if s["trim"] else None, audio=False)
            cache.set(f"picture:{s['id']}", key)
        lengths[s["id"]] = (await media.probe(dest))["duration"]
        files.append(dest)
    if not files:
        raise RuntimeError("no shot has a picture yet")
    out = p.dir / "output" / "stems" / "picture_no_audio.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    key = _key([_sig(f) for f in files])
    if not cache.fresh("picture:all", key, out):
        lst = out.with_suffix(".txt")
        lst.write_text("".join(f"file '{f.resolve()}'\n" for f in files))
        await _ff("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out))
        lst.unlink(missing_ok=True)
        cache.set("picture:all", key)
    return out, lengths


# ====================================================================== stems
async def _dur(path: Path) -> float:
    return (await media.probe(path))["duration"]


async def collect_entries(p: Project, tl: dict) -> dict[str, list[dict]]:
    """The placed audio of each track, ready for stem_script (lengths probed from the files)."""
    ent: dict[str, list[dict]] = {"dialogue": [], "sfx": [], "music": []}
    total = tl["total"]
    for s in tl["shots"]:
        for d in s["dialogue"]:
            f = p.abs(d["file"])
            if f.exists():
                ent["dialogue"].append({"path": f, "delay": s["start"] + d["offset"], "length": float(d.get("duration") or await _dur(f)), "fade_in": 0.01, "fade_out": 0.02})
        if tl["settings"].get("keep_model_audio") and not s["still"] and s["video"] and p.abs(s["video"]).exists() and (await media.probe(p.abs(s["video"]))).get("has_audio"):
            tr = s["trim"] or [0.0, s["length"]]
            ent["sfx"].append({"path": p.abs(s["video"]), "delay": s["start"], "length": s["length"], "trim_start": tr[0], "trim_len": s["length"], "fade_in": FADE, "fade_out": FADE})
        if s["sfx"] and not s["sfx_muted"] and p.abs(s["sfx"]).exists():
            f = p.abs(s["sfx"])
            ent["sfx"].append({"path": f, "delay": s["start"], "length": min(await _dur(f), s["length"]), "trim_len": s["length"], "fade_in": FADE, "fade_out": 0.03})
    for m in tl["music"]:
        f = p.abs(m["file"])
        if not f.exists():
            continue
        start, end = tlm.music_window(m, total)
        src = float(m.get("src_start") or 0)
        length = min(end - start, max(0.0, await _dur(f) - src))
        if length > 0.05:
            ent["music"].append({"path": f, "delay": start, "length": length, "trim_start": src, "trim_len": length, "fade_in": float(m.get("fade_in", 0.5)), "fade_out": float(m.get("fade_out", 0.8))})
    return ent


async def render_stems(p: Project, tl: dict, cache: Cache, emit: Callable) -> dict[str, Path]:
    ents = await collect_entries(p, tl)
    out_dir = p.dir / "output" / "stems"
    out_dir.mkdir(parents=True, exist_ok=True)
    done: dict[str, Path] = {}
    for track, entries in ents.items():
        dest = out_dir / f"{track}.wav"
        if not entries:
            dest.unlink(missing_ok=True)
            continue
        key = _key(track, tl["total"], [(_sig(e["path"]), e["delay"], e["length"], e.get("trim_start"), e["fade_in"], e["fade_out"]) for e in entries])
        if not cache.fresh(f"stem:{track}", key, dest):
            emit("log", msg=f"rendering the {track} stem", level="info")
            script = out_dir / f"{track}.filter"
            script.write_text(stem_script(entries))
            args = ["-f", "lavfi", "-t", _f(tl["total"]), "-i", f"anullsrc=r={SR}:cl=stereo"]
            for e in entries:
                args += ["-i", str(e["path"])]
            await _ff(*args, "-filter_complex_script", str(script), "-map", "[out]", "-c:a", "pcm_f32le", "-ar", str(SR), str(dest))
            script.unlink(missing_ok=True)
            cache.set(f"stem:{track}", key)
        done[track] = dest
    return done


# ====================================================================== final mix
async def final_mix(p: Project, tl: dict, stems: dict[str, Path], a: dict, emit: Callable) -> tuple[Path, dict]:
    """Stems -> mix.wav (levels, ducking, limiter, two-pass loudness). Returns (file, loudness stats)."""
    out_dir = p.dir / "output" / "stems"
    mix = out_dir / "mix.wav"
    enabled = tlm.enabled_tracks(a)
    use = [t for t in tlm.TRACKS if t in stems and t in enabled]
    if not use:                                                    # nothing to hear: a silent track so the file still plays everywhere
        await _ff("-f", "lavfi", "-t", _f(tl["total"]), "-i", f"anullsrc=r={SR}:cl=stereo", "-c:a", "pcm_f32le", str(mix))
        return mix, {"silent": True, "input_i": None, "output_i": None, "output_tp": None}
    have = {t: i for i, t in enumerate(use)}
    script = out_dir / "final.filter"
    script.write_text(final_script(have, a["gains_db"], a["duck"], enabled))
    inputs: list[str] = []
    for t in use:
        inputs += ["-i", str(stems[t])]
    pre = out_dir / "premix.wav"
    await _ff(*inputs, "-filter_complex_script", str(script), "-map", "[mixed]", "-c:a", "pcm_f32le", "-ar", str(SR), str(pre))
    script.unlink(missing_ok=True)
    target = float(a["loudness_lufs"])
    first = parse_loudnorm(await _ff("-i", str(pre), "-af", norm_filter(target, None), "-f", "null", "-"))
    if first.get("input_i", -70) < -60:                           # effectively silent: do not boost noise
        mix.write_bytes(pre.read_bytes())
        pre.unlink(missing_ok=True)
        return mix, {"silent": True, "input_i": first.get("input_i"), "output_i": first.get("input_i"), "output_tp": first.get("input_tp")}
    err = await _ff("-i", str(pre), "-af", norm_filter(target, first) + f",aresample={SR}", "-c:a", "pcm_f32le", str(mix))
    if loudnorm_type(err) != "linear":
        # loudnorm fell back to dynamic mode (it does when one static gain would break the true-peak limit); that flattens the ducking, so use the same measurement with a
        # static gain and a true-peak limiter instead
        await _ff("-i", str(pre), "-af", f"volume={_f(target - first['input_i'])}dB,alimiter=limit=0.84:level=false", "-c:a", "pcm_f32le", str(mix))
    pre.unlink(missing_ok=True)
    # verify what we actually wrote and nudge it onto the target (linear loudnorm can land a LU or so off on short or tonal material); a true-peak limiter keeps it from clipping
    got = parse_loudnorm(await _ff("-i", str(mix), "-af", norm_filter(target, None), "-f", "null", "-"))
    if abs(target - got["input_i"]) > 0.25:
        fix = out_dir / "mix_fix.wav"
        await _ff("-i", str(mix), "-af", f"volume={_f(target - got['input_i'])}dB,alimiter=limit=0.84:level=false", "-c:a", "pcm_f32le", str(fix))
        fix.replace(mix)
        got = parse_loudnorm(await _ff("-i", str(mix), "-af", norm_filter(target, None), "-f", "null", "-"))
    return mix, {"silent": False, "input_i": first["input_i"], "input_tp": first["input_tp"], "output_i": got["input_i"], "output_tp": got["input_tp"], "target": target}


async def silent_spans(path: Path, noise_db: float = -50.0, min_s: float = 0.8) -> list[tuple[float, float]]:
    err = await _ff("-i", str(path), "-af", f"silencedetect=noise={noise_db}dB:d={min_s}", "-f", "null", "-")
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    if len(starts) > len(ends):
        ends.append(1e9)
    return list(zip(starts, ends))


def check_mix(p: Project, tl: dict, loud: dict, preview_len: float, silent: list[tuple[float, float]], has_audio: bool, tol_len: float = 0.25, tol_lufs: float = 1.2) -> list[dict]:
    """The loudness / length / clipping / audio-presence half of the automatic checks (no model)."""
    out = [{"check": "length_matches_timeline", "ok": abs(preview_len - tl["total"]) <= tol_len, "detail": f"preview {preview_len:.2f}s, timeline {tl['total']:.2f}s"}]
    if not has_audio:
        out.append({"check": "audio_present", "ok": True, "detail": "the project has no audio sources (no dialogue, effects or music), so the movie is silent"})
        return out
    if loud.get("silent"):
        out.append({"check": "loudness_in_tolerance", "ok": False, "detail": "the mix is silent: every track is muted or empty"})
    else:
        out.append({"check": "loudness_in_tolerance", "ok": abs(loud["output_i"] - loud["target"]) <= tol_lufs, "detail": f"{loud['output_i']:.1f} LUFS (target {loud['target']:.1f})"})
        out.append({"check": "no_clipping", "ok": loud["output_tp"] <= -0.1, "detail": f"true peak {loud['output_tp']:.1f} dBTP"})
    quiet = []
    for s in tl["shots"]:
        a0, a1 = s["start"], s["start"] + s["length"]
        if any(b >= a1 - 0.05 and a <= a0 + 0.05 for a, b in silent) and s["length"] >= 1.0:
            quiet.append(s["id"])
    out.append({"check": "no_shot_without_audio", "ok": not quiet, "detail": ("silent through the whole shot: " + ", ".join(quiet)) if quiet else "every shot has sound", "shots": quiet})
    return out


# ====================================================================== the whole render
async def render(p: Project, use_master: bool = False, emit: Callable = lambda *a, **k: None, final: bool = False) -> dict:
    """timeline.json -> picture + stems + mix -> output/preview.mp4 (and output/final.mp4 when `final`). Returns a report with the automatic checks."""
    a = tlm.audio_state(p)
    cache = Cache(p.dir / "output" / "stems" / "cache.json")
    w, h = p.canvas()
    fps = int(p.data["settings"].get("fps", 24))
    tl0 = tlm.build_timeline(p, None, use_master)
    emit("log", msg="building the picture", level="info")
    pic, lengths = await render_picture(p, tl0["shots"], w, h, fps, cache, emit)
    tl = tlm.build_timeline(p, lengths, use_master)         # starts and lengths from the real clips
    tlm.save(p, tl)
    stems = await render_stems(p, tl, cache, emit)
    emit("log", msg="mixing", level="info")
    mix, loud = await final_mix(p, tl, stems, a, emit)
    preview = p.dir / "output" / "preview.mp4"
    await _ff("-i", str(pic), "-i", str(mix), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(preview))
    plen = (await media.probe(preview))["duration"]
    has_audio = bool(stems)
    checks = tlm.check_timeline(p, tl, lambda rel: p.abs(rel).exists()) + check_mix(p, tl, loud, plen, await silent_spans(mix) if has_audio and not loud.get("silent") else [], has_audio)
    rep = {"preview": "output/preview.mp4", "stems": {t: f"output/stems/{t}.wav" for t in stems}, "mix": "output/stems/mix.wav", "picture": "output/stems/picture_no_audio.mp4",
           "loudness": loud, "length": round(plen, 3), "checks": checks, "ok": all(c["ok"] for c in checks), "built": __import__("time").time()}
    a["preview"] = rep
    if final:
        (p.dir / "output" / "final.mp4").write_bytes(preview.read_bytes())
        p.data["final"] = "output/final.mp4"
        p.data["final_t"] = rep["built"]
    p.save()
    emit("preview", file=rep["preview"])
    return rep
