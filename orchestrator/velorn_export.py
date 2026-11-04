"""Export the film as a Velorn project (Velorn: AI-native video editor, https://github.com/VelornLabs/velorn; its project is a folder with `project.comfystudio`, a JSON file, and `assets/`).

What lands in the project, so the film can be watched, re-cut and rendered in a real editor:
  Video 1     every shot in order (the clip, or the keyframe held for its length), with the app's trims applied non-destructively (trimStart/trimEnd: the full clip is still in the project)
  Dialogue    each approved speech line at its place, at the project's dialogue gain
  Effects     each shot's sound effect (and, if asked, the audio the video model made, linked to its picture)
  Music       each music placement (or the song that drives a music video), with its trim, fades and gain
  markers     one per shot (its title), so a shot can be found and sent back for regeneration
Track mute / solo and the per-track gains of the app's mix are carried over. Not carried over: the automatic ducking of music under dialogue and the loudness normalisation (Velorn has its own ducking).

The format was written from Velorn's own source (src/services/fileSystem.js, src/stores/timelineStore.js, assetsStore.js): the project is read as plain JSON, and what Velorn derives (posters, filmstrips, playback caches) is rebuilt by Velorn on demand, so it is left out.
A project folder is always NEW (never overwritten), so edits made in Velorn are never lost to a second export."""
from __future__ import annotations

import asyncio
import json
import math
import mimetypes
import random
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from . import media, timeline as tlm

if TYPE_CHECKING:  # pragma: no cover
    from .app import App
    from .store import Project

DEFAULT_HOME = "~/Velorn"
TRANSFORM = {"positionX": 0, "positionY": 0, "positionZ": 0, "scaleX": 100, "scaleY": 100, "scaleLinked": True, "rotation": 0, "rotationX": 0, "rotationY": 0, "perspective": 1200, "anchorX": 50, "anchorY": 50,
             "opacity": 100, "flipH": False, "flipV": False, "cropTop": 0, "cropBottom": 0, "cropLeft": 0, "cropRight": 0, "motionBlurEnabled": False, "motionBlurMode": "auto", "motionBlurSamples": 8,
             "motionBlurShutter": 180, "blendMode": "normal", "blur": 0}
VIDEO_COLOR, AUDIO_COLOR = "#7a6a9e", "#6B7280"
TRACKS = [("dialogue", "Dialogue"), ("sfx", "Sound effects"), ("music", "Music")]
FOLDERS = {"video": "video", "audio": "audio", "image": "images"}


def iso(t: float | None = None) -> str:
    return datetime.fromtimestamp(t or time.time(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{int(((t or time.time()) % 1) * 1000):03d}Z"


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")[:60] or "item"


def new_folder(home: Path, name: str) -> Path:
    """`<home>/<name>`, or `<name> (2)`, (3)...: an existing project is never written into."""
    home.mkdir(parents=True, exist_ok=True)
    base = re.sub(r'[\\/:*?"<>|]+', "_", name).strip() or "Film"
    d, n = home / base, 2
    while d.exists():
        d = home / f"{base} ({n})"
        n += 1
    return d


def _ffprobe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)], capture_output=True, text=True)
    j = json.loads(out.stdout or "{}")
    info = {"duration": float((j.get("format") or {}).get("duration") or 0)}
    for s in j.get("streams", []):
        if s["codec_type"] == "video" and "width" not in info:
            num, _, den = (s.get("avg_frame_rate") or "0/1").partition("/")
            info.update(width=s["width"], height=s["height"], fps=round(float(num) / float(den or 1), 3) if float(den or 1) else None, videoCodec=s.get("codec_name"))
        if s["codec_type"] == "audio" and "audioCodec" not in info:
            info["audioCodec"] = s.get("codec_name")
    return info


class Builder:
    def __init__(self, p: "Project", folder: Path, fps: int, w: int, h: int, link: bool):
        self.p, self.dir, self.fps, self.w, self.h, self.link = p, folder, fps, w, h, link
        self.assets: dict[str, dict] = {}           # source path -> asset record
        self.clips: list[dict] = []
        self.counter = 0
        self.names: set[str] = set()
        self.t0 = int(time.time() * 1000)

    def _unique(self, kind: str, name: str) -> str:
        stem, ext = Path(name).stem, Path(name).suffix
        out, n = name, 2
        while (kind, out) in self.names:
            out = f"{stem}_{n}{ext}"
            n += 1
        self.names.add((kind, out))
        return out

    def asset(self, src: Path, kind: str, name: str, extra: dict | None = None) -> dict:
        key = str(src.resolve())
        if key in self.assets:
            return self.assets[key]
        fname = self._unique(kind, slug(Path(name).stem) + (src.suffix.lower() or ".bin"))
        dest_dir = self.dir / "assets" / FOLDERS[kind]
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / fname
        if self.link:
            try:
                dest.hardlink_to(src)
            except OSError:
                shutil.copy2(src, dest)
        else:
            shutil.copy2(src, dest)
        info = _ffprobe(dest) if kind in ("video", "audio") else {}
        if kind == "image":
            with Image.open(dest) as im:
                info = {"width": im.width, "height": im.height}
        aid = f"asset_{self.t0 + len(self.assets)}_{random.randbytes(5).hex()[:9]}"
        rec = {"id": aid, "createdAt": iso(), "name": fname, "type": kind, "path": f"assets/{FOLDERS[kind]}/{fname}", "absolutePath": str(dest), "imported": iso(), "size": dest.stat().st_size,
               "mimeType": mimetypes.guess_type(fname)[0] or ("video/mp4" if kind == "video" else "audio/wav" if kind == "audio" else "image/png"),
               "duration": round(info["duration"], 6) if kind != "image" else None, "width": info.get("width"), "height": info.get("height"), "fps": info.get("fps") if kind == "video" else None,
               "videoCodec": info.get("videoCodec"), "audioCodec": info.get("audioCodec"), "isImported": True, "url": None, "folderId": None, "sourceTool": "orchestrator_export",
               "settings": {"sourcePath": str(src), **({"duration": round(info["duration"], 6), "fps": info.get("fps")} if kind != "image" else {})}}
        if kind == "video":
            rec.update(hasAudio=bool(info.get("audioCodec")), audioEnabled=bool(info.get("audioCodec")))
        if kind == "audio":
            rec["hasAudio"] = True
        if extra:
            rec.update(extra)
        self.assets[key] = rec
        return rec

    def clip(self, track: str, asset: dict, name: str, start: float, duration: float, trim_start: float = 0.0, gain_db: float | None = None, fade_in: float = 0.0, fade_out: float = 0.0,
             link: str | None = None, color: str | None = None, as_audio: bool = False) -> dict:
        self.counter += 1
        kind = "audio" if as_audio else asset["type"]
        src_dur = asset["duration"]
        url = "file://" + asset["absolutePath"]
        c = {"id": f"clip-{self.counter}", "trackId": track, "assetId": asset["id"], "name": name, "startTime": round(start, 6), "duration": round(duration, 6), "sourceDuration": src_dur,
             "trimStart": round(trim_start, 6), "trimEnd": round(trim_start + duration, 6), "sourceFps": asset.get("fps"), "timelineFps": self.fps, "sourceTimeScale": 1, "speed": 1, "reverse": False,
             "color": color or (AUDIO_COLOR if kind == "audio" else VIDEO_COLOR), "type": kind, "enabled": True, "url": url, "thumbnail": url, "transform": dict(TRANSFORM)}
        if kind == "audio":
            c.update(gainDb=round(gain_db or 0.0, 2), fadeIn=round(fade_in, 3), fadeOut=round(fade_out, 3))
        else:
            c["compositeLowerLayers"] = "auto"
        if link:
            c["linkGroupId"] = link
        self.clips.append(c)
        return c


async def build(app: "App", p: "Project", home: str | Path | None = None, name: str | None = None, model_audio: bool | None = None, link: bool = False, use_master: bool | None = None) -> dict:
    """Write the Velorn project folder. Returns {path, project_file, name, shots, assets, clips, seconds, notes}."""
    notes: list[str] = []
    shots = sorted(p.data["shots"], key=lambda s: s["order"])
    if not shots or not any(tlm.shot_source(p, s)[0] for s in shots):
        raise ValueError("there is nothing to export yet: no shot has a clip or a keyframe")
    fps = int(p.data["settings"].get("fps", 24) or 24)
    w, h = p.canvas()
    if use_master is None:
        use_master = app.cfg.final_audio == "master" or (app.cfg.final_audio == "auto" and bool(p.master_audio()) and all(s.get("audio_start") is not None for s in shots))
    a = tlm.audio_state(p)
    if model_audio is None:
        model_audio = bool(a.get("keep_model_audio"))
    title = (name or p.data.get("plan", {}).get("title") or p.data.get("title") or p.id).strip()
    folder = new_folder(Path(home or getattr(app.cfg, "velorn_dir", None) or DEFAULT_HOME).expanduser(), title)
    for sub in ("assets", "autosave", "cache", "renders", "thumbnails"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    b = Builder(p, folder, fps, w, h, link)
    loop = asyncio.get_running_loop()
    tracks = [{"id": "video-1", "name": "Video 1", "type": "video", "muted": False, "locked": False, "visible": True}]
    active = tlm.enabled_tracks(a)
    audio_tracks = {k: {"id": f"audio-{i + 1}", "name": label, "type": "audio", "channels": "stereo", "muted": k not in active, "locked": False, "visible": True} for i, (k, label) in enumerate(TRACKS)}
    tracks += list(audio_tracks.values())
    if model_audio:
        audio_tracks["model"] = {"id": f"audio-{len(TRACKS) + 1}", "name": "Video model audio", "type": "audio", "channels": "stereo", "muted": False, "locked": False, "visible": True}
        tracks.append(audio_tracks["model"])
    gains = a["gains_db"]

    # ---- picture, in order
    t_frames = 0
    starts: dict[str, float] = {}
    lengths: dict[str, float] = {}
    markers = []
    for s in shots:
        src, still = tlm.shot_source(p, s)
        if not src or not p.abs(src).exists():
            notes.append(f"{s['id']} has no picture yet and was left out")
            continue
        label = f"{s['id']} · {s.get('title') or ''}".strip(" ·")
        start = t_frames / fps
        starts[s["id"]] = start
        if still:
            length = float(s.get("duration") or 3.0)
            asset = await loop.run_in_executor(None, lambda: b.asset(p.abs(src), "image", f"{s['id']}_{slug(s.get('title') or 'keyframe')}"))
            n_frames = max(1, int(length * fps + 1e-6))
            b.clip("video-1", asset, label, start, n_frames / fps, 0.0)
        else:
            asset = await loop.run_in_executor(None, lambda: b.asset(p.abs(src), "video", f"{s['id']}_{slug(s.get('title') or 'clip')}"))
            tr = s.get("trim")
            ts, te = (float(tr[0]), float(tr[1])) if tr else (0.0, float(asset["duration"]))
            te = min(te, float(asset["duration"]))
            n_frames = max(1, int((te - ts) * fps + 1e-6))
            length = n_frames / fps
            c = b.clip("video-1", asset, label, start, length, ts, link=(f"link-{s['id']}-{b.t0}" if model_audio and asset.get("hasAudio") else None))
            if model_audio and asset.get("hasAudio"):
                b.clip(audio_tracks["model"]["id"], asset, label, start, length, ts, gain_db=gains.get("sfx", 0.0), fade_in=0.012, fade_out=0.012, link=c["linkGroupId"], as_audio=True)
        lengths[s["id"]] = n_frames / fps
        t_frames += n_frames
        markers.append({"id": f"marker-{len(markers) + 1}", "time": round(start, 4), "label": label, "color": "#4f8cff"})
    total = t_frames / fps

    # ---- sound, from the same timeline the app's mix is built from
    tl = tlm.build_timeline(p, lengths, use_master)
    for s in tl["shots"]:
        if s["id"] not in starts:
            continue
        base = starts[s["id"]]
        for d in s["dialogue"]:
            f = p.abs(d["file"])
            if not f.exists():
                notes.append(f"dialogue line {d.get('line')} is missing its audio file")
                continue
            asset = await loop.run_in_executor(None, lambda: b.asset(f, "audio", f"line_{int(d.get('line') or 0):03d}_{s['id']}"))
            dur = float(d.get("duration") or asset["duration"] or 0)
            b.clip(audio_tracks["dialogue"]["id"], asset, f"Line {d.get('line')} · {s['id']}", base + float(d["offset"]), dur, 0.0, gain_db=gains.get("dialogue", 0.0), fade_in=0.01, fade_out=0.02)
        raw_sfx = (p.shot(s["id"]) or {}).get("sfx")           # the timeline hides muted effects; here they are kept on a muted track so they can be switched on
        if raw_sfx and not s["sfx_muted"] and p.abs(raw_sfx).exists():
            asset = await loop.run_in_executor(None, lambda: b.asset(p.abs(raw_sfx), "audio", f"sfx_{s['id']}"))
            b.clip(audio_tracks["sfx"]["id"], asset, f"Effects · {s['id']}", base, min(float(asset["duration"] or 0), lengths[s["id"]]), 0.0, gain_db=gains.get("sfx", 0.0), fade_in=0.012, fade_out=0.03)
    for m in tl["music"]:
        f = p.abs(m["file"])
        if not f.exists():
            notes.append(f"music '{m.get('name') or m['file']}' is missing its file")
            continue
        asset = await loop.run_in_executor(None, lambda: b.asset(f, "audio", slug(m.get("name") or "music")))
        start, end = tlm.music_window(m, total)
        src_start = float(m.get("src_start") or 0.0)
        length = min(end - start, max(0.0, float(asset["duration"] or 0) - src_start))
        if length > 0.05:
            b.clip(audio_tracks["music"]["id"], asset, m.get("name") or "Music", start, length, src_start, gain_db=gains.get("music", 0.0) + float(m.get("gain_db") or 0.0),
                   fade_in=float(m.get("fade_in", 0.5)), fade_out=float(m.get("fade_out", 0.8)))
    if a.get("keep_model_audio") is False and not model_audio:
        notes.append("the video model's own sound is not included (the app's mix does not use it); re-export with model_audio to get it on its own track")
    notes.append("music is not ducked under dialogue and the loudness is not normalised: use Velorn's ducking and its export loudness")

    tid = f"timeline-{b.t0}"
    now_iso = iso()
    timeline = {"id": tid, "name": "Timeline 1", "color": None, "folderId": None, "created": now_iso, "modified": now_iso, "width": None, "height": None, "fps": None, "duration": round(total, 6), "zoom": 100,
                "tracks": tracks, "clips": b.clips, "transitions": [], "clipCounter": b.counter + 1, "transitionCounter": 1, "snappingEnabled": True, "snappingThreshold": 10, "rippleEditMode": False,
                "masterAudioVolume": 100, "masterAudioInserts": [], "markers": markers, "markerCounter": len(markers) + 1}
    project = {"name": folder.name, "version": "1.0", "created": now_iso, "modified": now_iso, "settings": {"width": w, "height": h, "fps": fps, "aspectRatio": f"{w}:{h}"}, "timelines": [timeline],
               "currentTimelineId": tid, "assets": list(b.assets.values()), "folders": [], "folderCounter": 1,
               "orchestratorExport": {"project": p.id, "title": title, "exported": now_iso, "shots": [{"id": s["id"], "title": s.get("title"), "start": round(starts.get(s["id"], 0), 4), "length": round(lengths.get(s["id"], 0), 4)} for s in shots if s["id"] in starts]}}
    pf = folder / "project.comfystudio"
    pf.write_text(json.dumps(project, indent=2))
    return {"path": str(folder), "project_file": str(pf), "name": folder.name, "shots": len(starts), "assets": len(b.assets), "clips": len(b.clips), "seconds": round(total, 2), "notes": notes}
