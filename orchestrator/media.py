"""ffmpeg / PIL helpers: probing, frame sampling for the VLM, thumbnails and final assembly."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import shutil
from pathlib import Path

from PIL import Image, ImageOps


async def _run(*args: str, timeout: float = 600) -> tuple[int, str, str]:
    p = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(p.communicate(), timeout)
    except asyncio.TimeoutError:
        p.kill()
        raise
    return p.returncode, out.decode(errors="replace"), err.decode(errors="replace")


async def probe(path: Path) -> dict:
    rc, out, err = await _run("ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path))
    if rc != 0:
        raise RuntimeError(f"ffprobe failed: {err[-300:]}")
    j = json.loads(out)
    info = {"duration": float(j.get("format", {}).get("duration") or 0)}
    for s in j.get("streams", []):
        if s["codec_type"] == "video" and "width" not in info:
            info.update(width=s["width"], height=s["height"])
            num, _, den = (s.get("avg_frame_rate") or "0/1").partition("/")
            info["fps"] = round(float(num) / float(den or 1), 2) if float(den or 1) else 0
        if s["codec_type"] == "audio":
            info["has_audio"] = True
    return info


def image_info(path: Path) -> dict:
    with Image.open(path) as im:
        return {"width": im.width, "height": im.height}


def encode_image(path: Path, max_side: int = 768, quality: int = 88) -> str:
    """Base64 JPEG, downscaled — what Ollama's `images` field expects."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


async def sample_frames(video: Path, out_dir: Path, n: int = 5, max_side: int = 768) -> list[Path]:
    """Evenly spaced frames (skipping the very first/last frame, which are often atypical)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = (await probe(video))["duration"] or 1.0
    frames = []
    for i in range(n):
        t = dur * (i + 0.5) / n
        dest = out_dir / f"{video.stem}_f{i}.jpg"
        rc, _, err = await _run("ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                                "-vf", f"scale='min({max_side},iw)':-2", "-q:v", "3", str(dest))
        if rc == 0 and dest.exists():
            frames.append(dest)
    return frames


async def sample_frames_labeled(video: Path, out_dir: Path, mid: int = 4, max_side: int = 896) -> tuple[list[tuple[Path, float]], float]:
    """First frame, last frame and `mid` evenly spaced frames between them (+1 per extra 2 s beyond 5 s), with timestamps."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = (await probe(video))["duration"] or 1.0
    if dur > 5:
        mid += int((dur - 5) // 2) + 1
    times = [0.0] + [dur * (i + 1) / (mid + 1) for i in range(mid)] + [max(0.0, dur - 0.08)]
    frames = []
    for i, t in enumerate(times):
        dest = out_dir / f"{video.stem}_t{i:02d}.jpg"
        rc, _, _ = await _run("ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                              "-vf", f"scale='min({max_side},iw)':-2", "-q:v", "2", str(dest))
        if rc == 0 and dest.exists():
            frames.append((dest, round(t, 2)))
    return frames, dur


def crop_upscale(src: Path, bbox1000: list[int], dest: Path, target: int = 896, pad: float = 0.12) -> Path | None:
    """Crop a region given as 0-1000 relative [x1,y1,x2,y2] (with padding) and resize its long side to `target`."""
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        x1, y1, x2, y2 = [max(0, min(1000, int(v))) for v in bbox1000]
        if x2 <= x1 or y2 <= y1:
            return None
        bw, bh = (x2 - x1) / 1000 * w, (y2 - y1) / 1000 * h
        box = (max(0, x1 / 1000 * w - bw * pad), max(0, y1 / 1000 * h - bh * pad),
               min(w, x2 / 1000 * w + bw * pad), min(h, y2 / 1000 * h + bh * pad))
        crop = im.crop(tuple(int(v) for v in box))
        if crop.width < 32 or crop.height < 32:
            return None
        k = target / max(crop.size)
        crop = crop.resize((max(1, int(crop.width * k)), max(1, int(crop.height * k))), Image.LANCZOS)
        dest.parent.mkdir(parents=True, exist_ok=True)
        crop.save(dest, "JPEG", quality=92)
    return dest


async def extract_audio(video: Path, dest: Path) -> Path | None:
    rc, _, _ = await _run("ffmpeg", "-y", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(dest))
    return dest if rc == 0 and dest.exists() and dest.stat().st_size > 1000 else None


async def make_thumb(video_or_image: Path, dest: Path, max_side: int = 480) -> Path | None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if video_or_image.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        with Image.open(video_or_image) as im:
            im = im.convert("RGB")
            im.thumbnail((max_side, max_side))
            im.save(dest, "JPEG", quality=85)
        return dest
    rc, _, _ = await _run("ffmpeg", "-y", "-v", "error", "-ss", "0.3", "-i", str(video_or_image), "-frames:v", "1",
                          "-vf", f"scale='min({max_side},iw)':-2", str(dest))
    return dest if rc == 0 and dest.exists() else None


async def normalize_clip(src: Path, dest: Path, w: int, h: int, fps: int, duration: float | None, is_image: bool, trim: tuple[float, float] | None = None, audio: bool = True) -> Path:
    """Re-encode one shot to the project's canvas so every clip can be concatenated losslessly.
    audio=False writes a picture-only file (the mix step builds all sound itself, so the video model's own audio is not carried along)."""
    vf = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,fps={fps},format=yuv420p"
    if is_image:
        args = ["ffmpeg", "-y", "-v", "error", "-loop", "1", "-framerate", str(fps), "-i", str(src)]
        if audio:
            args += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        args += ["-t", f"{duration or 3:.3f}", "-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", "18"]
        args += ["-c:a", "aac", "-shortest"] if audio else ["-an"]
        args += [str(dest)]
    else:
        has_audio = audio and (await probe(src)).get("has_audio", False)
        args = ["ffmpeg", "-y", "-v", "error"] + (["-ss", f"{trim[0]:.3f}"] if trim else []) + ["-i", str(src)]
        if trim and trim[1] > trim[0]:
            duration = trim[1] - trim[0]      # trimming never touches the original file: only this assembled copy is shorter
        if audio and not has_audio:
            args += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        if duration:
            args += ["-t", f"{duration:.3f}", ]
        args += ["-vf", vf, "-map", "0:v:0"]
        if audio:
            args += ["-map", "0:a:0" if has_audio else "1:a:0", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-shortest"]
        else:
            args += ["-an"]
        args += ["-c:v", "libx264", "-preset", "fast", "-crf", "18", str(dest)]
    rc, _, err = await _run(*args)
    if rc != 0:
        raise RuntimeError(f"ffmpeg normalize failed: {err[-400:]}")
    return dest


async def concat(clips: list[Path], dest: Path, master_audio: Path | None = None, audio_offset: float = 0.0) -> Path:
    lst = dest.with_suffix(".txt")
    lst.write_text("".join(f"file '{c.resolve()}'\n" for c in clips))
    if master_audio:
        silent = dest.with_name(dest.stem + "_noaudio.mp4")
        rc, _, err = await _run("ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-an", "-c:v", "copy", str(silent))
        if rc != 0:
            raise RuntimeError(f"ffmpeg concat failed: {err[-400:]}")
        rc, _, err = await _run("ffmpeg", "-y", "-v", "error", "-i", str(silent), "-ss", f"{audio_offset:.3f}", "-i", str(master_audio),
                                "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(dest))
        silent.unlink(missing_ok=True)
    else:
        rc, _, err = await _run("ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(dest))
    lst.unlink(missing_ok=True)
    if rc != 0:
        raise RuntimeError(f"ffmpeg concat failed: {err[-400:]}")
    return dest


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
