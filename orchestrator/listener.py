"""The listener (audio and assembly spec): a small toolkit of specialist tools, each with one job. Qwen reads their results; it does not listen
(the installed Qwen build has no audio input). Each tool produces *evidence* for Qwen or the user, not a verdict: even the best open lyrics pipeline
gets roughly one word in five wrong, so the transcript editor stays essential and low-confidence words are highlighted, never silently dropped.

  classify        a cheap signal check (speech / singing / mixed); the user can correct the label at intake
  transcribe      faster-whisper with word timestamps, always with condition_on_previous_text=False to avoid repetition loops. large-v3 by default. The spec's
                  published benchmark favours large-v2 for lyrics, but on the user's own song (scored against the lyrics she wrote) large-v3 was clearly better:
                  20% vs 32% word error. When the lyrics are known both models are run and the better alignment wins
  song pipeline   a vocal separator (HTDemucs) is used ONLY to find where the singing is; the ORIGINAL mix is transcribed region by region
  align_known     when the text is known (the user's lyrics, the writing pipeline's dialogue) skip transcription and align the known words to the audio, flagging divergences
"""
from __future__ import annotations

import asyncio
import difflib
import gc
import re
import subprocess
from pathlib import Path
from typing import Callable

LOW_CONF = 0.55
HF = Path.home() / ".cache" / "huggingface" / "hub"


# ====================================================================== text helpers
def norm_word(w: str) -> str:
    return re.sub(r"[^a-z0-9']+", "", w.lower().replace("’", "'"))


def tokens(text: str) -> list[str]:
    return [t for t in (norm_word(x) for x in text.split()) if t]


def wer(ref: str, hyp: str) -> float:
    """Word error rate of `hyp` against `ref` (case and punctuation ignored)."""
    from rapidfuzz.distance import Levenshtein
    r, h = tokens(ref), tokens(hyp)
    return Levenshtein.distance(r, h) / max(1, len(r))


# ====================================================================== classification
def classify(path: Path) -> dict:
    """speech | singing | mixed from signal evidence only. Music has a steady pulse and long sustained pitched notes; speech has neither.
    Returns {kind, evidence: {...}}; the user can correct the label."""
    import librosa
    import numpy as np
    y, sr = librosa.load(str(path), sr=16000, mono=True, duration=240)
    if len(y) < sr:
        return {"kind": "speech", "evidence": {"note": "very short clip"}}
    onset = librosa.onset.onset_strength(y=y, sr=sr)
    pulse = librosa.beat.plp(onset_envelope=onset, sr=sr)
    pulse_clarity = float(np.mean(pulse))
    ac = librosa.autocorrelate(onset - onset.mean())
    ac = ac / (ac[0] + 1e-9)
    lo, hi = int(0.25 * sr / 512), int(1.0 * sr / 512)          # beat periods between 0.25 s and 1 s
    periodicity = float(np.max(ac[lo:hi])) if hi < len(ac) else 0.0
    f0, voiced, _ = librosa.pyin(y[: sr * 90], fmin=70, fmax=800, sr=sr, frame_length=1024)
    v = ~np.isnan(f0)
    st = 12 * np.log2(np.where(v, f0, 1.0) / 100.0)
    steady = v[1:] & v[:-1] & (np.abs(np.diff(st)) < 0.4)
    sustained = float(steady.sum() / max(1, v.sum()))             # share of voiced frames that hold their pitch (sung notes)
    flat = float(np.median(librosa.feature.spectral_flatness(y=y)))
    ev = {"periodicity": round(periodicity, 3), "pulse_clarity": round(pulse_clarity, 3), "sustained_pitch": round(sustained, 3), "flatness": round(flat, 4)}
    # The beat is what separates them: measured 0.57 on a rockabilly song, 0.09 on synthetic speech. Pitch steadiness does NOT discriminate (synthetic voices hold pitch
    # as steadily as singers: 0.81 vs 0.78), so it is reported as evidence but not used. A speech voice over music lands in between -> "mixed". The user can correct the label.
    kind = "singing" if periodicity > 0.30 else "speech" if periodicity < 0.18 else "mixed"
    return {"kind": kind, "evidence": ev}


# ====================================================================== whisper
_models: dict[str, object] = {}


def available_models() -> dict[str, bool]:
    return {m: any((HF / f"models--Systran--faster-whisper-{m}").glob("snapshots/*/model.bin")) for m in ("large-v3", "large-v2", "small", "base")}


def pick_model(kind: str, want: str | None = None) -> tuple[str, str | None]:
    """(model, notice). large-v3 first for everything: measured on the user's song it beat large-v2 (20.2% vs 32.0% word error against the known lyrics),
    contrary to the published benchmark in the spec (27.9% v2 vs 32.6% v3), so the published ranking is not assumed."""
    have = available_models()
    if want and have.get(want):
        return want, None
    for m in ("large-v3", "large-v2", "small", "base"):
        if have[m]:
            return m, None if m.startswith("large") else f"only the {m} model is installed: accuracy will be lower"
    raise RuntimeError("no faster-whisper model is installed")


def _load(name: str):
    from faster_whisper import WhisperModel
    if name not in _models:
        unload()
        _models[name] = WhisperModel(name, device="cuda", compute_type="float16")
    return _models[name]


def unload() -> None:
    _models.clear()
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def _segments_to_lines(segs) -> list[dict]:
    lines = []
    for s in segs:
        words = [{"w": w.word.strip(), "start": round(w.start, 2), "end": round(w.end, 2), "conf": round(float(w.probability), 2)} for w in (s.words or []) if w.word.strip()]
        if not words:
            continue
        lines.append({"start": words[0]["start"], "end": words[-1]["end"], "text": " ".join(w["w"] for w in words), "words": words})
    return lines


def transcribe(path: Path, kind: str = "speech", model: str | None = None, language: str | None = None, regions: list[tuple[float, float]] | None = None,
               prompt: str | None = None) -> dict:
    """Blocking (run it in a thread). Returns {lines, model, language}. `regions` restricts decoding to those time ranges (the song pipeline's vocal regions)."""
    name, notice = pick_model(kind, model)
    m = _load(name)
    kw = dict(word_timestamps=True, beam_size=5, condition_on_previous_text=False, vad_filter=regions is None, language=language, initial_prompt=prompt,
              temperature=[0.0, 0.2, 0.4], no_speech_threshold=0.5 if kind == "speech" else 0.35, compression_ratio_threshold=2.4)
    if regions:
        kw["clip_timestamps"] = [t for r in regions for t in r]
    segs, info = m.transcribe(str(path), **kw)
    return {"lines": _segments_to_lines(list(segs)), "model": name, "language": info.language, "notice": notice}


# ====================================================================== the song pipeline
def separation_device() -> str:
    """"cuda" when this torch build can really run kernels on the GPU, else "cpu". torch.cuda.is_available() says True on a GPU the build predates (torch 2.1 + cu121 on the RTX 5090:
    sm_120), and the first kernel then fails with "no kernel image is available", so try one tiny operation."""
    import torch
    if torch.cuda.is_available():
        try:
            (torch.zeros(8, device="cuda") + 1).sum().item()
            return "cuda"
        except RuntimeError:
            pass
    return "cpu"


def separate_vocals(path: Path, out_dir: Path) -> Path:
    """HTDemucs vocal stem. Used only to find where the singing is (and as a second opinion): the original mix is what gets transcribed.
    Runs on the GPU when this torch can use it and on the CPU otherwise (slower, same result). Tensors move to and from numpy through torchnp.py: torch 2.1 has no numpy bridge under numpy 2."""
    import soundfile as sf
    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    from .torchnp import to_numpy, to_tensor
    dev = separation_device()
    print(f"[listener] vocal separation on {dev}" + ("" if dev == "cuda" else " (this torch build cannot run on the GPU: slower)"), flush=True)
    model = get_model("htdemucs").to(dev).eval()
    data, sr = sf.read(str(path), always_2d=True, dtype="float32")        # soundfile: torchaudio.load needs the torchcodec package in this torch build
    wav = to_tensor(data.T)
    wav = torchaudio.functional.resample(wav, sr, model.samplerate)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    ref = wav.mean(0)
    x = ((wav - ref.mean()) / (ref.std() + 1e-8))[None].to(dev)
    with torch.no_grad():
        out = apply_model(model, x, split=True, overlap=0.25, device=dev)[0]
    vocals = out[model.sources.index("vocals")] * (ref.std() + 1e-8) + ref.mean()
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "vocals.wav"
    sf.write(str(dest), to_numpy(vocals).T, model.samplerate)
    del model, out, x
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return dest


def vocal_regions(vocals: Path, min_len: float = 0.8, merge_gap: float = 1.2, pad: float = 0.25, thresh_db: float = -38.0) -> list[tuple[float, float]]:
    """Where the singing is: windows of the separated vocal stem above a level, merged across short gaps."""
    import librosa
    import numpy as np
    y, sr = librosa.load(str(vocals), sr=16000, mono=True)
    hop = 512
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    on = db > max(thresh_db, float(np.percentile(db, 95)) - 32)
    t = np.arange(len(on)) * hop / sr
    spans, start = [], None
    for i, flag in enumerate(on):
        if flag and start is None:
            start = t[i]
        elif not flag and start is not None:
            spans.append([start, t[i]])
            start = None
    if start is not None:
        spans.append([start, t[-1]])
    merged: list[list[float]] = []
    for a, b in spans:
        if merged and a - merged[-1][1] <= merge_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = [(max(0.0, a - pad), min(len(y) / sr, b + pad)) for a, b in merged if b - a >= min_len]
    # whisper handles at most ~30 s per window: split long regions
    split = []
    for a, b in out:
        while b - a > 28:
            split.append((a, a + 28))
            a += 28
        split.append((a, b))
    return split


# ====================================================================== known text: align instead of transcribe
def align_known(asr_words: list[dict], known_lines: list[dict]) -> list[dict]:
    """Force-align the user's known text (lyrics / dialogue) to the words the ASR heard. `known_lines` = [{"text", "section"?}].
    Every known word gets the time of the heard word it matches (difflib on normalised tokens); unmatched words are interpolated between their
    neighbours and flagged, and heard words that match nothing are reported per line as `audio_says` so divergences between the audio and the text show."""
    flat = [(li, wi, norm_word(w)) for li, ln in enumerate(known_lines) for wi, w in enumerate(ln["text"].split()) if norm_word(w)]
    heard = [(i, norm_word(w["w"])) for i, w in enumerate(asr_words) if norm_word(w["w"])]
    sm = difflib.SequenceMatcher(a=[t for _, _, t in flat], b=[t for _, t in heard], autojunk=False)
    match: dict[int, int] = {}                                    # flat index -> asr word index
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            match[blk.a + k] = heard[blk.b + k][0]
    used = set(match.values())
    # times for every known word: matched = the heard word's, else interpolated from the nearest matched neighbours
    n = len(flat)
    times: list[dict | None] = [({"start": asr_words[match[i]]["start"], "end": asr_words[match[i]]["end"], "conf": asr_words[match[i]]["conf"], "matched": True} if i in match else None) for i in range(n)]
    last = -1
    for i in range(n + 1):
        if i == n or times[i] is not None:
            gap = list(range(last + 1, i))
            if gap:
                t0 = times[last]["end"] if last >= 0 else (times[i]["start"] - 0.4 * len(gap) if i < n else 0.0)
                t1 = times[i]["start"] if i < n else t0 + 0.4 * len(gap)
                step = max(0.05, (t1 - t0) / len(gap)) if t1 > t0 else 0.25
                for j, g in enumerate(gap):
                    times[g] = {"start": round(t0 + j * step, 2), "end": round(t0 + (j + 1) * step, 2), "conf": 0.0, "matched": False}
            last = i
    out: list[dict] = []
    k = 0
    for li, ln in enumerate(known_lines):
        words = []
        for wi, w in enumerate(ln["text"].split()):
            if not norm_word(w):
                continue
            t = times[k]
            k += 1
            words.append({"w": w, "start": round(t["start"], 2), "end": round(max(t["end"], t["start"] + 0.05), 2), "conf": t["conf"], "matched": t["matched"]})
        if not words:
            continue
        miss = [w["w"] for w in words if not w["matched"]]
        out.append({"start": words[0]["start"], "end": words[-1]["end"], "text": ln["text"], "words": words, "section": ln.get("section"),
                    "diverges": len(miss) > max(1, len(words) // 3), "unmatched": miss})
    # heard words that matched nothing, attached to the line whose time span contains them
    for i, w in enumerate(asr_words):
        if i in used or not norm_word(w["w"]):
            continue
        for ln in out:
            if ln["start"] - 0.3 <= w["start"] <= ln["end"] + 0.3:
                ln.setdefault("audio_says", []).append(w["w"])
                break
    return out


def parse_known_text(text: str) -> list[dict]:
    """Lyrics as pasted by a user: '[Verse 1]' style headers become sections, every other non-empty line is a line to sing or say."""
    out, section = [], None
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        m = re.match(r"^\[(.+?)\]$", s)
        if m:
            section = m.group(1)
            continue
        out.append({"text": s, "section": section})
    return out


# ====================================================================== the transcript file
def to_transcript(source: str, kind: str, lines: list[dict], meta: dict | None = None) -> dict:
    """The structure later stages read (audio/transcript.json). Words the model was unsure of carry `unsure: true`."""
    out = []
    for i, ln in enumerate(lines, 1):
        words = [{**{k: w[k] for k in ("w", "start", "end", "conf")}, "unsure": w["conf"] < LOW_CONF} for w in ln["words"]]
        out.append({"id": i, "speaker": ln.get("speaker"), "start": ln["start"], "end": ln["end"], "text": ln["text"], "words": words, "edited_by_user": False,
                    "unwanted": False, **{k: ln[k] for k in ("section", "diverges", "unmatched", "audio_says") if k in ln}})
    return {"source": source, "kind": kind, "lines": out, **(meta or {})}


def retime_words(text: str, start: float, end: float) -> list[dict]:
    """Words for a line the user retyped: spread over the line's span in proportion to word length; conf 1.0 (a human wrote it)."""
    ws = text.split()
    if not ws:
        return []
    total = sum(len(w) for w in ws)
    t, out = start, []
    for w in ws:
        d = (end - start) * len(w) / total
        out.append({"w": w, "start": round(t, 2), "end": round(t + d, 2), "conf": 1.0, "unsure": False})
        t += d
    return out


def rescale_words(words: list[dict], old: tuple[float, float], new: tuple[float, float]) -> list[dict]:
    """The same words in a line whose start and/or end was moved: each word keeps its place in proportion inside the new span (confidence and flags are kept)."""
    o0, o1 = old
    n0, n1 = new
    k = (n1 - n0) / (o1 - o0) if o1 > o0 else 1.0
    return [{**w, "start": round(n0 + (w["start"] - o0) * k, 2), "end": round(n0 + (w["end"] - o0) * k, 2)} for w in words]


def split_line(ln: dict, at_word: int) -> tuple[dict, dict]:
    ws = ln["words"]
    if not 0 < at_word < len(ws):
        raise ValueError("split position must be inside the line")
    a, b = ws[:at_word], ws[at_word:]
    mk = lambda part: {**ln, "words": part, "start": part[0]["start"], "end": part[-1]["end"], "text": " ".join(w["w"] for w in part), "edited_by_user": True}
    return mk(a), mk(b)


def merge_lines(a: dict, b: dict) -> dict:
    ws = a["words"] + b["words"]
    return {**a, "words": ws, "start": a["start"], "end": b["end"], "text": " ".join(w["w"] for w in ws), "edited_by_user": True}
