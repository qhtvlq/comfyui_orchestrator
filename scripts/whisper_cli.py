#!/usr/bin/env python
"""Transcribe an audio file to JSON segments with faster-whisper (run inside the whisper venv)."""
import json, sys

audio, model_name, out = sys.argv[1], sys.argv[2], sys.argv[3]
from faster_whisper import WhisperModel

try:
    model = WhisperModel(model_name, device="cuda", compute_type="float16")
except Exception:
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
segs, info = model.transcribe(audio, vad_filter=True)
json.dump({"language": info.language,
           "segments": [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segs]},
          open(out, "w"))
