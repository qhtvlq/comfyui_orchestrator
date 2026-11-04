"""Qwen3-TTS worker. Run by ComfyUI's own Python (its transformers matches the pack's library): `~/ComfyUI/venv/bin/python3 tts_worker.py`.
Protocol: one JSON object per line on stdin; one reply per line on stdout prefixed with '@@' (everything else the libraries print goes to stderr).
ops: ping, design, make_prompt, speak, unload. Models stay loaded between calls; the orchestrator kills the process to free the GPU."""
import gc
import json
import sys
import traceback
from pathlib import Path

real_out = sys.stdout
sys.stdout = sys.stderr           # the libraries print progress to stdout; keep the protocol channel clean

VANTAGE = Path.home() / "ComfyUI" / "custom_nodes" / "Vantage-Nodes"
MODELS = Path.home() / "ComfyUI" / "models" / "qwen-tts"
KINDS = {"design": "Qwen3-TTS-12Hz-1.7B-VoiceDesign", "clone": "Qwen3-TTS-12Hz-1.7B-Base", "custom": "Qwen3-TTS-12Hz-1.7B-CustomVoice"}
LANGS = {"auto", "english", "chinese", "japanese", "korean", "french", "german", "spanish", "portuguese", "russian", "italian"}
sys.path.insert(0, str(VANTAGE))
import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel
import qwen_tts_patches
from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem
torch.serialization.add_safe_globals([VoiceClonePromptItem])

# transformers 5.x no longer gives every config a default pad/bos/eos token id, but the pack's modelling code (written for 4.x) reads them. They only set an embedding's
# padding index, which is irrelevant at inference, so give the pack's config classes the old defaults.
import inspect
from qwen_tts.core.models import configuration_qwen3_tts as _cfg
from transformers import PretrainedConfig
for _n, _c in inspect.getmembers(_cfg, inspect.isclass):
    if issubclass(_c, PretrainedConfig):
        for _a in ("pad_token_id", "bos_token_id", "eos_token_id"):
            if not hasattr(_c, _a):
                setattr(_c, _a, None)

_loaded = {}
_prompts = {}


def load(kind):
    if kind in _loaded:
        return _loaded[kind]
    _loaded.clear()
    gc.collect()
    torch.cuda.empty_cache()
    m = Qwen3TTSModel.from_pretrained(str(MODELS / KINDS[kind]), torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
    qwen_tts_patches.apply_qwen3_patches(m)
    _loaded[kind] = m
    return m


def seed_all(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2 ** 32))


def lang(x):
    x = (x or "auto").lower()
    return x if x in LANGS else "auto"


def mono(w):
    w = w.detach().cpu().float().numpy() if hasattr(w, "detach") else np.asarray(w, dtype="float32")
    return w.mean(axis=0) if w.ndim > 1 else w


def save(w, sr, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, w, sr)
    return {"path": out, "sr": sr, "seconds": round(len(w) / sr, 3)}


def gen_kw(m):
    return dict(max_new_tokens=m.get("max_new_tokens", 2048), top_p=m.get("top_p", 0.8), top_k=m.get("top_k", 20), temperature=m.get("temperature", 1.0),
                repetition_penalty=m.get("repetition_penalty", 1.05))


def handle(m):
    op = m["op"]
    if op == "ping":
        return {"cuda": torch.cuda.is_available()}
    if op == "design":
        mod = load("design")
        seed_all(int(m.get("seed", 0)))
        wavs, sr = mod.generate_voice_design(text=m["text"], language=lang(m.get("language")), instruct=m["instruct"], **gen_kw(m))
        return save(mono(wavs[0]), sr, m["out"])
    if op == "make_prompt":
        mod = load("clone")
        w, sr = sf.read(m["ref"], dtype="float32")
        w = w.mean(axis=1) if w.ndim > 1 else w
        rt = (m.get("ref_text") or "").strip()
        prompt = mod.create_voice_clone_prompt(ref_audio=(w, sr), ref_text=rt or None, x_vector_only_mode=not rt)
        torch.save(prompt, m["out"])
        _prompts[m["out"]] = prompt
        return {"path": m["out"], "x_vector_only": not rt}
    if op == "speak":
        mod = load("clone")
        key = m["prompt"]
        if key not in _prompts:
            _prompts[key] = torch.load(key, map_location="cpu")
        seed_all(int(m.get("seed", 0)))
        wavs, sr = mod.generate_voice_clone(text=m["text"], voice_clone_prompt=_prompts[key], language=lang(m.get("language")), **gen_kw(m))
        return save(mono(wavs[0]), sr, m["out"])
    if op == "unload":
        _loaded.clear()
        gc.collect()
        torch.cuda.empty_cache()
        return {}
    raise ValueError(f"unknown op {op}")


for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        msg = json.loads(line)
        reply = {"ok": True, **handle(msg)}
    except Exception as e:  # noqa: BLE001
        reply = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
    real_out.write("@@" + json.dumps(reply) + "\n")
    real_out.flush()
