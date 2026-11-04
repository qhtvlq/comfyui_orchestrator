# Third-party software and models

This project is MIT (see `LICENSE`), except `scripts/blender_control.py` (GPL-3.0-or-later, see `LICENSES/`).
It **does not include, download or relicense any model weights or third-party programs**. You install them yourself
and accept their licenses. This file lists what the app uses so you can check the terms before you rely on it,
especially for commercial work. It is a starting point, not legal advice.

## Python packages (installed with pip, not bundled)

| Package | License | Used for |
|---|---|---|
| fastapi | MIT | web server |
| uvicorn, httpx, websockets | BSD-3-Clause | server, HTTP client, ComfyUI websocket |
| Pillow | MIT-CMU | image handling |
| python-multipart | Apache-2.0 | uploads |
| librosa (optional) | ISC | beats / onsets / energy |
| scipy (optional) | BSD-3-Clause | signal processing |
| faster-whisper, demucs (optional) | check the package metadata | transcription, vocal separation |
| transformers 4.57, huggingface_hub, tokenizers (TTS only) | Apache-2.0 | private copy used by the TTS worker |

## Programs the app talks to (separate processes)

| Program | License | How it is used |
|---|---|---|
| ComfyUI | GPL-3.0 | HTTP / websocket API; custom nodes it needs are listed in the README |
| Ollama | MIT | HTTP API for the planner / reviewer model |
| ffmpeg / ffprobe | LGPL or GPL, depending on your build | subprocess |
| Blender (optional) | GPL-3.0 | headless subprocess for choreographed motion; `blender_control.py` runs inside it |

## Models (not included)

Check the license on each model's own page before use. Some forbid commercial use or limit what you may do with
the output. The ones the bundled workflows and defaults refer to:

| Role | Files / names the workflows expect | License |
|---|---|---|
| Planner + reviewer (vision LLM) | Qwen3.8-27B GGUF + mmproj via Ollama | check model card |
| Writer (optional) | Cydonia-24B-v4.3 (GGUF) | check model card (fine-tune; base-model terms may apply) |
| Runner (optional) | llama3.1 via Ollama | Llama community license |
| Image | FLUX.1 [dev], FLUX.2 [dev] and Klein variants, Qwen-Image, Krea, Ideogram, others in `workflows/` | **varies**: FLUX [dev] weights are non-commercial; check every one you enable |
| Video | LTX 2.5 (22B distilled, VAEs, upscaler, IC-LoRAs), MiniMax H3 | check model cards |
| Text encoders | Gemma-based and Qwen3-VL encoders used by LTX / H3 workflows | check model cards |
| Speech | Qwen3-TTS (via the Vantage-Nodes ComfyUI pack) | check model card and the pack |
| Utility | BiRefNet, DAT upscaler (`4xRealWebPhoto_v4_dat2`), community LoRAs / checkpoints | check each |

Only enable models whose terms fit your use. The Models tab shows what the app found in your `models_dir`.

## Other material

* `prompts/` includes guidance distilled from Lightricks' LTX prompt-enhancer system prompts and public LTX / MiniMax
  prompting guides. Confirm the source terms allow redistribution, or remove those files, before publishing.
* `voices/` (cloned voices) is not distributed. Only clone or share a voice with the speaker's permission.
