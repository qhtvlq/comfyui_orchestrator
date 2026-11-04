# Models to download

The orchestrator does not download models for you. Put the ComfyUI files in the folder shown under
**Put it in** (relative to ComfyUI's `models/` folder, which is `models_dir` in `config.json`), and
pull the Ollama models with `ollama`. Anything missing shows up as a *problem* in the Workflows tab
and is never offered to the planner, so you can start with the minimum and add more later.

Links are as supplied by the maintainer and have not been re-checked. Some point at a repo folder (`tree`), so pick
the file by its exact name. The filenames must match exactly, because the bundled workflows refer to them by name.

## 1. Ollama models (text and vision)

| Model | Needed? | Notes |
|---|---|---|
| `qwen3.8-27b-vl:q5kxl` | **Required** | Planner and reviewer. Must be vision-capable. Follow the "Vision setup note" in the main README (GGUF + `mmproj`). mmproj: https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/mmproj-F16.gguf |
| `qwen3.8-27b` GGUF (`Qwen3.8-27B-UD-Q5_K_XL.gguf`) | **Required** | The weights the `mmproj` pairs with. https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/main/Qwen3.8-27B-UD-Q5_K_XL.gguf |
| `llama3.1:latest` | Optional | Small helper model. `ollama pull llama3.1` |
| `hf.co/TheDrummer/Cydonia-24B-v4.3-GGUF:Q5_K_M` | Optional | Writer for the Script stage. `ollama pull hf.co/TheDrummer/Cydonia-24B-v4.3-GGUF:Q5_K_M` |

## 2. Keyframe images: Flux.2 Klein 9B (the minimum for images)

Used by `flux2_klein_t2i` and `flux2_klein_edit1/2/3`.

| File | Put it in | Link |
|---|---|---|
| `flux-2-klein-9b-fp8.safetensors` | `diffusion_models/` | https://huggingface.co/Comfy-Org/Flux-2-Klein-9B |
| `qwen_3_8b_fp8mixed.safetensors` | `text_encoders/` | https://huggingface.co/Comfy-Org/vae-text-encorder-for-flux-klein-9b/blob/main/split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors |
| `flux2-vae.safetensors` | `vae/` | https://huggingface.co/Comfy-Org/Flux-2-Dev/blob/main/split_files/vae/flux2-vae.safetensors |
| `full_encoder_small_decoder.safetensors` | `vae/` | https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/blob/main/full_encoder_small_decoder.safetensors (used by the edit workflows) |

## 3. Video, option A: LTX 2.5 (gated repo: accept the license on Hugging Face first)

Used by `ltx25_i2v` (image to video) and `ltx25_ia2v` (image + your audio, lip-sync). Also needs the LTX custom nodes in ComfyUI.

| File | Put it in | Link |
|---|---|---|
| `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` | `diffusion_models/` | https://huggingface.co/Lightricks/LTX-2.5/tree/main/diffusion_models (mirror: https://huggingface.co/comfyicu/LTX-2.5/blob/main/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors) |
| `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` | `text_encoders/` | https://huggingface.co/Lightricks/LTX-2.5/tree/main/text_encoders (mirror: https://huggingface.co/comfyicu/LTX-2.5/blob/main/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors) |
| `ltx-2.5-video-vae-bf16.safetensors` | `vae/` | https://huggingface.co/Lightricks/LTX-2.5/tree/main/vae |
| `ltx-2.5-audio-vae-bf16.safetensors` | `vae/` | https://huggingface.co/Lightricks/LTX-2.5/tree/main/vae (mirror: https://huggingface.co/yuvraj108c/LTX-2.5) |
| `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | `latent_upscale_models/` | https://huggingface.co/Lightricks/LTX-2.5/tree/main/latent_upscale_models |

## 4. Video, option B: MiniMax H3 (gated repo: accept the license on Hugging Face first)

Used by `h3_i2v` and `h3_ia2v`. Also needs the MiniMax H3 custom nodes in ComfyUI. You only need one of A or B.

| File | Put it in | Link |
|---|---|---|
| `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | `diffusion_models/` | https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors |
| `minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors` | `loras/` | https://huggingface.co/Kijai/MiniMax-H3_comfy/blob/main/loras/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors (original: https://huggingface.co/lightx2v/Minimax-h3-Turbo) |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `text_encoders/` | https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors |
| `minimax_h3_video_vae_fp16.safetensors` | `vae/` | https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_video_vae_fp16.safetensors |
| `minimax_h3_audio_vae_fp32.safetensors` | `vae/` | https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_audio_vae_fp32.safetensors |

## 5. Optional extras

| File | Put it in | Used for | Link |
|---|---|---|---|
| `4xRealWebPhoto_v4_dat2.safetensors` | `upscale_models/` | `post_upscale` (4x upscale) | https://openmodeldb.info/models/4x-RealWebPhoto-v4-dat2 (direct copy: https://huggingface.co/spaces/Rausda6/cucumberUpscaler/blob/main/ComfyUI/models/upscale_models/4xRealWebPhoto_v4_dat2.safetensors) |

The other bundled image workflows (Qwen Image Edit 2511, Flux.2 Dev, Flux.1 Dev, Ideogram 4, Krea 2,
Z-Image Turbo, SDXL, SD 1.5, LTX control/ingredients/flf/v2v, and others) are not needed to get started.
Each workflow's `workflows/<name>.json` lists the exact files it loads.

## Custom nodes (ComfyUI)

Install into ComfyUI's `custom_nodes/` folder (git clone, then restart ComfyUI).

| For | Repo |
|---|---|
| LTX 2.5 | https://github.com/Lightricks/ComfyUI-LTXVideo |
| MiniMax H3 | https://github.com/LeonQ8/ComfyUI-ALLinONE-MinimaxH3 (alternatives: https://github.com/xiaolibai-sys/ComfyUI-MiniMaxH3, https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo) |
