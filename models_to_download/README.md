# Models to download

The orchestrator does not download models for you. Put the ComfyUI files in the folder shown under
**Put it in** (relative to ComfyUI's `models/` folder, which is `models_dir` in `config.json`), and
pull the Ollama models with `ollama`. Anything missing shows up as a *problem* in the Workflows tab
and is never offered to the planner, so you can start with the minimum and add more later.

Files marked **link needed** have no verified download link yet. The filenames must match exactly,
because the bundled workflows refer to them by name.

## 1. Ollama models (text and vision)

| Model | Needed? | Notes |
|---|---|---|
| `qwen3.8-27b-vl:q5kxl` | **Required** | Planner and reviewer. Must be vision-capable. Follow the "Vision setup note" in the main README (GGUF + `mmproj`). mmproj: https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/mmproj-F16.gguf |
| `qwen3.8-27b` GGUF (`Qwen3.8-27B-UD-Q5_K_XL.gguf`) | **Required** | The weights the `mmproj` pairs with. Link needed. |
| `llama3.1:latest` | Optional | Small helper model. `ollama pull llama3.1` |
| `hf.co/TheDrummer/Cydonia-24B-v4.3-GGUF:Q5_K_M` | Optional | Writer for the Script stage. `ollama pull hf.co/TheDrummer/Cydonia-24B-v4.3-GGUF:Q5_K_M` |

## 2. Keyframe images: Flux.2 Klein 9B (the minimum for images)

Used by `flux2_klein_t2i` and `flux2_klein_edit1/2/3`.

| File | Put it in | Link |
|---|---|---|
| `flux-2-klein-9b-fp8.safetensors` | `diffusion_models/` | link needed |
| `qwen_3_8b_fp8mixed.safetensors` | `text_encoders/` | link needed |
| `flux2-vae.safetensors` | `vae/` | link needed |
| `full_encoder_small_decoder.safetensors` | `vae/` | link needed (used by the edit workflows) |

## 3. Video, option A: LTX 2.5

Used by `ltx25_i2v` (image to video) and `ltx25_ia2v` (image + your audio, lip-sync). Also needs the LTX custom nodes in ComfyUI.

| File | Put it in | Link |
|---|---|---|
| `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` | `diffusion_models/` | link needed |
| `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` | `text_encoders/` | link needed |
| `ltx-2.5-video-vae-bf16.safetensors` | `vae/` | link needed |
| `ltx-2.5-audio-vae-bf16.safetensors` | `vae/` | link needed |
| `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | `latent_upscale_models/` | link needed |

## 4. Video, option B: MiniMax H3

Used by `h3_i2v` and `h3_ia2v`. Also needs the MiniMax H3 custom nodes in ComfyUI. You only need one of A or B.

| File | Put it in | Link |
|---|---|---|
| `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | `diffusion_models/` | link needed |
| `minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors` | `loras/` | link needed |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `text_encoders/` | link needed |
| `minimax_h3_video_vae_fp16.safetensors` | `vae/` | link needed |
| `minimax_h3_audio_vae_fp32.safetensors` | `vae/` | link needed |

## 5. Optional extras

| File | Put it in | Used for | Link |
|---|---|---|---|
| `4xRealWebPhoto_v4_dat2.safetensors` | `upscale_models/` | `post_upscale` (4x upscale) | link needed |

The other bundled image workflows (Qwen Image Edit 2511, Flux.2 Dev, Flux.1 Dev, Ideogram 4, Krea 2,
Z-Image Turbo, SDXL, SD 1.5, LTX control/ingredients/flf/v2v, and others) are not needed to get started.
Each workflow's `workflows/<name>.json` lists the exact files it loads.

## Custom nodes (ComfyUI)

The LTX 2.5 and MiniMax H3 workflows need their custom nodes installed in ComfyUI. Link needed for each.
