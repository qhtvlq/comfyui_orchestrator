#!/usr/bin/env python3
"""Write the image workflows (one per architecture, parameterised by model file) into workflows/.

Sampler settings come from the matching ComfyUI template workflow (see orchestrator/model_kb.py for the defaults that the
registry exposes). Every workflow declares which inputs are the prompt / size / seed / steps / cfg ... and where LoRAs attach.

  python scripts/build_image_workflows.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "workflows"


def save(name, api, meta):
    (OUT / f"{name}.json").write_text(json.dumps(api, indent=1))
    meta.update(name=name, stage="keyframe", kind="image")
    meta.setdefault("params_note", "bindings: param -> [[node, input]]")
    (OUT / f"{name}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {name}: {len(api)} nodes")


def save_node(prefix="img"):
    return {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": ["9", 0]}}


def t2i_meta(model_family, desc, params, lora, defaults, **kw):
    return {"mode": "t2i", "family": model_family, "description": desc, "params": params, "lora": lora, "defaults": defaults,
            "min_refs": 0, "max_refs": 0, "output": "10", "image_workflow": True, **kw}


# ------------------------------------------------------------------------------------------------ Z-Image Turbo
def z_image_turbo():
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["3", 0]}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1280, "height": 704, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["2", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "seed": 1,
                                                    "steps": 8, "cfg": 1.0, "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": "zimage", "images": ["9", 0]}},
    }
    save("z_image_turbo_t2i", g, t2i_meta("z_image", "Z-Image Turbo text-to-image (fast, photoreal, legible text).",
          {"prompt": [["5", "text"]], "width": [["7", "width"]], "height": [["7", "height"]], "seed": [["8", "seed"]], "steps": [["8", "steps"]], "cfg": [["8", "cfg"]]},
          {"model": ["2", 0], "clip": None}, {"width": 1280, "height": 704, "steps": 8, "cfg": 1.0}, model_id="z_image_turbo_bf16"))


# ------------------------------------------------------------------------------------------------ Krea 2 Turbo
def krea2(variant, unet):
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_fp8_scaled.safetensors", "type": "krea2", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["3", 0]}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "EmptyLatentImage", "inputs": {"width": 1344, "height": 768, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "seed": 1,
                                                    "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": "krea2", "images": ["9", 0]}},
    }
    save(f"krea2_turbo_t2i{variant}", g, t2i_meta("krea2", "Krea 2 Turbo text-to-image: wide aesthetic range, strong illustration/painterly with style LoRAs.",
          {"prompt": [["5", "text"]], "width": [["7", "width"]], "height": [["7", "height"]], "seed": [["8", "seed"]], "steps": [["8", "steps"]], "cfg": [["8", "cfg"]]},
          {"model": ["1", 0], "clip": None}, {"width": 1344, "height": 768, "steps": 8, "cfg": 1.0},
          model_id=unet.rsplit(".", 1)[0]))


# ------------------------------------------------------------------------------------------------ Flux 1 dev
def flux1():
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux1-dev.safetensors", "weight_dtype": "default"}},
        "3": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": "clip_l.safetensors", "clip_name2": "t5xxl_fp16.safetensors", "type": "flux", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["3", 0]}},
        "11": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["5", 0], "guidance": 3.5}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1280, "height": 704, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["11", 0], "negative": ["6", 0], "latent_image": ["7", 0], "seed": 1,
                                                    "steps": 20, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": "flux1", "images": ["9", 0]}},
    }
    save("flux1_dev_t2i", g, t2i_meta("flux1", "Flux 1 dev text-to-image: strong prompt following and the largest LoRA ecosystem here (anime, ink, relief, dream, illustration).",
          {"prompt": [["5", "text"]], "width": [["7", "width"]], "height": [["7", "height"]], "seed": [["8", "seed"]], "steps": [["8", "steps"]], "guidance": [["11", "guidance"]]},
          {"model": ["1", 0], "clip": None}, {"width": 1280, "height": 704, "steps": 20, "guidance": 3.5}, model_id="flux1-dev"))


# ------------------------------------------------------------------------------------------------ Flux 2 dev (GGUF)
def flux2_dev():
    g = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "flux2-dev-Q5_K_M.gguf"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "mistral_3_small_flux2_bf16.safetensors", "type": "flux2", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["3", 0]}},
        "11": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["5", 0], "guidance": 4.0}},
        "12": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["11", 0]}},
        "7": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1280, "height": 704, "batch_size": 1}},
        "13": {"class_type": "Flux2Scheduler", "inputs": {"steps": 20, "width": 1280, "height": 704}},
        "14": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
        "15": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "8": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["14", 0], "guider": ["12", 0], "sampler": ["15", 0], "sigmas": ["13", 0], "latent_image": ["7", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": "flux2dev", "images": ["9", 0]}},
    }
    save("flux2_dev_t2i", g, t2i_meta("flux2_dev", "Flux 2 dev (GGUF Q5) text-to-image: best prompt fidelity and quality of the Flux 2 set; slowest — for hero images.",
          {"prompt": [["5", "text"]], "width": [["7", "width"], ["13", "width"]], "height": [["7", "height"], ["13", "height"]], "seed": [["14", "noise_seed"]],
           "steps": [["13", "steps"]], "guidance": [["11", "guidance"]]},
          {"model": ["1", 0], "clip": None}, {"width": 1280, "height": 704, "steps": 20, "guidance": 4.0}, model_id="flux2-dev-Q5_K_M"))


# ------------------------------------------------------------------------------------------------ Flux 2 Klein base (undistilled)
def klein_base():
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-base-9b-fp8.safetensors", "weight_dtype": "default"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_8b_fp8mixed.safetensors", "type": "flux2", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["3", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["3", 0]}},
        "12": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["5", 0], "negative": ["6", 0], "cfg": 5.0}},
        "7": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1280, "height": 704, "batch_size": 1}},
        "13": {"class_type": "Flux2Scheduler", "inputs": {"steps": 20, "width": 1280, "height": 704}},
        "14": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
        "15": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "8": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["14", 0], "guider": ["12", 0], "sampler": ["15", 0], "sigmas": ["13", 0], "latent_image": ["7", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": "klein_base", "images": ["9", 0]}},
    }
    save("flux2_klein_base_t2i", g, t2i_meta("flux2_klein", "Flux 2 Klein 9B base (undistilled): more varied output, takes LoRAs better, real negative prompt; 20 steps with CFG.",
          {"prompt": [["5", "text"]], "negative": [["6", "text"]], "width": [["7", "width"], ["13", "width"]], "height": [["7", "height"], ["13", "height"]],
           "seed": [["14", "noise_seed"]], "steps": [["13", "steps"]], "cfg": [["12", "cfg"]]},
          {"model": ["1", 0], "clip": None}, {"width": 1280, "height": 704, "steps": 20, "cfg": 5.0}, model_id="flux-2-klein-base-9b-fp8"))


# ------------------------------------------------------------------------------------------------ Ideogram 4 (dual-model guider)
def ideogram4(variant, cond, uncond):
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": cond, "weight_dtype": "default"}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": uncond, "weight_dtype": "default"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_nvfp4.safetensors", "type": "ideogram4", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["3", 0]}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "16": {"class_type": "CFGOverride", "inputs": {"model": ["1", 0], "cfg": 3.0, "start_percent": 0.7, "end_percent": 1.0}},
        "12": {"class_type": "DualModelGuider", "inputs": {"model": ["16", 0], "model_negative": ["2", 0], "positive": ["5", 0], "negative": ["6", 0], "cfg": 7.0}},
        "7": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1280, "height": 704, "batch_size": 1}},
        "13": {"class_type": "Ideogram4Scheduler", "inputs": {"steps": 20, "width": 1280, "height": 704, "mu": 0.0, "std": 1.75}},
        "14": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
        "15": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "8": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["14", 0], "guider": ["12", 0], "sampler": ["15", 0], "sigmas": ["13", 0], "latent_image": ["7", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ideogram4", "images": ["9", 0]}},
    }
    save(f"ideogram4_t2i{variant}", g, t2i_meta("ideogram4", "Ideogram 4: posters, title cards, logos and anything with READABLE TEXT. The prompt is a structured JSON document.",
          {"prompt": [["5", "text"]], "width": [["7", "width"], ["13", "width"]], "height": [["7", "height"], ["13", "height"]], "seed": [["14", "noise_seed"]],
           "steps": [["13", "steps"]], "cfg": [["12", "cfg"]]},
          None, {"width": 1280, "height": 704, "steps": 20, "cfg": 7.0}, model_id=cond.rsplit(".", 1)[0], text_capable=True))


# ------------------------------------------------------------------------------------------------ Qwen Image 2512 (base text-to-image)
QWEN_NEG = "低分辨率，低画质，肢体畸形，手指畸形，画面过饱和，蜡像感，人脸无细节，过度光滑，画面具有AI感。构图混乱。文字模糊，扭曲"


def qwen_image_2512():
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_2512_fp8_e4m3fn.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.1}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["3", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": QWEN_NEG, "clip": ["3", 0]}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1664, "height": 928, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["2", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "seed": 1,
                                                    "steps": 50, "cfg": 4.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": "qwen2512", "images": ["9", 0]}},
    }
    save("qwen_image_2512_t2i", g, t2i_meta("qwen_image", "Qwen Image 2512 text-to-image: strong prompt following and text rendering, photoreal to illustration; 50 steps with CFG and a real negative prompt "
          "(or 4 steps with the Lightning LoRA for drafts).",
          {"prompt": [["5", "text"]], "negative": [["6", "text"]], "width": [["7", "width"]], "height": [["7", "height"]], "seed": [["8", "seed"]], "steps": [["8", "steps"]], "cfg": [["8", "cfg"]]},
          {"model": ["1", 0], "clip": None}, {"width": 1664, "height": 928, "steps": 50, "cfg": 4.0}, model_id="qwen_image_2512_fp8_e4m3fn", negative_base=QWEN_NEG))


# ------------------------------------------------------------------------------------------------ Qwen Image Edit 2511 (1-3 reference images)
def qwen_edit(n):
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_edit_2511_fp8mixed.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-fp32.safetensors", "strength_model": 1.0}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "20": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["2", 0], "shift": 3.1}},
        "21": {"class_type": "CFGNorm", "inputs": {"model": ["20", 0], "strength": 1.0}},
    }
    pos = {"clip": ["3", 0], "vae": ["4", 0], "prompt": ""}
    neg = {"clip": ["3", 0], "vae": ["4", 0], "prompt": ""}
    params = {}
    for i in range(1, n + 1):
        g[f"3{i}"] = {"class_type": "LoadImage", "inputs": {"image": "example.png"}}
        pos[f"image{i}"] = [f"3{i}", 0]
        neg[f"image{i}"] = [f"3{i}", 0]
        params[f"ref{i}"] = [[f"3{i}", "image"]]
    g["40"] = {"class_type": "ImageScale", "inputs": {"image": ["31", 0], "upscale_method": "lanczos", "width": 1280, "height": 704, "crop": "center"}}
    g["41"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["40", 0], "vae": ["4", 0]}}
    g["5"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": pos}
    g["6"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": neg}
    g["8"] = {"class_type": "KSampler", "inputs": {"model": ["21", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["41", 0], "seed": 1,
                                                    "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1}}
    g["9"] = {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}}
    g["10"] = {"class_type": "SaveImage", "inputs": {"filename_prefix": "qwen_edit", "images": ["9", 0]}}
    params.update(prompt=[["5", "prompt"]], width=[["40", "width"]], height=[["40", "height"]], seed=[["8", "seed"]], steps=[["8", "steps"]], cfg=[["8", "cfg"]])
    meta = {"mode": "edit", "family": "qwen_image_edit", "model_id": "qwen_image_edit_2511_fp8mixed", "min_refs": n, "max_refs": n, "params": params,
            "lora": {"model": ["2", 0], "clip": None}, "defaults": {"width": 1280, "height": 704, "steps": 8, "cfg": 1.0}, "output": "10", "image_workflow": True,
            "description": (f"Qwen Image Edit 2511 (Lightning 8-step) with {n} reference image{'s' if n > 1 else ''}: keeps identity/objects from the references while following an "
                            "EDIT INSTRUCTION ('the woman from image 1 now stands in the room from image 2'). Strong at identity preservation and text edits.")}
    save(f"qwen_edit_2511_{n}", g, meta)


# ------------------------------------------------------------------------------------------------ SDXL / SD1.5 (checkpoint as a parameter)
def sd_family(name, ckpt, base, w, h, steps, cfg, sampler, sched, desc):
    g = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
        "7": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "seed": 1,
                                                    "steps": steps, "cfg": cfg, "sampler_name": sampler, "scheduler": sched, "denoise": 1}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["1", 2]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": name, "images": ["9", 0]}},
    }
    save(name, g, t2i_meta(base, desc,
          {"prompt": [["5", "text"]], "negative": [["6", "text"]], "width": [["7", "width"]], "height": [["7", "height"]], "seed": [["8", "seed"]], "steps": [["8", "steps"]],
           "cfg": [["8", "cfg"]], "sampler": [["8", "sampler_name"]], "scheduler": [["8", "scheduler"]], "ckpt": [["1", "ckpt_name"]]},
          {"model": ["1", 0], "clip": ["1", 1]}, {"width": w, "height": h, "steps": steps, "cfg": cfg, "sampler": sampler, "scheduler": sched},
          generic=True, model_param="ckpt"))


# ------------------------------------------------------------------------------------------------ post-processing
def post():
    g = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "example.png"}},
        "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "4xRealWebPhoto_v4_dat2.safetensors"}},
        "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "upscaled", "images": ["3", 0]}},
    }
    (OUT / "post_upscale.json").write_text(json.dumps(g, indent=1))
    (OUT / "post_upscale.meta.json").write_text(json.dumps({"name": "post_upscale", "stage": "post", "kind": "image", "description": "4x model upscale (4xRealWebPhoto DAT2 by default; 4xUltrasharp/RealESRGAN selectable).",
        "params": {"image": [["1", "image"]], "upscaler": [["2", "model_name"]]}, "output": "9", "defaults": {}}, indent=2))
    g = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "example.png"}},
        "2": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"model_name": "birefnet.safetensors"}},
        "3": {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["2", 0], "image": ["1", 0]}},
    }
    g = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "example.png"}},
        "2": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": "birefnet.safetensors"}},
        "3": {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["2", 0], "image": ["1", 0]}},
        "4": {"class_type": "InvertMask", "inputs": {"mask": ["3", 0]}},
        "5": {"class_type": "JoinImageWithAlpha", "inputs": {"image": ["1", 0], "alpha": ["4", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "cutout", "images": ["5", 0]}},
    }
    (OUT / "post_remove_bg.json").write_text(json.dumps(g, indent=1))
    (OUT / "post_remove_bg.meta.json").write_text(json.dumps({"name": "post_remove_bg", "stage": "post", "kind": "image", "description": "BiRefNet background removal -> PNG with alpha (stickers, product cut-outs).",
        "params": {"image": [["1", "image"]]}, "output": "9", "defaults": {}}, indent=2))
    print("wrote post_upscale, post_remove_bg")


if __name__ == "__main__":
    z_image_turbo()
    krea2("", "krea2_turbo_fp8_scaled.safetensors")
    krea2("_int8", "krea2_turbo_int8_convrot.safetensors")
    flux1()
    flux2_dev()
    klein_base()
    ideogram4("", "ideogram4_fp8_scaled.safetensors", "ideogram4_unconditional_fp8_scaled.safetensors")
    ideogram4("_nvfp4", "ideogram4_nvfp4_mixed.safetensors", "ideogram4_unconditional_nvfp4_mixed.safetensors")
    qwen_image_2512()
    for n in (1, 2, 3):
        qwen_edit(n)
    sd_family("sdxl_t2i", "sd_xl_base_1.0.safetensors", "sdxl", 1216, 832, 28, 6.5, "dpmpp_2m", "karras", "SDXL-family checkpoint text-to-image (tag-style prompt + negative prompt); widest style range via LoRAs, low VRAM.")
    sd_family("sd15_t2i", "incredibleWorld_v40.safetensors", "sd15", 768, 512, 25, 7.0, "dpmpp_2m", "karras", "SD 1.5-class checkpoint text-to-image (low priority).")
    post()
