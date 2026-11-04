"""Starting knowledge about the image models, keyed by file stem.

Everything here is a PRIOR: strengths are guesses taken from the spec / model cards until the bake-off replaces them with
scores measured on this machine (`measured` in the registry always overrides these numbers). Defaults (steps, cfg, sampler)
come from the matching ComfyUI template workflow.

Categories used throughout: photoreal, cinematic, illustration, text_poster, lineart, sticker, surreal, product.
"""
from __future__ import annotations

CATEGORIES = ["photoreal", "cinematic", "illustration", "text_poster", "lineart", "sticker", "surreal", "product"]


def _s(photoreal, cinematic, illustration, text_poster, lineart, sticker, surreal, product):
    return dict(zip(CATEGORIES, (photoreal, cinematic, illustration, text_poster, lineart, sticker, surreal, product)))


NL = "natural_language_detailed"
TAGS = "tags_with_negative"

SDXL_REQ = {"text_encoder": "built-in (CLIP-L + OpenCLIP-G)", "vae": "built-in", "loader": "CheckpointLoaderSimple"}
SDXL_CAPS = {"text_rendering": "poor", "reference_images": "via IP-Adapter (ip-adapter-plus_sdxl_vit-h + clip_vision_h)", "edit": False,
             "negative_prompt": True, "line_art": True, "transparency_friendly": False, "max_refs": 0}

KB: dict[str, dict] = {
    # ------------------------------------------------------------------ Flux 2 family
    "flux-2-klein-9b-fp8": dict(
        name="Flux 2 Klein 9B (distilled)", base="flux2_klein_9b", kind=["t2i", "edit"], family="flux2_klein",
        requires={"text_encoder": "qwen_3_8b_fp8mixed", "vae": "flux2-vae", "loader": "UNETLoader"},
        defaults={"steps": 4, "cfg": 1.0, "sampler": "euler", "resolution": "1280x704"}, prompt_style=NL,
        capabilities={"text_rendering": "fair", "reference_images": True, "edit": True, "negative_prompt": False, "max_refs": 3},
        strengths=_s(.80, .70, .50, .40, .30, .50, .50, .75), speed_prior=1.0, vram_prior=14, distilled=True,
        workflows={"t2i": "flux2_klein_t2i", "edit": {"1": "flux2_klein_edit1", "2": "flux2_klein_edit2", "3": "flux2_klein_edit3"}},
        license_note="FLUX.2 [klein] 9B: check the model card (non-commercial terms may apply to the 9B weights)."),
    "flux-2-klein-base-9b-fp8": dict(
        name="Flux 2 Klein 9B (base, undistilled)", base="flux2_klein_9b", kind=["t2i"], family="flux2_klein",
        requires={"text_encoder": "qwen_3_8b_fp8mixed", "vae": "flux2-vae", "loader": "UNETLoader"},
        defaults={"steps": 20, "cfg": 5.0, "sampler": "euler", "resolution": "1280x704"}, prompt_style=NL,
        capabilities={"text_rendering": "fair", "reference_images": False, "edit": False, "negative_prompt": True, "max_refs": 0},
        strengths=_s(.80, .75, .55, .40, .35, .50, .60, .75), speed_prior=0.45, vram_prior=14, distilled=False,
        workflows={"t2i": "flux2_klein_base_t2i"}, license_note="Same family as the distilled 9B: check the model card."),
    "flux2-dev-Q5_K_M": dict(
        name="Flux 2 dev (GGUF Q5_K_M)", base="flux2_dev", kind=["t2i", "edit"], family="flux2_dev",
        requires={"text_encoder": "mistral_3_small_flux2_bf16 (35 GB)", "vae": "flux2-vae", "loader": "UnetLoaderGGUF (ComfyUI-GGUF)"},
        defaults={"steps": 20, "cfg": 1.0, "guidance": 4.0, "sampler": "euler", "resolution": "1280x704"}, prompt_style=NL,
        capabilities={"text_rendering": "good", "reference_images": True, "edit": True, "negative_prompt": False, "max_refs": 3},
        strengths=_s(.95, .95, .60, .65, .40, .50, .65, .90), speed_prior=0.15, vram_prior=28, distilled=False,
        workflows={"t2i": "flux2_dev_t2i", "edit": {"1": "flux2_dev_edit1", "2": "flux2_dev_edit2", "3": "flux2_dev_edit3"}}, license_note="FLUX.2 [dev]: non-commercial license — check before using for products."),
    "flux3-image-klein-bf16": dict(
        name="Flux 3 Image Klein (bf16)", base="flux3_klein", kind=["edit"], family="flux3_klein",
        requires={"text_encoder": "qwen3vl_4b_int8_convrot (type flux3)", "vae": "flux2-vae", "loader": "UNETLoader (ComfyUI with Flux 3 support)"},
        defaults={"steps": 50, "cfg": 3.5, "sampler": "euler", "scheduler": "simple", "resolution": "1280x704"}, prompt_style=NL,
        capabilities={"text_rendering": "good", "reference_images": True, "edit": True, "negative_prompt": True, "max_refs": 3},
        strengths=_s(.90, .90, .60, .60, .40, .50, .65, .85), speed_prior=0.2, vram_prior=14, distilled=False,
        workflows={"edit": {"1": "flux3_klein_edit1", "2": "flux3_klein_edit2", "3": "flux3_klein_edit3"}},
        license_note="FLUX.3 Image Klein: check the model card."),
    # ------------------------------------------------------------------ Flux 1
    "flux1-dev": dict(
        name="Flux 1 dev", base="flux1", kind=["t2i"], family="flux1",
        requires={"text_encoder": "clip_l + t5xxl_fp16", "vae": "ae", "loader": "UNETLoader"},
        defaults={"steps": 20, "cfg": 1.0, "guidance": 3.5, "sampler": "euler", "resolution": "1280x704"}, prompt_style=NL,
        capabilities={"text_rendering": "fair", "reference_images": "via USO projector (uso-flux1-projector-v1)", "edit": False, "negative_prompt": False, "max_refs": 0},
        strengths=_s(.75, .70, .75, .60, .60, .50, .65, .70), speed_prior=0.35, vram_prior=24, distilled=False,
        workflows={"t2i": "flux1_dev_t2i"}, license_note="FLUX.1 [dev]: non-commercial license — check before using for products."),
    # ------------------------------------------------------------------ others
    "z_image_turbo_bf16": dict(
        name="Z-Image Turbo", base="z_image", kind=["t2i"], family="z_image",
        requires={"text_encoder": "qwen_3_4b", "vae": "z_image_turbo_ae / ae", "loader": "UNETLoader"},
        defaults={"steps": 8, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple", "resolution": "1280x704"}, prompt_style=NL,
        capabilities={"text_rendering": "good", "reference_images": False, "edit": False, "negative_prompt": False, "max_refs": 0},
        strengths=_s(.85, .70, .50, .70, .35, .50, .45, .75), speed_prior=0.9, vram_prior=14, distilled=True,
        workflows={"t2i": "z_image_turbo_t2i"}, license_note="Z-Image Turbo: check the model card."),
    "krea2_turbo_fp8_scaled": dict(
        name="Krea 2 Turbo (fp8)", base="krea2", kind=["t2i"], family="krea2",
        requires={"text_encoder": "qwen3vl_4b_fp8_scaled (per ComfyUI template)", "vae": "qwen_image_vae", "loader": "UNETLoader"},
        defaults={"steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "resolution": "1344x768"}, prompt_style=NL,
        capabilities={"text_rendering": "fair", "reference_images": "via Krea 2 style-reference LoRA", "edit": False, "negative_prompt": False, "max_refs": 0},
        strengths=_s(.80, .75, .90, .45, .50, .50, .75, .65), speed_prior=0.8, vram_prior=18, distilled=True,
        workflows={"t2i": "krea2_turbo_t2i"}, license_note="Krea 2: check the model card."),
    "krea2_turbo_int8_convrot": dict(
        name="Krea 2 Turbo (int8 convrot)", base="krea2", kind=["t2i"], family="krea2",
        requires={"text_encoder": "qwen3vl_4b_fp8_scaled", "vae": "qwen_image_vae", "loader": "UNETLoader"},
        defaults={"steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "resolution": "1344x768"}, prompt_style=NL,
        capabilities={"text_rendering": "fair", "reference_images": False, "edit": False, "negative_prompt": False, "max_refs": 0},
        strengths=_s(.80, .75, .90, .45, .50, .50, .75, .65), speed_prior=0.8, vram_prior=18, distilled=True,
        workflows={"t2i": "krea2_turbo_t2i_int8"}, license_note="Krea 2: check the model card.", variant_of="krea2_turbo_fp8_scaled"),
    "ideogram4_fp8_scaled": dict(
        name="Ideogram 4 (fp8)", base="ideogram4", kind=["t2i"], family="ideogram4",
        requires={"text_encoder": "qwen3vl_8b (ComfyUI template: qwen3vl_8b_fp8_scaled)", "vae": "flux2-vae",
                  "loader": "UNETLoader x2 (conditional + unconditional) with DualModelGuider"},
        defaults={"steps": 24, "cfg": 7.0, "sampler": "euler", "resolution": "1280x704"}, prompt_style="structured_json",
        capabilities={"text_rendering": "excellent", "reference_images": False, "edit": False, "negative_prompt": False, "max_refs": 0, "safety_filter": True},
        strengths=_s(.50, .50, .70, .98, .50, .60, .50, .60), speed_prior=0.3, vram_prior=22, distilled=False,
        workflows={"t2i": "ideogram4_t2i"}, license_note="Ideogram 4: has a built-in safety filter; check commercial terms on the model card."),
    "ideogram4_nvfp4_mixed": dict(
        name="Ideogram 4 (NVFP4 mixed)", base="ideogram4", kind=["t2i"], family="ideogram4",
        requires={"text_encoder": "qwen3vl_8b", "vae": "flux2-vae", "loader": "UNETLoader x2 (ideogram4_unconditional_nvfp4_mixed for the negative branch)"},
        defaults={"steps": 24, "cfg": 7.0, "sampler": "euler", "resolution": "1280x704"}, prompt_style="structured_json",
        capabilities={"text_rendering": "excellent", "reference_images": False, "edit": False, "negative_prompt": False, "max_refs": 0, "safety_filter": True},
        strengths=_s(.50, .50, .70, .98, .50, .60, .50, .60), speed_prior=0.45, vram_prior=14, distilled=False,
        workflows={"t2i": "ideogram4_t2i_nvfp4"}, license_note="Ideogram 4: see model card.", variant_of="ideogram4_fp8_scaled"),
    "qwen_image_2512_fp8_e4m3fn": dict(
        name="Qwen Image 2512", base="qwen_image", kind=["t2i"], family="qwen_image",
        requires={"text_encoder": "qwen_2.5_vl_7b_fp8_scaled", "vae": "qwen_image_vae", "loader": "UNETLoader"},
        defaults={"steps": 50, "cfg": 4.0, "sampler": "euler", "scheduler": "simple", "resolution": "1328x1328"}, prompt_style=NL,
        capabilities={"text_rendering": "good", "reference_images": False, "edit": False, "negative_prompt": True, "max_refs": 0},
        strengths=_s(.80, .75, .75, .78, .50, .55, .60, .80), speed_prior=0.3, vram_prior=26, distilled=False,
        # the Lightning LoRA turns it into a 4-step draft model (used when the brief says speed matters)
        fast={"lora_id": "Qwen-Image-2512-Lightning-4steps-V1.0-fp32", "steps": 4, "cfg": 1.0},
        workflows={"t2i": "qwen_image_2512_t2i"}, license_note="Qwen-Image-2512: Apache-2.0 (verify on the model card)."),
    "qwen_image_edit_2511_fp8mixed": dict(
        name="Qwen Image Edit 2511", base="qwen_image", kind=["edit"], family="qwen_image_edit",
        requires={"text_encoder": "qwen_2.5_vl_7b_fp8_scaled", "vae": "qwen_image_vae", "loader": "UNETLoader"},
        defaults={"steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "lightning_lora": "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-fp32"},
        prompt_style="edit_instruction",
        capabilities={"text_rendering": "good", "reference_images": True, "edit": True, "negative_prompt": True, "max_refs": 3},
        strengths=_s(.80, .70, .65, .70, .40, .50, .50, .75), speed_prior=0.35, vram_prior=24, distilled=False,
        workflows={"edit": {"1": "qwen_edit_2511_1", "2": "qwen_edit_2511_2", "3": "qwen_edit_2511_3"}},
        license_note="Qwen-Image-Edit: Apache-2.0 (verify on the model card)."),
    "qwen_image_edit_2509_fp8_e4m3fn": dict(
        name="Qwen Image Edit 2509", base="qwen_image", kind=["edit"], family="qwen_image_edit",
        requires={"text_encoder": "qwen_2.5_vl_7b_fp8_scaled", "vae": "qwen_image_vae", "loader": "UNETLoader"},
        defaults={"steps": 4, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "lightning_lora": "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16"},
        prompt_style="edit_instruction",
        capabilities={"text_rendering": "good", "reference_images": True, "edit": True, "negative_prompt": True, "max_refs": 3},
        strengths=_s(.75, .65, .60, .65, .40, .50, .50, .70), speed_prior=0.4, vram_prior=24, distilled=False,
        workflows={}, license_note="Qwen-Image-Edit: Apache-2.0 (verify on the model card).", superseded_by="qwen_image_edit_2511_fp8mixed"),
    # ------------------------------------------------------------------ SDXL family
    "sd_xl_base_1.0": dict(
        name="SDXL 1.0 base", base="sdxl", kind=["t2i"], family="sdxl", requires=SDXL_REQ, prompt_style=TAGS,
        defaults={"steps": 28, "cfg": 6.5, "sampler": "dpmpp_2m", "scheduler": "karras", "resolution": "1216x832"}, capabilities=SDXL_CAPS,
        strengths=_s(.55, .50, .60, .10, .80, .80, .80, .50), speed_prior=0.7, vram_prior=8, distilled=False,
        workflows={"t2i": "sdxl_t2i"}, license_note="SDXL 1.0: CreativeML OpenRAIL++-M."),
    "Juggernaut-XL_v9_RunDiffusionPhoto_v2": dict(
        name="Juggernaut XL v9", base="sdxl", kind=["t2i"], family="sdxl", requires=SDXL_REQ, prompt_style=TAGS,
        defaults={"steps": 30, "cfg": 6.0, "sampler": "dpmpp_2m", "scheduler": "karras", "resolution": "1216x832"}, capabilities=SDXL_CAPS,
        strengths=_s(.72, .65, .50, .10, .60, .60, .60, .65), speed_prior=0.7, vram_prior=8, distilled=False, workflows={"t2i": "sdxl_t2i"},
        license_note="Community checkpoint: see its CivitAI page for commercial terms."),
    "epicrealismXL_vxviiCrystalclear": dict(
        name="epiCRealism XL (Crystal Clear)", base="sdxl", kind=["t2i"], family="sdxl", requires=SDXL_REQ, prompt_style=TAGS,
        defaults={"steps": 30, "cfg": 5.0, "sampler": "dpmpp_2m", "scheduler": "karras", "resolution": "1216x832"}, capabilities=SDXL_CAPS,
        strengths=_s(.72, .62, .45, .10, .55, .55, .55, .65), speed_prior=0.7, vram_prior=8, distilled=False, workflows={"t2i": "sdxl_t2i"},
        license_note="Community checkpoint: see its CivitAI page."),
    "sdxlYamersRealism_version3": dict(
        name="Yamer's Realism XL v3", base="sdxl", kind=["t2i"], family="sdxl", requires=SDXL_REQ, prompt_style=TAGS,
        defaults={"steps": 30, "cfg": 5.5, "sampler": "dpmpp_2m", "scheduler": "karras", "resolution": "1216x832"}, capabilities=SDXL_CAPS,
        strengths=_s(.70, .60, .45, .10, .55, .55, .55, .62), speed_prior=0.7, vram_prior=8, distilled=False, workflows={"t2i": "sdxl_t2i"},
        license_note="Community checkpoint: see its CivitAI page."),
    "DreamShaperXL_Turbo_v2_1": dict(
        name="DreamShaper XL Turbo v2.1", base="sdxl", kind=["t2i"], family="sdxl", requires=SDXL_REQ, prompt_style=TAGS,
        defaults={"steps": 8, "cfg": 2.0, "sampler": "dpmpp_sde", "scheduler": "karras", "resolution": "1216x832"}, capabilities=SDXL_CAPS,
        strengths=_s(.60, .55, .70, .10, .65, .65, .70, .55), speed_prior=0.95, vram_prior=8, distilled=True, workflows={"t2i": "sdxl_t2i"},
        license_note="Community checkpoint: see its CivitAI page."),
    "artUniverse_v80SDXL": dict(
        name="artUniverse XL v8", base="sdxl", kind=["t2i"], family="sdxl", requires=SDXL_REQ, prompt_style=TAGS,
        defaults={"steps": 28, "cfg": 6.5, "sampler": "dpmpp_2m", "scheduler": "karras", "resolution": "1216x832"}, capabilities=SDXL_CAPS,
        strengths=_s(.45, .50, .78, .10, .70, .70, .82, .45), speed_prior=0.7, vram_prior=8, distilled=False, workflows={"t2i": "sdxl_t2i"},
        license_note="Community checkpoint: see its CivitAI page."),
    # ------------------------------------------------------------------ SD 1.5 class (verify before relying on)
    "incredibleWorld_v40": dict(
        name="incredibleWorld v4 (SD 1.5)", base="sd15", kind=["t2i"], family="sd15",
        requires={"text_encoder": "built-in CLIP-L", "vae": "built-in", "loader": "CheckpointLoaderSimple"}, prompt_style=TAGS,
        defaults={"steps": 25, "cfg": 7.0, "sampler": "dpmpp_2m", "scheduler": "karras", "resolution": "768x512"},
        capabilities={"text_rendering": "none", "reference_images": False, "edit": False, "negative_prompt": True, "max_refs": 0},
        strengths=_s(.35, .30, .40, .02, .40, .40, .45, .30), speed_prior=1.0, vram_prior=4, distilled=False, workflows={"t2i": "sd15_t2i"},
        license_note="Community checkpoint: see its CivitAI page.", low_priority=True),
    "realisticDigital_v60": dict(
        name="realisticDigital v6 (SD 1.5)", base="sd15", kind=["t2i"], family="sd15",
        requires={"text_encoder": "built-in CLIP-L", "vae": "built-in", "loader": "CheckpointLoaderSimple"}, prompt_style=TAGS,
        defaults={"steps": 25, "cfg": 7.0, "sampler": "dpmpp_2m", "scheduler": "karras", "resolution": "768x512"},
        capabilities={"text_rendering": "none", "reference_images": False, "edit": False, "negative_prompt": True, "max_refs": 0},
        strengths=_s(.40, .30, .30, .02, .30, .30, .30, .35), speed_prior=1.0, vram_prior=4, distilled=False, workflows={"t2i": "sd15_t2i"},
        license_note="Community checkpoint: see its CivitAI page.", low_priority=True),
}

# helpers / post-processing models (not generators). kind -> used by the post stage or the router's `post` list
HELPERS = {
    "sd_xl_refiner_1.0": ("helper", "SDXL refiner (second-pass detailer; not a standalone generator)"),
    "sam3.1_multiplex_fp16": ("helper", "SAM 3.1 segmentation (found in checkpoints/; not an image generator)"),
    "lotus-depth-d-v1-1": ("controller", "Lotus depth estimation (diffusion_models/)"),
    "seedvr2_3b_int8_convrot": ("upscaler", "SeedVR2 3B restoration/upscale (needs seedvr2_ema_vae_fp16)"),
    "4xRealWebPhoto_v4_dat2": ("upscaler", "4x photo upscaler (DAT2)"),
    "4xUltrasharp_4xUltrasharpV10": ("upscaler", "4x sharp upscaler"),
    "RealESRGAN_x4plus": ("upscaler", "4x Real-ESRGAN"),
    "birefnet": ("helper", "BiRefNet background removal"),
    "model": ("helper", "RMBG-2.0 background removal (RMBG/RMBG-2.0/)"),
    "face_yolov8m": ("helper", "face detector for the face-detail pass"),
    "hand_yolov8s": ("helper", "hand detector for the hand-detail pass"),
    "person_yolov8m-seg": ("helper", "person segmentation masks"),
    "depth_anything_3_mono_large": ("controller", "Depth Anything 3"),
    "moge_2_vitl_normal_fp16": ("controller", "MoGe-2 normals/geometry"),
    "uso-flux1-projector-v1": ("controller", "Flux 1 style+subject reference patch (USO)"),
    "ip-adapter-plus_sdxl_vit-h": ("controller", "SDXL image-prompt reference (needs clip_vision_h)"),
    "ip-adapter-plus_sd15": ("controller", "SD1.5 image-prompt reference"),
    "clip_vision_h": ("helper", "CLIP-ViT-H vision encoder for IP-Adapter"),
}

# style words found in LoRA file names -> routing tags
STYLE_TOKENS = {
    "anime": "anime", "ink": "ink", "drawing": "ink", "stencil": "stencil", "sticker": "sticker", "sewing": "sewn_doll", "wegg": "surreal",
    "surreal": "surreal", "dream": "surreal", "illustration": "illustration", "retro": "illustration", "vector": "vector", "chalk": "chalk",
    "paint": "painterly", "brush": "painterly", "canvas": "painterly", "morisot": "painterly", "melancholy": "dark", "dark": "dark",
    "skeleton": "skeleton", "kodachrome": "film", "skin": "skin_detail", "detail": "detail", "realistic": "photoreal", "relief": "relief",
    "ebony": "dark", "fanta": "fantasy", "disney": "3d_cartoon", "minecraft": "voxel", "3dreal": "3d", "post_apocalyptic": "dark",
    "scenery": "landscape", "turbo": "speedup", "lightning": "speedup", "head": "head_swap", "machinart": "machine", "style_reference": "style_reference",
}
VIDEO_TOKENS = ("ltx", "wan", "minimax", "h3-", "lightx2v", "causvid", "gemma", "ic-lora", "audio_reactive", "lipdub")
