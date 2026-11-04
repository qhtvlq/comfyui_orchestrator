"""Writes the two motion-control workflows used by the choreographed-motion bake-off (the third, LTX, is the existing ltx25_control):

  wan_vace_control : Wan 2.1 VACE 14B repaints a rough control video, the keyframe is the reference image
  h3_motion_ref    : MiniMax H3 reference-to-video, the keyframe is <Picture 1>, the control video is <Video 1>

Run: python3 scripts/build_motion_workflows.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "workflows"

WAN_NEG = ("overexposed, static, blurry details, subtitles, style, artwork, painting, still frame, overall gray, worst quality, low quality, JPEG artifacts, ugly, incomplete, "
           "extra fingers, poorly drawn hands, poorly drawn face, deformed, disfigured, malformed limbs, fused fingers, cluttered background, three legs")


def resize(src, w=832, h=480):
    return {"class_type": "ResizeImageMaskNode", "inputs": {"resize_type": "scale dimensions", "scale_method": "lanczos", "input": src,
                                                           "resize_type.width": w, "resize_type.height": h, "resize_type.crop": "center"}}


wan = {
    "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.1_vace_14B_fp16.safetensors", "weight_dtype": "fp8_e4m3fn"}},
    "lora": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["unet", 0], "lora_name": "Wan21_CausVid_14B_T2V_lora_rank32.safetensors", "strength_model": 0.3}},
    "shift": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["lora", 0], "shift": 8.0}},
    "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
    "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
    "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": "A video."}},
    "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": WAN_NEG}},
    "video": {"class_type": "LoadVideo", "inputs": {"file": "example.mp4"}},
    "comp": {"class_type": "GetVideoComponents", "inputs": {"video": ["video", 0]}},
    "resize": resize(["comp", 0]),
    "start": {"class_type": "LoadImage", "inputs": {"image": "start.png"}},
    "start_resize": resize(["start", 0]),
    "vace": {"class_type": "WanVaceToVideo", "inputs": {"positive": ["pos", 0], "negative": ["neg", 0], "vae": ["vae", 0], "width": 832, "height": 480, "length": 81, "batch_size": 1,
                                                     "strength": 1.0, "control_video": ["resize", 0], "reference_image": ["start_resize", 0]}},
    "ks": {"class_type": "KSampler", "inputs": {"model": ["shift", 0], "seed": 1, "steps": 4, "cfg": 1.0, "sampler_name": "uni_pc", "scheduler": "simple",
                                               "positive": ["vace", 0], "negative": ["vace", 1], "latent_image": ["vace", 2], "denoise": 1.0}},
    "trim": {"class_type": "TrimVideoLatent", "inputs": {"samples": ["ks", 0], "trim_amount": ["vace", 3]}},
    "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["trim", 0], "vae": ["vae", 0]}},
    "make": {"class_type": "CreateVideo", "inputs": {"images": ["dec", 0], "fps": 16}},
    "out": {"class_type": "SaveVideo", "inputs": {"video": ["make", 0], "filename_prefix": "video/Wan_VACE_motion", "format": "auto", "format.codec": "auto"}},
}
wan_meta = {
    "title": "Wan 2.1 VACE 14B — motion-controlled render (repaints a rough control video, the keyframe is the reference)",
    "stage": "video_fix", "kind": "video", "family": "wan_vace",
    "description": "Repaints a rough control video (a cut-out of the subject moved along a planned path, or a flat silhouette) realistically; the keyframe supplies the look and identity. 16 fps, 81 frames (~5 s), no sound. Used by the choreographed motion mode, never picked for ordinary shots.",
    "params": {"control": [["video", "file"]], "image": [["start", "image"]], "prompt": [["pos", "text"]], "negative": [["neg", "text"]], "seed": [["ks", "seed"]],
              "width": [["resize", "resize_type.width"], ["start_resize", "resize_type.width"], ["vace", "width"]],
              "height": [["resize", "resize_type.height"], ["start_resize", "resize_type.height"], ["vace", "height"]],
              "length": [["vace", "length"]], "steps": [["ks", "steps"]], "lora_strength": [["lora", "strength_model"]], "strength": [["vace", "strength"]]},
    "defaults": {"width": 832, "height": 480, "length": 81, "steps": 4, "lora_strength": 0.3, "strength": 1.0},
    "output": "out", "needs": ["control", "image"], "name": "wan_vace_control",
}

h3 = {
    "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
    "lora": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["unet", 0], "strength_model": 1.0, "lora_name": "minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"}},
    "shift": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["lora", 0], "shift_video": 12, "shift_audio": 3}},
    "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
    "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
    "avae": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
    "secs": {"class_type": "PrimitiveFloat", "inputs": {"value": 5.0}},
    "frames": {"class_type": "ComfyMathExpression", "inputs": {"values.a": ["secs", 0], "expression": "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17"}},
    "video": {"class_type": "LoadVideo", "inputs": {"file": "example.mp4"}},
    "comp": {"class_type": "GetVideoComponents", "inputs": {"video": ["video", 0]}},
    "start": {"class_type": "LoadImage", "inputs": {"image": "start.png"}},
    "ref": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {"clip": ["clip", 0], "vae": ["vae", 0], "audio_vae": ["avae", 0], "prompt": "", "width": 960, "height": 544,
                                                                 "length": ["frames", 1], "ref_image_size": "match", "ref_images.ref_image_0": ["start", 0],
                                                                 "ref_videos.ref_video_0": ["comp", 0]}},
    "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
    "sel": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
    "sched": {"class_type": "BasicScheduler", "inputs": {"model": ["shift", 0], "scheduler": "simple", "steps": 6, "denoise": 1}},
    "guider": {"class_type": "BasicGuider", "inputs": {"model": ["shift", 0], "conditioning": ["ref", 0]}},
    "sample": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sel", 0], "sigmas": ["sched", 0], "latent_image": ["ref", 1]}},
    "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
    "adec": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["sample", 0], "vae": ["avae", 0]}},
    "make": {"class_type": "CreateVideo", "inputs": {"images": ["dec", 0], "audio": ["adec", 0], "fps": 24, "bit_depth": 8}},
    "out": {"class_type": "SaveVideo", "inputs": {"video": ["make", 0], "filename_prefix": "video/MiniMax_H3_motion", "format": "auto", "format.codec": "auto"}},
}
h3_meta = {
    "title": "MiniMax H3 — motion-referenced render (the keyframe is <Picture 1>, a rough control video is <Video 1>)",
    "stage": "video_fix", "kind": "video", "family": "minimax_h3",
    "description": "MiniMax H3 reference-to-video with the keyframe as a picture reference and a rough control video as a video reference; the prompt must name them (<Picture 1>, <Video 1>). 24 fps, with generated sound. Used by the choreographed motion mode, never picked for ordinary shots.",
    "params": {"control": [["video", "file"]], "image": [["start", "image"]], "prompt": [["ref", "prompt"]], "seed": [["noise", "noise_seed"]],
              "width": [["ref", "width"]], "height": [["ref", "height"]], "duration": [["secs", "value"]], "steps": [["sched", "steps"]]},
    "defaults": {"width": 960, "height": 544, "duration": 5, "steps": 6},
    "limits": {"min_seconds": 3, "max_seconds": 15},
    "output": "out", "needs": ["control", "image"], "name": "h3_motion_ref",
}

for name, api, meta in (("wan_vace_control", wan, wan_meta), ("h3_motion_ref", h3, h3_meta)):
    (OUT / f"{name}.json").write_text(json.dumps(api, indent=1))
    (OUT / f"{name}.meta.json").write_text(json.dumps(meta, indent=2))
    print("wrote", name)
