#!/usr/bin/env python3
"""Regenerate workflows/*.json (+ .meta.json) from ComfyUI's bundled templates.

Needs a running ComfyUI (for /object_info). Usage:  python scripts/build_bundled_workflows.py
"""
import copy, json, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orchestrator.ui2api import ui_to_api, prune_unreachable  # noqa: E402
from orchestrator import config  # noqa: E402

COMFY = config.load().comfy_url
TEMPLATE_DIRS = [
    Path.home() / "ComfyUI/venv/lib/python3.12/site-packages/comfyui_workflow_templates_json/templates",
]
OUT = ROOT / "workflows"


def template(name):
    for d in TEMPLATE_DIRS:
        if (d / f"{name}.json").exists():
            return json.loads((d / f"{name}.json").read_text())
    raise SystemExit(f"template {name} not found in {TEMPLATE_DIRS}")


def set_mode(ui, node_id, mode):
    for n in ui["nodes"]:
        if n["id"] == node_id:
            n["mode"] = mode
            return
    raise KeyError(node_id)


def build(oi, src, enable=(), disable=()):
    ui = template(src)
    for i in enable:
        set_mode(ui, i, 0)
    for i in disable:
        set_mode(ui, i, 4)
    return ui_to_api(ui, oi)


def setin(api, node, name, value):
    api[node]["inputs"][name] = value


def save(name, api, meta):
    (OUT / f"{name}.json").write_text(json.dumps(api, indent=1))
    meta["name"] = name
    (OUT / f"{name}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {name}: {len(api)} nodes")


def main():
    oi = json.load(urllib.request.urlopen(f"{COMFY}/object_info"))

    # ---- Flux.2 Klein 9B text -> image -------------------------------------------------
    a = build(oi, "image_flux2_klein_text_to_image", enable=[77, 78], disable=[75, 9])
    setin(a, "77:70", "unet_name", "flux-2-klein-9b-fp8.safetensors")
    setin(a, "77:71", "clip_name", "qwen_3_8b_fp8mixed.safetensors")
    save("flux2_klein_t2i", a, {
        "title": "Flux.2 Klein 9B — text to image",
        "stage": "keyframe", "kind": "image",
        "description": "Fast (4-step) text-to-image. Use for keyframes/stills when the shot has NO reference images.",
        "params": {
            "prompt": [["76", "value"]],
            "width": [["77:68", "value"]], "height": [["77:69", "value"]],
            "seed": [["77:73", "noise_seed"]],
        },
        "defaults": {"width": 1280, "height": 704},
        "output": "78", "max_refs": 0,
    })

    # ---- Flux.2 Klein 9B image edit with 1 / 2 reference images -----------------------
    for name, extra, refs in (("flux2_klein_edit1", {}, 1), ("flux2_klein_edit2", {"enable": [92, 122], "disable": [75, 9]}, 2)):
        a = build(oi, "image_flux2_klein_image_edit_9b_distilled", **extra)
        pre = "92" if refs == 2 else "75"
        a_out = "122" if refs == 2 else "9"
        # make output size explicit instead of following the reference image
        scale_ids = {"75": ("66", "62", "99"), "92": ("113", "102", "114")}[pre]
        lat, sched, _ = scale_ids
        setin(a, f"{pre}:{lat}", "width", 1280); setin(a, f"{pre}:{lat}", "height", 704)
        setin(a, f"{pre}:{sched}", "width", 1280); setin(a, f"{pre}:{sched}", "height", 704)
        prompt_node = f"{pre}:74" if refs == 1 else f"{pre}:109"
        seed_node = f"{pre}:73" if refs == 1 else f"{pre}:106"
        params = {
            "prompt": [[prompt_node, "text"]],
            "width": [[f"{pre}:{lat}", "width"], [f"{pre}:{sched}", "width"]],
            "height": [[f"{pre}:{lat}", "height"], [f"{pre}:{sched}", "height"]],
            "seed": [[seed_node, "noise_seed"]],
            "ref1": [["76", "image"]],
        }
        if refs == 2:
            params["ref2"] = [["121", "image"]]
        save(name, a, {
            "title": f"Flux.2 Klein 9B — image edit ({refs} reference{'s' if refs > 1 else ''})",
            "stage": "keyframe", "kind": "image",
            "description": (
                "Image generation conditioned on reference image(s): keeps the character/product/style from the reference "
                "while following the prompt (write the prompt as an EDIT instruction, e.g. 'the same woman now standing on a "
                "rooftop at dusk, wide shot'). Use for keyframes when the shot has reference images."
            ),
            "params": params, "defaults": {"width": 1280, "height": 704},
            "output": a_out, "max_refs": refs, "min_refs": refs,
        })

    # ---- Flux.2 Klein edit with 3 references (character + location + prop) --------------
    a = build(oi, "image_flux2_klein_image_edit_9b_distilled", enable=[92, 122], disable=[75, 9])
    for k, v in (("92:113", 1280), ("92:102", 1280)):
        setin(a, k, "width", v)
    for k in ("92:113", "92:102"):
        setin(a, k, "height", 704)
    a["123"] = {"class_type": "LoadImage", "inputs": {"image": "example.png"}, "_meta": {"title": "reference 3"}}
    a["92:140"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"upscale_method": "lanczos", "megapixels": 1, "resolution_steps": 1, "image": ["123", 0]}}
    a["92:141"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["92:140", 0], "vae": ["92:110", 0]}}
    a["92:142"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["92:131", 0], "latent": ["92:141", 0]}}
    a["92:143"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["92:129", 0], "latent": ["92:141", 0]}}
    setin(a, "92:103", "positive", ["92:142", 0])
    setin(a, "92:103", "negative", ["92:143", 0])
    save("flux2_klein_edit3", a, {
        "title": "Flux.2 Klein 9B — image edit (3 references)",
        "stage": "keyframe", "kind": "image",
        "description": "Like the 2-reference edit, with a third reference (typically character + location + prop).",
        "params": {
            "prompt": [["92:109", "text"]],
            "width": [["92:113", "width"], ["92:102", "width"]], "height": [["92:113", "height"], ["92:102", "height"]],
            "seed": [["92:106", "noise_seed"]],
            "ref1": [["76", "image"]], "ref2": [["121", "image"]], "ref3": [["123", "image"]],
        },
        "defaults": {"width": 1280, "height": 704}, "output": "122", "max_refs": 3, "min_refs": 3,
    })

    # ---- LTX 2.5 image -> video ----------------------------------------------------------
    def ltx25_base():
        a = build(oi, "video_ltx2_5_i2v")
        # drop the built-in LLM prompt-enhancer branch: we write the prompts ourselves
        for k in ("398:380", "398:393", "398:383", "398:382"):
            a.pop(k, None)
        setin(a, "398:364", "text", ["398:376", 0])
        # explicit canvas + fractional duration instead of the ResolutionSelector node
        setin(a, "398:372", "value", 1280)
        setin(a, "398:360", "value", 704)
        a["398:362"] = {"class_type": "PrimitiveFloat", "inputs": {"value": 5.0}, "_meta": {"title": "duration"}}
        return a

    a = prune_unreachable(ltx25_base(), oi)
    save("ltx25_i2v", a, {
        "title": "LTX 2.5 22B distilled — image to video (with generated audio)",
        "stage": "video", "kind": "video", "family": "ltx25",
        "description": (
            "Animates a keyframe image into a video clip (with ambient audio/sfx). Use for ANY shot that does not need "
            "lip-sync to a supplied audio track. The prompt should describe motion, camera movement and sound, not the static look."
        ),
        "params": {
            "prompt": [["398:376", "value"]], "image": [["395", "image"]],
            "width": [["398:372", "value"]], "height": [["398:360", "value"]],
            "duration": [["398:362", "value"]], "fps": [["398:361", "value"]],
            "seed": [["398:339", "noise_seed"]], "negative": [["398:373", "text"]],
        },
        "negative_base": "pc game, console game, video game, cartoon, childish, ugly",
        "defaults": {"width": 1280, "height": 704, "fps": 24, "duration": 5},
        "limits": {"min_seconds": 2, "max_seconds": 10},
        "output": "75", "needs": ["image"],
    })

    # ---- LTX 2.5 image + audio -> video (lip-sync / talking / singing) -------------------
    a = ltx25_base()
    a["900"] = {"class_type": "LoadAudio", "inputs": {"audio": "example.wav"}, "_meta": {"title": "audio"}}
    a["901"] = {"class_type": "TrimAudioDuration", "inputs": {"audio": ["900", 0], "start_index": 0.0, "duration": ["398:362", 0]}}
    a["902"] = {"class_type": "LTXVAudioVAEEncode", "inputs": {"audio": ["901", 0], "audio_vae": ["398:386", 0]}}
    a["903"] = {"class_type": "SolidMask", "inputs": {"value": 0, "width": ["398:372", 0], "height": ["398:360", 0]}}
    a["904"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["902", 0], "mask": ["903", 0]}}
    setin(a, "398:377", "audio_latent", ["904", 0])  # first-pass AV latent now carries the real audio
    a = prune_unreachable(a, oi)
    save("ltx25_ia2v", a, {
        "title": "LTX 2.5 22B distilled — image + audio to video (lip-sync)",
        "stage": "video", "kind": "video", "family": "ltx25", "lipsync": True,
        "description": (
            "Makes the character in the keyframe speak/sing the supplied audio segment (lip-sync). Use ONLY for shots whose "
            "audio_start/audio_end point into the user's audio file and a face is visible. The prompt should describe the "
            "performance, expression, gestures and camera — the audio drives the mouth."
        ),
        "params": {
            "prompt": [["398:376", "value"]], "image": [["395", "image"]], "audio": [["900", "audio"]],
            "width": [["398:372", "value"]], "height": [["398:360", "value"]],
            "duration": [["398:362", "value"]], "fps": [["398:361", "value"]],
            "audio_start": [["901", "start_index"]],
            "seed": [["398:339", "noise_seed"]], "negative": [["398:373", "text"]],
        },
        "negative_base": "pc game, console game, video game, cartoon, childish, ugly",
        "defaults": {"width": 1280, "height": 704, "fps": 24, "duration": 5},
        "limits": {"min_seconds": 2, "max_seconds": 12},
        "output": "75", "needs": ["image", "audio"],
    })


    # ---- MiniMax H3 (first frame -> video + audio; optional audio anchoring for lip-sync) -----------------
    def h3_graph(lipsync: bool):
        g = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "example.png"}, "_meta": {"title": "first frame"}},
            "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
            "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "strength_model": 1.0,
                  "lora_name": "minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"}},
            "4": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["3", 0], "shift_video": 12, "shift_audio": 3}},
            "5": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
            "6": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
            "7": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
            "8": {"class_type": "PrimitiveFloat", "inputs": {"value": 5.0}, "_meta": {"title": "duration (s)"}},
            # frame count on the model's 17k+5 grid, same expression as ComfyUI's own template
            "9": {"class_type": "ComfyMathExpression", "inputs": {"values.a": ["8", 0],
                  "expression": "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17"}},
            "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["5", 0], "vae": ["6", 0], "prompt": "", "width": 960, "height": 544,
                   "length": ["9", 1], "first_frame": ["1", 0]}},
            "11": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
            "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
            "13": {"class_type": "BasicScheduler", "inputs": {"model": ["4", 0], "scheduler": "simple", "steps": 6, "denoise": 1}},
            "14": {"class_type": "BasicGuider", "inputs": {"model": ["4", 0], "conditioning": ["10", 0]}},
            "15": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["11", 0], "guider": ["14", 0], "sampler": ["12", 0],
                   "sigmas": ["13", 0], "latent_image": ["10", 1]}},
            "16": {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["6", 0]}},
            "17": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["15", 0], "vae": ["7", 0]}},
            "18": {"class_type": "CreateVideo", "inputs": {"images": ["16", 0], "audio": ["17", 0], "fps": 24, "bit_depth": 8}},
            "19": {"class_type": "SaveVideo", "inputs": {"video": ["18", 0], "filename_prefix": "video/MiniMax_H3", "format": "auto", "format.codec": "auto"}},
        }
        if lipsync:  # anchor the supplied soundtrack from frame 0: the audio then drives the mouth
            g["20"] = {"class_type": "LoadAudio", "inputs": {"audio": "example.wav"}}
            g["21"] = {"class_type": "TrimAudioDuration", "inputs": {"audio": ["20", 0], "start_index": 0.0, "duration": ["8", 0]}}
            g["22"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {"positive": ["10", 0], "latent": ["10", 1], "frame_idx": 0,
                       "vae": ["6", 0], "audio_vae": ["7", 0], "audio": ["21", 0]}}
            g["14"]["inputs"]["conditioning"] = ["22", 0]
        return g

    common = {"width": [["10", "width"]], "height": [["10", "height"]], "prompt": [["10", "prompt"]], "image": [["1", "image"]],
              "duration": [["8", "value"]], "seed": [["11", "noise_seed"]]}
    save("h3_i2v", h3_graph(False), {
        "title": "MiniMax H3 (turbo) — image to video with generated audio",
        "stage": "video", "kind": "video", "family": "minimax_h3",
        "description": ("MiniMax H3 image-to-video with generated sound. Strong at natural motion and realism; the prompt should describe "
                        "action, camera movement and sound. Clips of 3-15 s. Use when the shot does not need lip-sync to a supplied audio track."),
        "params": {**common}, "megapixels": 0.6, "defaults": {"duration": 5},
        "limits": {"min_seconds": 3, "max_seconds": 15}, "output": "19", "needs": ["image"],
    })
    ls = h3_graph(True)
    save("h3_ia2v", ls, {
        "title": "MiniMax H3 (turbo) — image + audio to video (lip-sync)",
        "stage": "video", "kind": "video", "family": "minimax_h3", "lipsync": True,
        "description": ("MiniMax H3 with the supplied audio segment anchored to the clip so the character speaks/sings it. Use ONLY for shots "
                        "with audio_start/audio_end and a visible face; the prompt describes performance, expression and camera."),
        "params": {**common, "audio": [["20", "audio"]], "audio_start": [["21", "start_index"]]},
        "megapixels": 0.6, "defaults": {"duration": 5}, "limits": {"min_seconds": 3, "max_seconds": 15}, "output": "19", "needs": ["image", "audio"],
    })


if __name__ == "__main__":
    main()
