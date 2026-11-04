"""Reading how a picture was made from its file, and using it for a style reference."""
import json, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from orchestrator import imagemeta as M

GRAPH = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux1-dev.safetensors", "weight_dtype": "default"}},
    "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "styles/paint_vector.safetensors", "strength_model": 0.7, "model": ["1", 0]}},
    "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "illus003.safetensors", "strength_model": 0.6, "model": ["2", 0]}},
    "4": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "soft watercolor textures, gentle brushstrokes, a fox by a lantern"}},
    "5": {"class_type": "CLIPTextEncode", "inputs": {"text": ["4", 0], "clip": ["9", 0]}},
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry, low quality", "clip": ["9", 0]}},
    "7": {"class_type": "FluxGuidance", "inputs": {"guidance": 3.5, "conditioning": ["5", 0]}},
    "8": {"class_type": "KSampler", "inputs": {"seed": 5, "steps": 20, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0, "model": ["3", 0], "positive": ["7", 0], "negative": ["6", 0], "latent_image": ["10", 0]}},
    "9": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": "clip_l.safetensors", "clip_name2": "t5xxl_fp16.safetensors", "type": "flux"}},
    "10": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1280, "height": 704, "batch_size": 1}},
    "11": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": "depth.safetensors"}},
}


def png(tmp, **text):
    f = Path(tmp) / "x.png"
    pi = PngInfo()
    for k, v in text.items():
        pi.add_text(k, v)
    Image.new("RGB", (64, 48)).save(f, pnginfo=pi)
    return f


def test_a_comfyui_graph_gives_the_model_loras_text_settings_and_extras():
    f = png(tempfile.mkdtemp(), prompt=json.dumps(GRAPH))
    m = M.read(f)
    assert m["tool"] == "ComfyUI" and m["model"] == "flux1-dev" and m["size"] == [1280, 704] and m["clip"] == ["clip_l", "t5xxl_fp16"]
    assert m["loras"] == [{"name": "paint_vector", "strength": 0.7}, {"name": "illus003", "strength": 0.6}]
    assert m["positive"] == "soft watercolor textures, gentle brushstrokes, a fox by a lantern"          # followed through the guidance node and the string node
    assert m["negative"] == "blurry, low quality"
    assert m["sampler"]["steps"] == 20 and m["sampler"]["sampler_name"] == "euler" and m["sampler"]["guidance"] == 3.5
    assert any("ControlNet: depth" in x for x in m["extra"])
    text = M.summary(m)
    assert "model: flux1-dev" in text and "paint_vector (0.7)" in text and "prompt: \"soft watercolor" in text


def test_a_guider_based_graph_and_a_workflow_only_file_are_read_too():
    g = {"1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "flux2-dev-Q5_K_M.gguf"}},
         "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a bright 90s kitchen"}},
         "3": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["2", 0]}},
         "4": {"class_type": "SamplerCustomAdvanced", "inputs": {"guider": ["3", 0], "noise": ["5", 0]}},
         "5": {"class_type": "RandomNoise", "inputs": {"noise_seed": 9}}}
    m = M.read(png(tempfile.mkdtemp(), prompt=json.dumps(g)))
    assert m["model"] == "flux2-dev-Q5_K_M" and m["positive"] == "a bright 90s kitchen"
    wf = {"nodes": [{"id": 1, "type": "CheckpointLoaderSimple", "widgets_values": ["sdxl_base.safetensors"]}, {"id": 2, "type": "CLIPTextEncode", "widgets_values": ["a red barn"]},
                    {"id": 3, "type": "LoraLoader", "widgets_values": ["ink.safetensors", 0.8, 0.8]}]}
    m = M.read(png(tempfile.mkdtemp(), workflow=json.dumps(wf)))
    assert m["model"] == "sdxl_base" and m["positive"] == "a red barn" and m["loras"][0]["name"] == "ink"


def test_a1111_text_and_invokeai_json():
    params = "masterpiece, a castle <lora:ink_style:0.8>, misty\nNegative prompt: blurry, text\nSteps: 28, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 6.5, Seed: 123, Size: 832x1216, Model: dreamshaperXL, Model hash: abc"
    m = M.read(png(tempfile.mkdtemp(), parameters=params))
    assert m["tool"].startswith("A1111") and m["positive"] == "masterpiece, a castle , misty" and m["negative"] == "blurry, text" and m["model"] == "dreamshaperXL"
    assert m["loras"] == [{"name": "ink_style", "strength": 0.8}] and m["size"] == [832, 1216] and m["sampler"]["CFG scale"] == "6.5" and m["sampler"]["Steps"] == "28"
    inv = {"positive_prompt": "an owl", "negative_prompt": "", "model": {"model_name": "sd-xl", "base_model": "sdxl"}, "steps": 30, "cfg_scale": 7, "width": 512, "height": 512}
    m = M.read(png(tempfile.mkdtemp(), invokeai_metadata=json.dumps(inv)))
    assert m["tool"] == "InvokeAI" and m["positive"] == "an owl" and m["model"] == "sd-xl"


def test_pictures_with_nothing_embedded_or_with_only_another_tools_notes():
    f = Path(tempfile.mkdtemp()) / "plain.png"
    Image.new("RGB", (8, 8)).save(f)
    assert M.read(f) is None and M.read(Path("/nonexistent.png")) is None and M.summary(None) == ""
    m = M.read(png(tempfile.mkdtemp(), Comment='{"prompt":"a cereal box","mode":"edit"}'))
    assert m["tool"] is None and "embedded note: {\"prompt\":\"a cereal box\"" in M.summary(m)


def test_what_is_installed_here_is_matched_by_file_name():
    reg = {"flux1-dev": {"id": "flux1-dev", "kind": "t2i", "ready": True, "base": "flux1", "path": "diffusion_models/flux1-dev.safetensors"},
           "paint_vector": {"id": "paint_vector", "kind": "lora", "base": "flux1", "path": "loras/paint_vector.safetensors"},
           "illus003": {"id": "illus003", "kind": "lora", "base": "sdxl", "path": "loras/illus003.safetensors"}}
    got = M.match_installed({"model": "flux1-dev", "loras": [{"name": "paint_vector", "strength": 0.7}, {"name": "illus003", "strength": 0.6}, {"name": "gone_lora", "strength": 1}]}, reg)
    assert got["model_id"] == "flux1-dev" and got["model_base"] == "flux1" and [l["id"] for l in got["loras"]] == ["paint_vector", "illus003"] and got["missing"] == ["gone_lora"]
    assert got["loras"][0]["name"] == "paint_vector.safetensors"
    none = M.match_installed({"model": "someone_elses_model", "loras": []}, reg)
    assert none["model_id"] is None and none["missing"] == ["someone_elses_model"]
