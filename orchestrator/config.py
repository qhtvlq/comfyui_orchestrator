"""Runtime configuration (config.json next to the project root; created on first run)."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, fields, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.json"


@dataclass
class Config:
    ollama_url: str = "http://localhost:11434"
    llm_provider: str = "ollama"       # "ollama" | "openai_compatible"
    llm_base_url: str = ""             # OpenAI-compatible API base URL
    comfy_url: str = "http://localhost:8188"

    # --- model roles ---------------------------------------------------------------
    critic_model: str = ""             # empty = use planner_model
    critic_ctx: int = 0                # 0 = use planner_ctx

    # --- models -------------------------------------------------------------------
    # Big multimodal model: chats with you, writes the script/shots, and reviews outputs.
    planner_model: str = "qwen3.8-27b-vl:q5kxl"  # the GGUF + mmproj pairing (see README: vision setup)
    planner_ctx: int = 49152
    planner_think: bool = True          # show/stream the model's reasoning in the chat
    planner_keep_alive: str = "30m"
    # Small model that sits in VRAM next to ComfyUI while it renders (dispatch decisions / failure triage).
    #   "lazy"   = only load it when a decision is genuinely needed (several candidate workflows, or an error)
    #   "always" = keep it loaded for the whole generation phase
    #   "off"    = purely deterministic dispatch, never loads a runner
    runner_model: str = "llama3.1:latest"
    runner_mode: str = "lazy"
    runner_ctx: int = 8192

    # --- review loop --------------------------------------------------------------
    auto_answer_s: int = 120            # when the assistant asks you something and you do not reply for this many seconds, it goes ahead with its own recommendation (0 = never)
    auto_gates: list = field(default_factory=lambda: ["brief", "script", "voices", "style", "references", "keyframes"])   # decisions the same timer makes for you ("review" is not in the list: the finished film is yours to approve)
    auto_answer_max: int = 3            # at most this many automatic replies in a row (resets when you speak)
    auto_review: bool = False           # OFF by default: when on, Qwen (vision) looks at every keyframe / clip and the shot is re-rendered until it passes (up to max_attempts). Turn on in Settings → Critic.
    style_variants: int = 3             # each style sample is drawn this many times (same prompt, different seeds) and Qwen picks the best take to show (1 = draw once)
    style_attempts: int = 2             # style samples: drawn once; a second try only for a sample that leaves out part of the scene (flaws are flagged, not redrawn: they are for choosing a look)
    max_attempts: int = 4               # generations per shot per stage (1 original + 3 revisions), then best-of + needs_review
    min_score: int = 7                  # reviewer score (1-10) required to accept a result
    review_frames: int = 4              # evenly spaced frames BETWEEN the first and last frame of a clip (more are added past 5 s)
    review_max_side: int = 896          # downscale before sending images to the VLM (detail matters for counting limbs/tails)

    # --- critic (see prompts/critic/*.txt) ---------------------------------------
    critic_crops: bool = True           # also run the anatomy check on a zoomed crop around every detected subject
    critic_style_check: bool = True
    critic_video_checks: list = field(default_factory=lambda: ["anatomy", "start_match", "identity", "motion", "morphing", "camera"])
    critic_audio_checks: bool = True    # speech-recognition based content/sync checks on lip-sync clips
    storyboard_review: bool = True      # text-only storyboard checks right after the planner saves a plan
    video_lora_experimental: bool = False  # offer video LoRAs made for LTX 2.3 on the LTX 2.5 model (untested combination)
    final_continuity_review: bool = True  # compare last/first frames across cuts when the movie is assembled
    escalate_after: int = 3             # this many shots failing the same consistency check => stop and re-check the storyboard

    # --- output -------------------------------------------------------------------
    video_family: str = "ltx25"         # default video model family for new projects: "ltx25" | "minimax_h3" (per project/shot override in the UI)
    aspect: str = "16:9"                # default for new projects ("16:9" | "9:16" | "1:1")
    velorn_dir: str = "~/Velorn"         # where "Open in Velorn" writes the project folders (velorn_export.py)
    final_audio: str = "auto"           # "auto" | "master" | "clips"

    # --- image model routing (see img_gen_models.md) ------------------------------------
    models_dir: str = str(Path.home() / "ComfyUI" / "models")   # scanned on startup into model_registry.json
    auto_route: bool = True             # pick + lock a look (model + LoRAs) per project before the first image
    edit_fallback: bool = False         # False: a shot drawn by the look's edit model (Flux 3) keeps retrying with it; True: switch model / strategy after fallback_after failures
    fallback_after: int = 2             # failed attempts with the same model before switching to the next fallback
    swap_precheck: bool = True          # replace strategy: the critic first checks whether the scene's subject already matches its reference; only mismatches are swapped
    auto_layout: bool = False           # escalate shots that keep failing adherence to layout-controlled rendering (experimental: slow, not yet shown to beat the normal path)
    choreo_engine: str = "ltx"          # choreographed motion shots: which model repaints the Blender animatic: "ltx" (default, faster, truer to the keyframe) | "h3" (MiniMax H3)
    ref_mode: str = "direct"            # how reference images are used: "auto" | "direct" (edit model sees refs) | "replace" (look model draws the scene, Qwen swaps in the reference)

    # --- paths --------------------------------------------------------------------
    projects_dir: str = str(ROOT / "projects")
    workflows_dir: str = str(ROOT / "workflows")
    whisper_python: str = str(Path.home() / "whisper" / "bin" / "python")
    whisper_model: str = "small"

    host: str = "127.0.0.1"
    port: int = 8777

    def to_dict(self) -> dict:
        return asdict(self)


def load() -> Config:
    cfg = Config()
    if CONFIG_PATH.exists():
        try:
            raw = json.loads(CONFIG_PATH.read_text())
            known = {f.name for f in fields(Config)}
            for k, v in raw.items():
                if k in known:
                    setattr(cfg, k, v)
        except Exception as e:  # corrupt file -> fall back to defaults, don't crash the app
            print(f"[config] ignoring unreadable {CONFIG_PATH}: {e}")
    for k in ("models_dir", "whisper_python", "projects_dir", "workflows_dir", "velorn_dir"):   # allow "~/..." in config.json
        setattr(cfg, k, str(Path(getattr(cfg, k)).expanduser()))
    return cfg


def save(cfg: Config) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg.to_dict(), indent=2))


ASPECTS = {  # (width, height) — LTX needs multiples of 32
    "16:9": (1280, 704),
    "9:16": (704, 1280),
    "1:1": (960, 960),
}
