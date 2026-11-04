"""What the planner and the music-video drafter know about prompting the video model and directing shots: prompts/ltx_video_prompting.md (distilled from the prompt-enhancer system prompts
that Lightricks ships with LTX in ComfyUI-LTXVideo, two public LTX 2.5 guides, and film grammar). Edit that file to change what Qwen is told; no code change needed."""
from __future__ import annotations

from pathlib import Path

FILE = Path(__file__).resolve().parent.parent / "prompts" / "ltx_video_prompting.md"
H3_FILE = Path(__file__).resolve().parent.parent / "prompts" / "minimax_h3_prompting.md"

SHORT = ("Motion prompt = ONE flowing paragraph, present tense, in time order (4-8 sentences): the action first, then shot scale/angle, ONE camera move with an endpoint ('pushes slowly toward her until her face fills most of the frame'; "
         "or 'locked off'), the light (one source, one direction), and specific sounds. Plain restrained words, visible behaviour instead of feelings, no bracketed notes, no cuts, no readable text, no complex physics. "
         "Starting from a picture or reference sheet: describe only what moves, never what the picture already shows. Vary shot scale between shots (wide, medium, close-up, insert), keep screen direction and light consistent in a scene.")


def guide() -> str:
    """The text added to the planner's instructions: how to prompt LTX (the default video model) and, when the minimax_h3 workflows exist, how to prompt MiniMax H3."""
    try:
        ltx = FILE.read_text().strip()
    except OSError:
        ltx = SHORT
    try:
        h3 = H3_FILE.read_text().strip()
    except OSError:
        return ltx
    return "## When the shot's video model is LTX (ltx25)\n" + ltx + "\n\n## When the shot's video model is MiniMax H3 (minimax_h3)\n" + h3
