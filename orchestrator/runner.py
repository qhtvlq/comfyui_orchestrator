"""Runner: dispatch + failure triage while ComfyUI owns the GPU.

Most decisions are deterministic. The small runner model (loaded next to ComfyUI) is consulted only when a
decision is genuinely ambiguous: several candidate workflows fit a shot, or a job failed with an unfamiliar error.
"""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from .workflows import Workflow

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

PICK_SCHEMA = {"type": "object", "properties": {"workflow": {"type": "string"}, "reason": {"type": "string"}}, "required": ["workflow"]}
TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {"action": {"type": "string", "enum": ["retry_new_seed", "retry_smaller", "give_up"]}, "reason": {"type": "string"}},
    "required": ["action", "reason"],
}


class Runner:
    def __init__(self, app: "App"):
        self.app = app

    @property
    def enabled(self) -> bool:
        return self.app.cfg.runner_mode != "off" and bool(self.app.cfg.runner_model)

    async def _ask(self, system: str, user: str, schema: dict) -> dict | None:
        if not self.enabled:
            return None
        cfg = self.app.cfg
        try:
            await self.app.vram.to_comfy(with_runner=True)
            m = await self.app.ollama.chat(cfg.runner_model, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                                           think=False, fmt=schema, options={"num_ctx": cfg.runner_ctx, "temperature": 0}, keep_alive="30m")
            return json.loads(m["content"])
        except Exception as e:
            self.app.log(f"runner model unavailable ({e}); using deterministic choice")
            return None

    async def pick_workflow(self, shot: dict, stage: str, candidates: list[Workflow]) -> Workflow:
        if len(candidates) == 1:
            return candidates[0]
        listing = "\n".join(f"- {w.name}: {w.meta.get('description', '')}" for w in candidates)
        out = await self._ask(
            "You dispatch render jobs to ComfyUI workflows. Choose the single best workflow for the job. Answer in JSON.",
            f"Job ({stage}): {shot['title']} — {shot['description']}\nKind: {shot['kind']}; reference images: {len(shot['refs'])}; "
            f"has audio segment: {shot.get('audio_start') is not None}\nPrompt: {shot['keyframe_prompt' if stage == 'keyframe' else 'motion_prompt']}\n\n"
            f"Candidates:\n{listing}", PICK_SCHEMA)
        if out:
            for w in candidates:
                if w.name == out.get("workflow"):
                    self.app.log(f"runner picked {w.name}: {out.get('reason', '')}")
                    return w
        return candidates[0]

    async def triage(self, error: str, attempt: int, size: tuple[int, int]) -> dict:
        low = error.lower()
        if "out of memory" in low or "oom" in low or "allocat" in low:
            return {"action": "retry_smaller", "reason": "GPU out of memory"}
        if re.search(r"not found|not installed|missing|value not in list|required input is missing|invalid prompt", low):
            return {"action": "give_up", "reason": "workflow/model problem — retrying will not help"}
        out = await self._ask(
            "You supervise ComfyUI render jobs. A job failed. Decide: retry_new_seed (transient / random failure), retry_smaller "
            "(likely resource problem: lower the resolution), or give_up (configuration problem). Answer in JSON.",
            f"Attempt {attempt}. Canvas {size[0]}x{size[1]}. Error:\n{error[:1200]}", TRIAGE_SCHEMA)
        return out or {"action": "retry_new_seed" if attempt < 2 else "give_up", "reason": "default policy"}
