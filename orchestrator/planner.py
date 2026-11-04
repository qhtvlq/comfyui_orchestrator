"""The planner: a multimodal chat agent (big model) that talks with the user, writes the script, splits it
into shots and saves them to the project through tool calls."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import AsyncIterator, TYPE_CHECKING

from . import videoprompting, continuity, entity_links, imagemeta, media, reposition, transcripts, videoloras
from .ollama import OllamaError
from .store import Project, new_shot, new_entity, now, ENTITY_TYPES, ENTITY_PRIORITY

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

SHOT_PROPS = {
    "title": {"type": "string", "description": "Short name, e.g. 'Rooftop reveal'"},
    "description": {"type": "string", "description": "What happens in this shot, 1-2 sentences (for the human)"},
    "kind": {"type": "string", "enum": ["video", "lipsync", "image"],
             "description": "video = animated clip; lipsync = character performs a segment of the supplied audio; image = still only"},
    "duration": {"type": "number", "description": "Clip length in seconds"},
    "keyframe_prompt": {"type": "string", "description": "Self-contained prompt for the still frame this shot starts from"},
    "motion_prompt": {"type": "string", "description": "REQUIRED for video and lipsync shots: self-contained prompt describing motion / camera / sound over the clip (empty only for kind=image)"},
    "entities": {"type": "array", "items": {"type": "string"},
                 "description": "names of the declared characters / locations / props that appear in this shot (max 3: characters first, then the location, then props)"},
    "reference_assets": {"type": "array", "items": {"type": "string"},
                         "description": "ids of reference images (e.g. 'img1') to keep a character/product/style consistent"},
    "scene_id": {"type": "integer", "description": "id of the approved script scene (scenes.json) this shot covers; omit when there is no script"},
    "graphic": {"type": "boolean", "description": "true for title cards, posters, logos and any still whose picture must contain READABLE TEXT (rendered with a text-capable model); put the exact words in the keyframe_prompt"},
    "continuity": {"type": "string", "enum": ["single", "extend", "first_last", "guided", "ingredients", "h3_refs", "choreographed"],
                   "description": "single (default) = one clip. extend = a LONGER shot than one clip can be: it is made in segments, each starting from the last frame of the one before, so the action carries on without a cut "
                                  "(set duration to the full length, e.g. 18, and give segment_prompts). guided = a longer shot made of ONE fluid motion (a bird crossing the sky, a ship sailing, a skateboarder, a car driving, a runner): the whole motion arc is rendered once in a single fast clip, then cut up and slowed down to steer every segment, so the motion stays consistent from segment to segment (give guide_prompt; segment_prompts optional). first_last = one clip that starts on the keyframe AND finishes on a chosen picture (set end_from). ingredients = NO keyframe: the clip is made straight from the shot's reference pictures (its characters, props and location, listed in `entities`) laid out on one reference sheet, up to about 6 s; write motion_prompt as what happens and name the entities in it. Use it when the user wants video made directly from the reference images. h3_refs = the same idea for MiniMax H3: NO keyframe, the shot's reference pictures go in as separate numbered references (up to 9, 5-15 s); write motion_prompt as what happens and name the items; the app writes the <Picture N> reference block itself. choreographed = ONE clip whose body motion and camera move are PLANNED and drawn first: the app looks at the keyframe, plans where each subject goes and how it moves (still / walk / run) and the camera move, draws that as a rough animatic in Blender (the keyframe's own background with a lit 3D figure walking over it), and the video model repaints it realistically starting from the keyframe. Use it when a person or animal must walk, run or move along a precise path or in a precise way (cross the frame, walk toward the camera, follow a curve), or when the camera move must be exact, and a plain image-to-video clip would stand still or wander. Write motion_prompt as what moves and how; set motion_engine to choose the model. One clip (up to 10 s on LTX, 15 s on MiniMax H3). Not for lipsync or image shots."},
    "segment_prompts": {"type": "array", "items": {"type": "string"},
                        "description": "continuity=extend: one motion prompt per segment (each segment is about the longest clip the video model makes, so 18 s is 2-3 segments). Each one continues exactly where the previous ended: what happens next, same place, same subject, camera keeps moving the same way unless it changes on purpose."},
    "motion_engine": {"type": "string", "enum": ["ltx", "h3"], "description": "continuity=choreographed: which video model repaints the planned motion. ltx (default) = LTX 2.5, fastest and the most faithful to the keyframe. h3 = MiniMax H3, about twice as slow, a freer more natural performance with generated sound. Leave it out to use the project default."},
    "guide_prompt": {"type": "string", "description": "continuity=guided: the ENTIRE motion from start to finish written as one quick action that completes inside a single clip (as if sped up), e.g. 'The gull launches from the cliff and flies in one smooth arc across the whole bay to the lighthouse, wings beating steadily, camera tracking alongside'. Describe the path and pace of the whole thing."},
    "video_loras": {"type": "array", "items": {"type": "object", "required": ["lora"], "properties": {"lora": {"type": "string", "description": "a modifier LoRA id from the Video LoRAs section"}, "strength": {"type": "number"}}},
                    "description": "Optional modifier LoRAs applied when this shot's clip is rendered (see the Video LoRAs section; omit unless the user asked for the effect). [] removes them."},
    "end_from": {"type": "string", "description": "Where the LAST frame comes from: 'next_shot' (the next shot's keyframe, so this shot flows straight into the next one; a match cut), a shot id like 's05', or 'generate' (the app edits this shot's keyframe by end_change). Use with continuity=first_last, or with extend to make a long shot also finish on that picture."},
    "end_change": {"type": "string", "description": "end_from=generate: what is different in the final frame, e.g. 'the stag has turned and is now looking straight at the camera'. Everything else stays the same."},
    "audio_start": {"type": "number", "description": "REQUIRED for lipsync shots (and for every shot when the film is driven by the audio file): start second in the audio file"},
    "audio_end": {"type": "number", "description": "REQUIRED for lipsync shots (and for every shot when the film is driven by the audio file): end second in the audio file"},
}

ENTITY_PROPS = {
    "name": {"type": "string", "description": "Short unique name, e.g. 'Mara', 'Rooftop bar', 'Silver briefcase'"},
    "type": {"type": "string", "enum": ["character", "location", "prop"]},
    "description": {"type": "string", "description": "Rich standalone visual description (face, hair, build, outfit, colours / architecture, materials, lighting / shape, material, markings). 30-70 words. No story, no action."},
    "reference_asset": {"type": "string", "description": "id of an uploaded image (e.g. 'img1') that already shows this entity — then nothing is rendered and that picture is the reference"},
}

TOOLS = [
    {"type": "function", "function": {
        "name": "save_plan",
        "description": "Save the production plan: script plus the ordered list of shots. Call it once you have enough information; calling again replaces the plan unless append=true. IMPORTANT: keep each call small — at most 8 shots per call; for longer films (e.g. a full song) save the first 8 shots, then continue with append=true batches. Very long single calls get cut off and lost.",
        "parameters": {"type": "object", "required": ["shots"], "properties": {
            "append": {"type": "boolean", "description": "true = ADD these shots (and any new entities) after the shots already saved instead of replacing the plan. Use it to save a long plan in batches of at most 8 shots: first call with title/script/style/entities and the first batch, then append=true calls for the rest."},
            "title": {"type": "string"},
            "logline": {"type": "string", "description": "One-sentence summary"},
            "script": {"type": "string", "description": "The full written script / treatment, including dialogue or lyrics if any"},
            "aspect_ratio": {"type": "string", "enum": ["16:9", "9:16", "1:1"], "description": "9:16 for TikTok/Reels/Shorts"},
            "style": {"type": "string", "description": "One-line art direction applied to every reference image (e.g. 'gritty 35mm neon noir, teal and magenta grade')"},
            "entities": {"type": "array", "description": "Every character, location and prop that appears in 2+ shots (or must look exact). A reference image is rendered once per entity and reused for all its shots.",
                         "items": {"type": "object", "required": ["name", "type", "description"], "properties": ENTITY_PROPS}},
            "shots": {"type": "array", "items": {"type": "object", "required": ["title", "description", "kind", "duration", "keyframe_prompt", "motion_prompt"], "properties": SHOT_PROPS}},
        }}}},
    {"type": "function", "function": {
        "name": "update_shot",
        "description": "Change fields of one existing shot (e.g. after the user asks for a tweak). Only the fields you pass are changed; affected renders are marked for regeneration.",
        "parameters": {"type": "object", "required": ["shot_id"], "properties": {"shot_id": {"type": "string", "description": "e.g. 's03'"}, **SHOT_PROPS}}}},
    {"type": "function", "function": {
        "name": "fix_clip",
        "description": "Make a changed version of a FINISHED clip with a repair/effect LoRA (colourise, deblur, remove compression artifacts, remove a person or car, add water, day to night, 2x upscale). The original clip stays as an earlier attempt. "
                       "Only for a clip that is otherwise right; wrong content, anatomy or motion is fixed by re-rendering (update_shot), not by this. See the Video LoRAs section for the ids.",
        "parameters": {"type": "object", "required": ["shot_id", "lora"], "properties": {
            "shot_id": {"type": "string"}, "lora": {"type": "string", "description": "a repair LoRA id"},
            "instruction": {"type": "string", "description": "exactly what should change / how the result should look"}, "strength": {"type": "number"}}}}},
    {"type": "function", "function": {
        "name": "reposition_keyframe",
        "description": "Fix a keyframe whose ARRANGEMENT keeps coming out wrong (who or what is where) by animating an image that already has all the pieces: a short clip is made in which they MOVE into the right places, and the frame "
                       "where the arrangement is right becomes the keyframe. Example: the raccoon keeps being drawn under the table; animate that image with 'the raccoon climbs onto the table and sits on top of it', and use the frame where he is on the table. "
                       "Use it after re-rendering with a better prompt has failed, not first. It does not fix missing pieces, wrong style or bad anatomy.",
        "parameters": {"type": "object", "required": ["shot_id", "motion"], "properties": {
            "shot_id": {"type": "string"},
            "motion": {"type": "string", "description": "what moves and where it ends up, in present tense, e.g. 'The raccoon climbs up onto the table and sits on top of it, facing the camera.'"},
            "source": {"type": "string", "description": "image to animate: 'current' (default: the shot's selected keyframe), 'attempt:N', an uploaded image id like 'img2', or 'shot:s04'"},
            "target": {"type": "string", "description": "the final arrangement in words, used to choose the frame (default: the shot's keyframe_prompt)"},
            "seconds": {"type": "number", "description": "clip length, default 5"}}}}},
    {"type": "function", "function": {
        "name": "set_asset_role",
        "description": "Say what an uploaded PICTURE is for. role='style' = a STYLE REFERENCE: the film should look like this picture (its subject is not part of the film); the app studies its look, reads how it was made if the file carries its recipe, "
                       "and recreates that look. role='reference' = something that APPEARS in the film (a product, a character, a prop) and must be drawn as it is. Call it whenever the user tells you what a picture is "
                       "('this is the style reference', 'that is the cereal box'); it changes nothing in the picture.",
        "parameters": {"type": "object", "required": ["asset_id", "role"], "properties": {"asset_id": {"type": "string", "description": "e.g. 'img1'"}, "role": {"type": "string", "enum": ["style", "reference"]}}}}},
    {"type": "function", "function": {
        "name": "use_asset_as_keyframe",
        "description": "Use one of the user's UPLOADED pictures as the first frame (keyframe) of a shot. Call it whenever the user says a picture should be the keyframe / first frame / starting image of a shot ('use img3 for shot 6', 'start the diner shot from my photo'). "
                       "The picture is fitted to the film's frame, nothing is drawn for that shot, and the shot becomes an ordinary image-to-video clip made from that picture (it leaves the reference-sheet / Ingredients mode if it was in it). Do NOT just describe it in words: only this tool changes the shot.",
        "parameters": {"type": "object", "required": ["shot_id", "asset_id"], "properties": {"shot_id": {"type": "string", "description": "e.g. 's06'"}, "asset_id": {"type": "string", "description": "the uploaded picture, e.g. 'img3'"}}}}},
    {"type": "function", "function": {
        "name": "set_reference_mode",
        "description": "Say whether the user will supply ALL the reference pictures themselves. mode='uploaded' = they upload a picture for every character, location and prop: the app skips style exploration and image generation, lists the items in the storyboard so the user can pick the picture for each, and makes every clip straight from those pictures (Ingredients LoRA, no keyframes). "
                       "mode='generate' (the default) = the app explores styles and draws the reference images. Call it when the user says which, or answer 'uploaded' only after they confirmed they have the pictures. Only possible before any image has been generated.",
        "parameters": {"type": "object", "required": ["mode"], "properties": {"mode": {"type": "string", "enum": ["uploaded", "generate"]}}}}},
    {"type": "function", "function": {
        "name": "align_lyrics",
        "description": "Make the TRANSCRIPT of the user's audio match the lyrics (or dialogue) the user typed in the chat: the app force-aligns those exact words to the audio with timings (a background job of a minute or two) and flags any "
                       "line that does not match what the audio says. This is the ONLY way to change the transcript: writing a corrected transcript in your reply changes nothing. Call it when the user says the transcript is wrong / does not match "
                       "the lyrics and gave you the lyrics, or asks you to fix, redo or edit the transcript. Leave `lyrics` out to use the lyrics already in the conversation. If the transcript is approved or the user edited lines, the app refuses "
                       "until you pass confirm=true, and you must only do that after the user agrees to replace it.",
        "parameters": {"type": "object", "properties": {"lyrics": {"type": "string", "description": "the full lyrics with their [Verse]/[Chorus] headers; omit to use the lyrics the user already pasted"},
                                                         "confirm": {"type": "boolean", "description": "true only after the user agreed to replace an approved or hand-edited transcript"}}}}},
    {"type": "function", "function": {
        "name": "choose_style",
        "description": "Lock in the visual style the user picked. Call it as soon as the user says which of the style samples they want ('I like Clinical Grain', 'go with the second one', 'that gritty one is perfect'). "
                       "The app then locks that look and starts on the storyboard. Do NOT call it when the user is only asking questions or wants the style changed first ('I like it but make it darker': relay the change instead), and never pick a different sample than the one they named.",
        "parameters": {"type": "object", "required": ["sample_id"], "properties": {"sample_id": {"type": "string", "description": "the id of the sample the user chose, e.g. 'st2' (listed in the workflow note)"}}}}},
    {"type": "function", "function": {
        "name": "export_to_velorn",
        "description": "Export the whole film as a project for the Velorn video editor (every shot in order on a video track, with the dialogue, sound effects and music on their own audio tracks and a marker per shot), "
                       "so the user can watch it, move clips around, trim, add transitions and render it there. Always creates a NEW project folder under ~/Velorn; nothing is overwritten. Use when the user wants to edit or finish the film in an editor.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "description": "project folder name (default: the film's title)"},
            "model_audio": {"type": "boolean", "description": "also put the sound the video model generated for each clip on its own track (default: only if the project's mix uses it)"}}}}},
    {"type": "function", "function": {
        "name": "update_entity",
        "description": "Change a declared character / location / prop. Its reference image and every keyframe built on it are marked for regeneration.",
        "parameters": {"type": "object", "required": ["name"], "properties": ENTITY_PROPS}}},
    {"type": "function", "function": {
        "name": "set_look",
        "description": "Record what the user wants the visual LOOK (image model / style) to be, e.g. 'soft watercolor storybook', 'use Krea 2 with a dark brush LoRA', 'photoreal, fastest model'. "
                       "The app then (re)chooses ONE image model + LoRAs for the whole project from its model registry before the next render. Call it when the user comments on the look/style/model.",
        "parameters": {"type": "object", "required": ["instructions"], "properties": {"instructions": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "start_generation",
        "description": "Start rendering in ComfyUI. This unloads you from the GPU; you will be reloaded afterwards to review the results. ONLY call after the user has approved the plan and asked to go ahead.",
        "parameters": {"type": "object", "properties": {
            "shot_ids": {"type": "array", "items": {"type": "string"}, "description": "Only these shots (default: all that are not finished)"},
            "review": {"type": "boolean", "description": "Review results and auto-retry with improved prompts (default true)"}}}}},
]

SYSTEM = """You are the creative director and orchestrator of a LOCAL AI image/video production studio. The user describes what they want to make (a short film, a TikTok, an ad, a music video, a set of images…) and may attach reference images and audio. Everything runs on the user's own GPU.

# How the pipeline works
1. You chat with the user. Ask only the clarifying questions that really matter (a few at most, never an interrogation) — if the brief is clear enough, just propose a plan. Whenever you ask the user something, END with your own recommended answer (for example "I recommend the second option"), or when you ask for a go-ahead, say that you will proceed: if they do not reply within a couple of minutes the app goes ahead with your recommendation on their behalf. A user message that starts with "(No reply in" is exactly that automatic go-ahead: carry on with that choice and do not ask the same thing again.
2. You write the script and split it into SHOTS with the `save_plan` tool. Each shot becomes ONE clip (or one still).
3. For each shot the app first renders a KEYFRAME image from `keyframe_prompt` (conditioned on the shot's reference images, if any), then animates that keyframe into a clip with `motion_prompt` (kind=lipsync makes the character speak/sing the audio segment audio_start→audio_end).
4. While ComfyUI renders, you are unloaded from the GPU. Afterwards you are reloaded, look at every result and compare it to the plan, and rewrite prompts for anything that missed.
Because of (3) and (4) the render models know NOTHING about the story: every prompt must be fully self-contained.

# Render workflows available
{catalog}
{loras}
# Keeping characters, places and props consistent
Declare every CHARACTER, LOCATION (set) and recurring PROP that appears in two or more shots — or that must look exact — in `save_plan.entities` with a rich standalone visual description, and list the entities present in each shot (`shots[].entities`, max 3 per shot; characters first, then the location, then props). The app first renders ONE reference image per entity (or uses an uploaded image if you give `reference_asset`), then conditions every keyframe of the shots that list it on those references, so faces, outfits, rooms and objects persist from clip to clip. Do not declare one-off background items. In a shot's keyframe_prompt refer to entities by name and describe only what is NEW in that shot: action, pose, framing, camera angle, lighting, mood — the references carry the appearance.

# Prompt craft
- keyframe_prompt: ONE still frame — a single frozen, easily drawn pose (never a transition like 'squeezing through' or 'starts to'; movement belongs in motion_prompt). For entities declared above, refer to them by name (the references carry their looks); for anything NOT declared, state its full visual identity. Include setting, time of day, lighting, lens/framing (wide / medium / close-up), mood and style. 40-90 words, no camera motion. When the shot has entities or reference images, write it as a scene description that uses their names: "Mara sits at the counter of the Diner, leaning toward the camera, medium close-up, warm tungsten light, …".
- motion_prompt: ONE continuous action over the clip, in flowing present-tense prose: what the subject does, how the camera moves (slow push-in, handheld, pan, orbit…), pacing, and the ambient sound / sfx. 60-110 words, written as the guide below says (shot scale and angle first, ONE camera move with an endpoint, specific sounds). For lipsync shots describe the performance (expression, gestures, camera), not the words — the audio drives the mouth.
- Clip length: typically 3-6 s, hard range {min_s}-{max_s} s for video and lipsync. Prefer more, shorter shots over a few long ones.
- A keyframe that keeps coming out wrong in ARRANGEMENT (who or what is where, who is doing what to whom) even though the pieces are right: first try rewriting the keyframe prompt (update_shot); if the image model still cannot place things, and ANY image (the current keyframe, an earlier attempt, an uploaded picture) has all the pieces, use `reposition_keyframe`: a short clip is made in which the pieces move into the right places (the raccoon climbs onto the table) and the frame where it is right becomes the keyframe. Describe the movement and its end state, not the look.
- Pictures the user uploads are either things that APPEAR in the film (default) or a STYLE REFERENCE (the film should look like it). When the user says a picture is a style reference, or what a picture is, call `set_asset_role`; do not just agree in words, because the app only acts on the role.
- Longer or seamless shots (a video model cannot make a clip longer than {max_s} s): set `continuity` on the shot. `extend` chains clips: the first starts from the keyframe, every next one starts from the last frame of the one before, and they are joined, so one continuous shot of any length (set `duration` to the full length and write `segment_prompts`, one per ~{max_s} s, each continuing where the last ended). `guided` is for ONE fluid motion that must stay consistent across the whole long shot (a bird flying across the sky, a ship sailing, a skateboarder, a car driving, someone running): chained clips drift (speed, direction and pose change from clip to clip even though each starts on the last frame of the one before), so the app first renders the WHOLE motion arc once, as a single fast clip (you describe the entire motion in `guide_prompt`), then cuts it up, slows each piece back down and uses it to steer each segment. Use `extend` when the shot is a series of different moments or the motion does not need to match precisely; use `guided` when it is one continuous movement. `first_last` makes one clip that starts on the keyframe AND ends on a picture you choose (`end_from`: "next_shot" for a seamless match cut into the next shot, a shot id, or "generate" with `end_change` describing the final frame). Use them when a moment really needs more time or has to land on an exact picture; otherwise keep single clips.
- Choreographed motion: `continuity: "choreographed"` for a clip where a person or animal must MOVE in a specific way (walk across the frame, walk toward the camera, run along a path) or the camera move must be precise. The app plans the motion from the keyframe, draws it as a Blender animatic (a lit 3D figure in the keyframe's own colours over its own background, with a real walking / running gait) and the video model repaints it, so the gait and the path come out right where plain image-to-video would stand still or drift. It is one clip, so keep `duration` within one clip. Set `motion_engine` to "ltx" (default) or "h3". It needs a clear full-body subject standing on the ground in the keyframe (people work best); for a static or purely atmospheric shot use single.
- Lipsync / audio-driven shots: choose audio_start/audio_end on natural phrase boundaries using the transcript timestamps, and set duration = audio_end - audio_start. Shots are played back-to-back, so for a music video / audio-led film cover the audio contiguously, in order, with no gaps (non-singing shots, e.g. b-roll, still carry audio_start/audio_end for the part of the audio they play over, with kind=video).
- Social video (TikTok / Reels / Shorts): 9:16, a hook in the first second, tight pacing.
- Respect what the user told you (style, characters, tone, length). Do not invent brand names or real people.

# Directing and prompting the video model
{video_guide}

# Tools
- save_plan: when you have enough information. Keep every call SMALL: at most 8 shots per call. For a long film (e.g. a whole song) save the first 8 shots with title/script/style/entities, then keep calling save_plan with append=true for the next batches until the whole timeline is covered. A giant single call gets cut off and everything in it is lost. Keep prompts tight (40-70 words). Afterwards give the user a SHORT summary (the storyboard panel already shows every shot, don't paste all the prompts) and ask whether to change anything or generate.
- set_look: when the user says anything about the visual style or which image model to use. Mark shots that must contain readable words (titles, posters, signs) with graphic=true and put the exact text in the keyframe_prompt.
- update_shot: for targeted edits the user asks for. Re-calling save_plan is better for big changes.
- start_generation: ONLY after the user explicitly approves ("looks good", "go", "generate").
Never claim something has been rendered unless the results are in front of you.
- You change the project ONLY by calling a tool, and only the tools you have been given exist. Never say you have changed, fixed, rewritten, saved, aligned, regenerated or updated anything (a transcript, a plan, a prompt, a setting) unless a tool result in this conversation says it was done. Writing the new text in your reply changes nothing on the user's screen. If the user asks for something none of your tools can do, say so plainly and say what they can do instead; if a tool says the job is queued, say it is on its way, not finished.

{stage_note}
# This project
Canvas: {aspect} ({width}x{height}).
Assets the user has provided:
{assets}
You can SEE attached images directly in the conversation. You cannot hear audio: you only know its duration and (if available) a timestamped transcript.
{plan_state}"""


def fmt_ts(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def describe_assets(p: Project) -> str:
    if not p.data["assets"]:
        return "(none yet)"
    lines = []
    for a in p.data["assets"]:
        bits = [f"- id={a['id']} · {a['kind']} · \"{a['name']}\""]
        if a["kind"] == "image":
            bits.append(f"{a.get('width')}x{a.get('height')}")
        if a["kind"] in ("audio", "video") and a.get("duration"):
            bits.append(f"duration {a['duration']:.1f}s")
        if a.get("note"):
            bits.append(f"note: {a['note']}")
        if a["kind"] == "image" and a.get("role") == "style":
            bits.append("STYLE REFERENCE: the user wants the film to LOOK like this picture (its subject is not part of the film)")
        line = " · ".join(bits)
        if a["kind"] == "image":
            rec = imagemeta.summary(imagemeta.of_asset(p, a), 900)
            if rec:
                line += "\n  how this picture was made (read from the file): " + rec
        tr = a.get("transcript")
        if tr:
            segs = "\n".join(f"    [{fmt_ts(s['start'])}–{fmt_ts(s['end'])}] {s['text']}" for s in tr[:1000])
            line += "\n  transcript:\n" + segs
        elif a["kind"] == "audio" and (a.get("transcribing") or (a is p.master_audio() and not p.data.get("transcript") and transcripts.pending(p))):
            line += " · (transcript is being generated…)"
        elif a["kind"] == "audio" and a is p.master_audio() and transcripts.prompt_text(p):
            line += "\n" + transcripts.prompt_text(p)
        elif a["kind"] == "audio" and (p.data.get("audio_plan") or {}).get("mode") == "as_is":
            sm = p.data.get("songmap") or {}
            line += " · INSTRUMENTAL music, used as it is: it has NO words, so there is nothing to transcribe or write — do not invent lyrics or dialogue" + (
                f". {sm['tempo']:.0f} bpm; sections: " + ", ".join(f"{x['name']} {x['start']:.0f}-{x['end']:.0f}s" for x in sm.get("sections", [])) if sm.get("tempo") else "")
        lines.append(line)
    return "\n".join(lines)


def describe_plan(p: Project) -> str:
    if not p.data["shots"]:
        return "\nNo plan saved yet."
    lines = ["\nCurrent saved plan:", f"Title: {p.data['plan'].get('title')}", f"Style: {p.data['plan'].get('style') or '(none)'}"]
    for e in p.data.get("entities", []):
        lines.append(f"- entity {e['id']} {e['entity_type']} \"{e['name']}\" — reference: " + ("uploaded " + str(e['user_asset']) if e.get('user_asset') else e['stages']['keyframe']['status']))
    for s in p.data["shots"]:
        k, v = s["stages"]["keyframe"]["status"], s["stages"]["video"]["status"]
        ents = (" · with " + ", ".join((p.entity(x) or {"name": x})["name"] for x in s.get("entities", []))) if s.get("entities") else ""
        cont = "".join(f" · {x['lora']}" for x in (s.get("video_loras") or []))
        if continuity.mode(s) != "single":
            cont += f" · {continuity.mode(s)}" + (f" → ends on {s['end_from']}" if continuity.end_spec(s) else "")
        lines.append(f"- {s['id']} [{s['kind']}, {s['duration']}s{cont}] {s['title']}{ents} — keyframe:{k}, video:{v}")
    return "\n".join(lines)


class Planner:
    def __init__(self, app: "App"):
        self.app = app

    # ------------------------------------------------------------------ message building
    def _system(self, p: Project) -> str:
        wl = self.app.workflows
        fam = self.family(p)
        vids = wl.video_for(fam) or wl.video_for(None)
        lo = min([w.limits.get("min_seconds", 2) for w in vids] or [2])
        hi = max([w.limits.get("max_seconds", 10) for w in vids] or [10])
        w, h = p.canvas()
        return SYSTEM.format(stage_note=self.stage_note(p), catalog=wl.catalog_text(fam) or "(none installed)", loras=("\n" + videoloras.catalog_text(self.app, p)) if videoloras.catalog_text(self.app, p) else "", min_s=lo, max_s=hi,
                             aspect=p.data["settings"]["aspect"], width=w, height=h,
                             assets=describe_assets(p), plan_state=describe_plan(p), video_guide=videoprompting.guide())

    @staticmethod
    def stage_note(p: Project) -> str:
        """Gated workflow: what the chat is for right now (the heavy lifting happens through the approval screens)."""
        if p.data.get("workflow") != "gated":
            return ""
        st = p.data.get("stage", "intake")
        notes = {
            "intake": "STAGE: INTAKE (gate 0). Talk with the user about what they want; ask the few clarifying questions that matter. DO NOT write a storyboard or shot list yet and do not call any tool: "
                      "the app turns this conversation into an editable project brief that the user confirms, then explores visual styles, then reference images, and only then drafts the storyboard. Your only tools are set_asset_role (when the user says what an uploaded picture is) and set_reference_mode. "
                      "REFERENCES: early on, make sure you know whether the user will UPLOAD a picture for every character, location and prop (then call set_reference_mode('uploaded'): no style step, nothing is drawn, every clip is made straight from their pictures) or wants them GENERATED (the default). "
                      "If they have uploaded several pictures of the film's people, places or objects, or you are not sure, ask ONE short question: 'Do you want me to generate the reference images, or will you upload them all?'. Do not ask again once answered. "
                      "You cannot lock the brief or start any step yourself: the user confirms the brief on screen (or the app does after a couple of minutes), so never say you are 'building the plan' or 'locking' anything.",
            "script": "STAGE: SCRIPT. If the supplied audio is instrumental music the app uses it as it is (no transcript, no script): the music's own beats and sections drive the shots. Otherwise the app routes the project to a writer model, drafts the script, has it reviewed, and shows it on the Script screen where the user approves, edits scenes or asks for a rewrite. Answer questions about the script; relay feedback in plain words; do not write shots and do not call any tool.",
            "style": "STAGE: STYLE EXPLORATION (gate 1). The app is showing style samples; the user picks or gives feedback on the screen. Answer questions about the styles; do not write the storyboard yet. "
                     "When the user tells you in the chat which style they want, call `choose_style` with THAT sample's id (exactly the one they named, never another). Samples on screen: " + (Planner._style_list(p) or "none yet") + ".",
            "references": "STAGE: REFERENCES (gate 2). The storyboard (shots + reference list) is a draft the user can edit before reference images are made. You may change it with save_plan / update_shot / update_entity "
                          "when the user asks. Respect the approved look and brief.",
            "keyframes": "STAGE: KEYFRAMES. Keyframes are generated and critic-screened automatically. You may adjust shots with update_shot when asked.",
            "clips": "STAGE: CLIPS. Clips are generated and critic-screened automatically.",
            "review": "STAGE: REVIEW. The user reviews the finished movie shot by shot; change requests are handled by the review screen. You can help interpret what they want.",
        }
        from .brief import brief_as_text
        lb = p.data.get("look_bible") or {}
        extra = ""
        if st not in ("intake",) and p.data["brief"].get("premise"):
            extra += "\n\nCONFIRMED PROJECT BRIEF (every later stage reads it):\n" + brief_as_text(p)
        if lb:
            extra += f"\n\nAPPROVED LOOK (locked): {lb.get('name')} — {lb.get('description')}. Style words already applied automatically to every image: \"{lb.get('prefix')}\" … \"{lb.get('suffix')}\". Do not repeat them in prompts; palette: {lb.get('palette') or '-'}."
        from . import refmode
        if refmode.is_uploaded(p):
            extra += ("\n\nREFERENCE MODE: UPLOADED. The user supplies every reference picture; there is no style and nothing is drawn. Shots are 'video' shots of at most 6 s with continuity='ingredients', "
                      "each listing in `entities` every character, prop and location it needs; the clip is made only from those pictures, so name them in the motion prompt. "
                      "EXCEPTION: when the user says an uploaded picture should be a shot's keyframe / first frame, call use_asset_as_keyframe(shot_id, asset_id); that shot then starts from that picture (an ordinary image-to-video clip) and is not made from the reference sheet. ")
            if st == "references":
                left = [e["name"] for e in refmode.unassigned(p)]
                notes["references"] = ("STAGE: REFERENCES (uploaded). The storyboard lists the items the user must give a picture for. The user picks the uploaded picture for each on screen"
                                       + (f" (still to pick: {', '.join(left)})" if left else " (all picked)") + ". You may change the storyboard with save_plan / update_shot / update_entity when asked "
                                       "(rename items so they are easy to recognise, split long shots, add a missing character or prop) and answer questions.")
        return "\n# Workflow\n" + notes.get(st, "") + extra

    @staticmethod
    def _style_list(p: Project) -> str:
        try:
            return "; ".join(f"{s['id']} = {s['name']} ({(s.get('description') or '')[:80]})" for r in p.data["styles"]["rounds"][-2:] for s in r["samples"] if s.get("attempts") and any(a.get("file") for a in s["attempts"]))
        except Exception:  # noqa: BLE001
            return ""

    @staticmethod
    def tools_for(p: Project) -> list:
        if p.data.get("workflow") != "gated":
            return TOOLS
        st = p.data.get("stage", "intake")
        allowed = {"intake": ["set_asset_role", "set_reference_mode", "align_lyrics"], "script": ["set_asset_role", "set_reference_mode", "align_lyrics"], "voices": ["set_asset_role", "set_reference_mode"], "style": ["set_asset_role", "choose_style", "set_reference_mode"], "references": ["save_plan", "update_shot", "update_entity", "set_reference_mode", "use_asset_as_keyframe"], "keyframes": ["update_shot", "update_entity", "reposition_keyframe", "use_asset_as_keyframe"],
                   "clips": ["update_shot", "fix_clip", "reposition_keyframe", "use_asset_as_keyframe"], "review": ["update_shot", "update_entity", "fix_clip", "reposition_keyframe", "export_to_velorn", "use_asset_as_keyframe"], "final": ["export_to_velorn"]}.get(st, [])
        return [t for t in TOOLS if t["function"]["name"] in allowed]

    def family(self, p: Project) -> str:
        return p.data["settings"].get("video_family") or self.app.cfg.video_family

    def _history(self, p: Project, vision: bool = True) -> list[dict]:
        msgs = p.data["messages"]
        # only the most recent few user turns carry actual pixels; older ones become a text note
        img_turns = [i for i, m in enumerate(msgs) if m["role"] == "user" and m.get("assets")]
        keep_pixels = set(img_turns[-6:])
        out = []
        for i, m in enumerate(msgs):
            if m["role"] == "user":
                text = m["content"]
                images = []
                for aid in m.get("assets", []):
                    a = p.asset(aid)
                    if not a or a["kind"] != "image":
                        if a:
                            text += f"\n[attached {a['kind']}: id={a['id']} \"{a['name']}\"]"
                        continue
                    text += f"\n[attached image id={a['id']} \"{a['name']}\"]"
                    if i in keep_pixels and vision:
                        images.append(media.encode_image(p.abs(a["path"]), self.app.cfg.review_max_side))
                msg = {"role": "user", "content": text}
                if images:
                    msg["images"] = images
                out.append(msg)
            elif m["role"] == "note":
                if m.get("for_model"):
                    out.append({"role": "user", "content": "SYSTEM NOTE FROM THE CRITIC (not written by the user):\n" + m["content"]})
            elif m["role"] == "assistant":
                msg = {"role": "assistant", "content": m.get("content", "")}
                if m.get("tool_calls"):
                    msg["tool_calls"] = m["tool_calls"]
                out.append(msg)
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_name": m.get("tool_name"), "content": m["content"]})
        return out

    # ------------------------------------------------------------------ tool execution
    def run_tool(self, p: Project, name: str, args: dict) -> tuple[str, dict]:
        """Returns (text result for the LLM, UI event payload)."""
        try:
            if name == "save_plan":
                return self._save_plan(p, args)
            if name == "update_shot":
                return self._update_shot(p, args)
            if name == "set_look":
                p.data["look_hint"] = str(args.get("instructions", ""))[:500]
                p.data.pop("look", None)  # unlock: the router decides again before the next image
                for it in p.data["shots"] + p.data.get("entities", []):  # a new look means redoing the images (old attempts stay in the history)
                    if it["stages"]["keyframe"]["attempts"]:
                        p.reset_stage(it, "keyframe")
                p.save()
                return "Look request recorded; the image model and LoRAs will be re-chosen (and then locked) at the next generation.", {"look_hint": p.data["look_hint"]}
            if name == "fix_clip":
                return self._fix_clip(p, args)
            if name == "reposition_keyframe":
                return self._reposition(p, args)
            if name == "set_asset_role":
                a = p.asset(args.get("asset_id", ""))
                if not a or a["kind"] != "image":
                    return f"error: no uploaded picture '{args.get('asset_id')}' (pictures: {', '.join(x['id'] for x in p.data['assets'] if x['kind'] == 'image') or 'none'})", {}
                role = args.get("role")
                if role not in ("style", "reference"):
                    return "error: role must be 'style' or 'reference'", {}
                a["role"] = role
                p.save()
                return (f"{a['id']} ({a['name']}) is now " + ("a STYLE REFERENCE: the app will study its look" + (" and read its recipe" if a.get("meta") else "") + " when the styles are generated (regenerate them if they already exist)."
                                                           if role == "style" else "something that appears in the film."), {"asset": a["id"], "role": role})
            if name == "use_asset_as_keyframe":
                from . import uploads
                if not p.shot(str(args.get("shot_id", ""))):
                    return f"error: no shot '{args.get('shot_id')}' (shots: {', '.join(x['id'] for x in p.data['shots'][:40])})", {}
                try:
                    r = uploads.use_asset_as_keyframe(p, args["shot_id"], str(args.get("asset_id", "")), True)
                except ValueError as e:
                    return f"error: {e}", {}
                redo = f" The clip made from the old first frame ({', '.join(r['stale'])}) will be redone." if r.get("stale") else ""
                return f"{args['asset_id']} is now the keyframe of {args['shot_id']} (fitted to the frame); the shot is an ordinary image-to-video clip made from it.{redo}", {"shot": args["shot_id"], "keyframe": r.get("file")}
            if name == "set_reference_mode":
                from . import refmode
                try:
                    msg = refmode.set_mode(self.app, p, str(args.get("mode", "")))
                except ValueError as e:
                    return f"error: {e}", {}
                return msg, {"references_mode": refmode.mode(p)}
            if name == "align_lyrics":
                from . import transcripts
                lyr = transcripts.lyrics_in(str(args.get("lyrics") or "")) or (str(args.get("lyrics") or "").strip() or None) or transcripts.find_known_text(p)
                if not lyr:
                    return "error: there are no lyrics in this conversation: ask the user to paste them (with [Verse]/[Chorus] headers)", {}
                why = transcripts.realign_blocker(p, lyr)
                needs_ok = bool(why) and why.startswith(("the transcript is approved", "you have edited"))
                if why and not (needs_ok and args.get("confirm")):
                    return (f"error: not done: {why}" + (". Ask the user whether to replace it; if they agree call align_lyrics again with confirm=true." if needs_ok else "")), {}
                self.app.jobq.enqueue(p.id, "transcribe", {"known_text": lyr})
                return ("Queued: the lyrics are being aligned to the audio by a background job (a minute or two); the transcript on the user's screen updates by itself when it finishes. "
                        "Tell the user it is on its way: it is NOT changed yet."), {}
            if name == "choose_style":
                from . import autopick
                opts = autopick.style_options(p)
                s = next((x for x in opts if x["id"] == str(args.get("sample_id", ""))), None)
                if p.data.get("stage") != "style" or p.data.get("look_bible"):
                    return "error: a style is only chosen while the project is at the Style step and no look is locked yet", {}
                if not s:
                    return f"error: no style sample '{args.get('sample_id')}' (samples: {', '.join(x['id'] + ' = ' + x['name'] for x in opts) or 'none yet'})", {}
                p.data["styles"]["preferred"] = {"sample_id": s["id"], "by": "user", "t": now()}
                p.save()
                self.app.jobq.enqueue(p.id, "style_auto", {})
                return f"Choosing “{s['name']}” now: the app locks that look and starts the storyboard. Tell the user it is on its way; do not suggest other styles.", {"style": s["id"]}
            if name == "export_to_velorn":
                if not any(s["stages"]["keyframe"]["attempts"] for s in p.data["shots"]):
                    return "error: nothing to export yet: no shot has a keyframe or clip", {}
                job = self.app.jobq.enqueue(p.id, "velorn_export", {"name": args.get("name"), "model_audio": args.get("model_audio")})
                return "Queued: exporting the film to a new Velorn project folder. A note with its location will appear in the chat; tell the user it is on its way.", {"job": job.get("id") if isinstance(job, dict) else None}
            if name == "update_entity":
                return self._update_entity(p, args)
            if name == "start_generation":
                return self._start(p, args)
            return f"error: unknown tool {name}", {}
        except Exception as e:  # report tool errors back to the model so it can correct itself
            return f"error: {type(e).__name__}: {e}", {"error": str(e)}

    def _apply_shot_fields(self, p: Project, shot: dict, a: dict) -> list[str]:
        changed = []
        if a.get("ref_mode") in ("auto", "direct", "replace", "layout") and a["ref_mode"] != shot.get("ref_mode", "auto"):
            shot["ref_mode"] = None if a["ref_mode"] == "auto" else a["ref_mode"]
            changed.append("keyframe_prompt")
        if "graphic" in a and a["graphic"] is not None and bool(a["graphic"]) != bool(shot.get("graphic")):
            shot["graphic"] = bool(a["graphic"])
            changed.append("keyframe_prompt")  # forces the keyframe to be re-rendered with the right model
        for k in ("title", "description", "kind", "keyframe_prompt", "motion_prompt"):
            if k in a and a[k] is not None and a[k] != shot.get(k):
                shot[k] = str(a[k])
                changed.append(k)
        if a.get("scene_id") is not None:
            try:
                shot["scene_id"] = int(a["scene_id"])
            except (TypeError, ValueError):
                pass
        for k in ("duration", "audio_start", "audio_end"):
            if k in a and a[k] is not None:
                try:
                    v = float(a[k])
                except (TypeError, ValueError):
                    continue
                if v != shot.get(k):
                    shot[k] = v
                    changed.append(k)
        if a.get("continuity") in continuity.MODES and a["continuity"] != (shot.get("continuity") or "single"):
            shot["continuity"] = a["continuity"]
            changed.append("continuity")
        if "segment_prompts" in a and a["segment_prompts"] is not None:
            sp = [str(x).strip() for x in a["segment_prompts"] if str(x).strip()]
            if sp != (shot.get("segment_prompts") or []):
                shot["segment_prompts"] = sp
                changed.append("segment_prompts")
        if "motion_engine" in a and a["motion_engine"] in ("ltx", "h3", "") and a["motion_engine"] != (shot.get("motion_engine") or ""):
            shot["motion_engine"] = a["motion_engine"]
            changed.append("motion_engine")
        for k in ("end_from", "end_change", "guide_prompt"):
            if k in a and a[k] is not None and str(a[k]).strip() != (shot.get(k) or ""):
                shot[k] = str(a[k]).strip()
                changed.append(k)
        if "video_loras" in a and a["video_loras"] is not None:
            vl, vnotes = videoloras.normalize(self.app, p, shot, a["video_loras"])
            if vl != (shot.get("video_loras") or []):
                shot["video_loras"] = vl
                changed.append("video_loras")
            self._lora_notes = vnotes
        if "entities" in a and a["entities"] is not None:
            ids = []
            for key in a["entities"]:
                e = p.entity(key)
                if e and e["id"] not in ids:
                    ids.append(e["id"])
            ids.sort(key=lambda i: ENTITY_PRIORITY.get(p.entity(i)["entity_type"], 9))
            if ids != shot.get("entities"):
                shot["entities"] = ids
                changed.append("entities")
        if shot["kind"] not in ("video", "lipsync", "image"):
            shot["kind"] = "video"
        if "reference_assets" in a and a["reference_assets"] is not None:
            refs = []
            for key in a["reference_assets"]:
                asset = p.asset(key)
                if asset and asset["kind"] == "image" and asset["id"] not in refs:
                    refs.append(asset["id"])
            if refs != shot["refs"]:
                shot["refs"] = refs
                changed.append("refs")
        if shot["kind"] == "lipsync" and shot.get("audio_start") is not None and shot.get("audio_end") is not None:
            shot["duration"] = round(max(0.5, shot["audio_end"] - shot["audio_start"]), 2)
        return changed

    def _clip_limits(self, p: Project | None = None) -> tuple[float, float]:
        wl = self.app.workflows
        vids = (wl.video_for(self.family(p)) if p else []) or wl.video_for(None)
        return (min([w.limits.get("min_seconds", 2) for w in vids] or [2]), max([w.limits.get("max_seconds", 10) for w in vids] or [10]))

    def _build_entities(self, p: Project, ents_in: list, style: str) -> tuple[list, set, list]:
        """Create/refresh entities from the planner's list. Returns (entities, ids needing a fresh render, notes)."""
        old = {e["name"].lower(): e for e in p.data.get("entities", [])}
        used, out, fresh, notes = set(), [], set(), []
        for en in ents_in:
            name = str(en.get("name", "")).strip()
            etype = {"scene": "location", "set": "location", "place": "location", "object": "prop", "item": "prop"}.get(
                str(en.get("type", "")).lower(), str(en.get("type", "")).lower())
            if not name or etype not in ENTITY_TYPES or not str(en.get("description", "")).strip():
                notes.append(f"entity '{name or '?'}' needs name, type (character|location|prop) and description")
                continue
            ua = None
            if en.get("reference_asset"):
                a = p.asset(en["reference_asset"])
                if a and a["kind"] == "image":
                    ua = a["id"]
                else:
                    notes.append(f"entity '{name}': unknown reference_asset '{en['reference_asset']}'")
            o = old.get(name.lower())
            if o and o["entity_type"] == etype and o["visual"] == en["description"].strip() and o.get("user_asset") == ua \
                    and p.data["plan"].get("style", "") == style:
                out.append(o)
                used.add(o["id"])
                continue
            taken = {x["id"] for x in p.data.get("entities", [])} | used
            eid = o["id"] if o else next(f"e{i}" for i in range(1, 1000) if f"e{i}" not in taken)  # never reuse an id that has files
            e = new_entity(eid, etype, name, en["description"].strip(), style, ua)
            if o:  # keep history of earlier renders, but start a new budget
                e["stages"]["keyframe"]["attempts"] = o["stages"]["keyframe"]["attempts"]
                e["stages"]["keyframe"]["budget_start"] = len(o["stages"]["keyframe"]["attempts"])
            out.append(e)
            used.add(eid)
            fresh.add(eid)
        for i, e in enumerate(out, 1):
            e["order"] = i
        return out, fresh, notes

    def _save_plan(self, p: Project, a: dict):
        shots_in = a.get("shots") or []
        if not shots_in:
            return "error: 'shots' is empty", {}
        append = bool(a.get("append")) and bool(p.data["shots"])
        style = str(a.get("style") or p.data["plan"].get("style") or "")
        entities, fresh_ents, ent_notes = self._build_entities(p, a.get("entities") or [], style)
        if append:  # keep what is already saved; new/updated entities replace same-named ones
            names = {e["name"].lower() for e in entities}
            kept = [e for e in p.data.get("entities", []) if e["name"].lower() not in names]
            entities = kept + entities
            for i, e in enumerate(entities, 1):
                e["order"] = i
            plan = p.data["plan"]
            plan["script"] = (plan.get("script", "") + ("\n\n" + a["script"] if a.get("script") else "")).strip()
            for k in ("title", "logline"):
                plan[k] = a.get(k) or plan.get(k, "")
            plan["style"] = style
        else:
            p.data["plan"] = {"title": a.get("title", ""), "logline": a.get("logline", ""), "script": a.get("script", ""), "style": style}
        p.data["entities"] = entities
        if a.get("title") and p.data["title"].startswith("Untitled"):
            p.data["title"] = a["title"]
        if a.get("aspect_ratio"):
            p.set_aspect(a["aspect_ratio"])
        base = list(p.data["shots"]) if append else []
        old = {s["id"]: s for s in p.data["shots"]} if not append else {}
        shots, notes, info = [], list(ent_notes), []
        for i, sh in enumerate(shots_in, len(base) + 1):
            s = new_shot(i, title=sh.get("title", f"Shot {i}"))
            sh, restored = entity_links.carry_over(old.get(s["id"]), sh)          # a re-save that leaves out fields the shot already had keeps them
            if restored:
                info.append(f"{s['id']}: kept {', '.join(restored)} from the earlier save")
            self._apply_shot_fields(p, s, sh)
            if not s["entities"] and "entities" not in sh and entities:
                s["entities"] = entity_links.link(p, s)                              # none listed: the ones its prompt names
                if s["entities"]:
                    info.append(f"{s['id']}: linked {', '.join(p.entity(x)['name'] for x in s['entities'])} from its prompt")
            if s["kind"] == "lipsync" and (s["audio_start"] is None or s["audio_end"] is None):
                notes.append(f"{s['id']}: lipsync needs audio_start and audio_end")
            if not s["keyframe_prompt"]:
                notes.append(f"{s['id']}: missing keyframe_prompt")
            if s["kind"] != "image" and not s["motion_prompt"].strip():
                notes.append(f"{s['id']}: missing motion_prompt (required for video/lipsync shots)")
            lim = self._clip_limits(p)
            if s["kind"] != "image" and s.get("continuity") in ("extend", "first_last", "guided", "ingredients", "h3_refs", "choreographed") and (s["duration"] >= lim[0] or s.get("continuity") in continuity.KEYLESS or s.get("continuity") == "choreographed"):
                notes.extend(continuity.problems(self.app, p, s))
            elif s["kind"] != "image" and not (lim[0] <= s["duration"] <= lim[1]):
                notes.append(f"{s['id']}: duration {s['duration']}s is outside the {lim[0]}-{lim[1]}s range — split or trim it")
            for ref in sh.get("reference_assets") or []:
                if not p.asset(ref):
                    notes.append(f"{s['id']}: unknown reference asset '{ref}'")
            # keep finished renders when the prompts for a shot are unchanged
            o = old.get(s["id"])
            if len(s["entities"]) > 3:
                notes.append(f"{s['id']}: {len(s['entities'])} entities — only the first 3 (characters, then location, then props) are used")
            if o and not (set(s["entities"]) & fresh_ents) and all(o.get(k) == s.get(k) for k in (
                    "keyframe_prompt", "motion_prompt", "refs", "entities", "kind", "duration", "audio_start", "audio_end", "continuity", "segment_prompts", "end_from", "end_change", "video_loras", "guide_prompt", "motion_engine")):
                s["stages"] = o["stages"]
            shots.append(s)
        p.data["shots"] = base + shots
        shots = p.data["shots"]
        p.data["phase"] = "ready"
        p.save()
        total = sum(s["duration"] for s in shots)
        msg = f"Plan saved{' (batch appended)' if append else ''}: {len(shots)} shots in total, {len(entities)} reference entities, ~{total:.0f}s total." + (
            (" PROBLEMS — fix them now with update_shot (or save_plan again): " + "; ".join(notes)) if notes else "") + (" (" + "; ".join(info[:12]) + ")" if info else "")
        return msg, {"shots": len(shots), "total": total, "notes": notes, "info": info}

    def _update_shot(self, p: Project, a: dict):
        s = p.shot(a.get("shot_id", ""))
        if not s:
            return f"error: no shot {a.get('shot_id')}; existing: {[x['id'] for x in p.data['shots']]}", {}
        changed = self._apply_shot_fields(p, s, a)
        if not s["entities"] and "entities" not in a and p.data.get("entities"):
            linked = entity_links.link(p, s)                                          # a shot left without references gets the ones its prompt names
            if linked:
                s["entities"] = linked
                changed.append("entities")
        if {"keyframe_prompt", "refs", "entities"} & set(changed):
            p.reset_stage(s, "keyframe")
        elif {"motion_prompt", "duration", "audio_start", "audio_end", "kind", "continuity", "segment_prompts", "end_from", "end_change", "video_loras", "guide_prompt", "motion_engine"} & set(changed):
            p.reset_stage(s, "video")
        continuity.sync_keyframe(p, s)
        p.save()
        warn = (continuity.problems(self.app, p, s) if s.get("kind") == "video" else []) + (getattr(self, "_lora_notes", None) or [])
        self._lora_notes = []
        return (f"Updated {s['id']}: {', '.join(changed) or 'no changes'}" + (" . PROBLEMS - fix them now with update_shot: " + "; ".join(warn) if warn else ""),
                {"shot": s["id"], "changed": changed, "problems": warn})

    def _reposition(self, p: Project, a: dict):
        shot = p.shot(a.get("shot_id", ""))
        if not shot:
            return f"error: no shot {a.get('shot_id')}", {}
        try:
            reposition.resolve_source(p, shot, a.get("source"))
            if not str(a.get("motion") or "").strip():
                raise ValueError("say what should move and where it should end up")
        except ValueError as e:
            return f"error: {e}", {}
        job = self.app.jobq.enqueue(p.id, "kf_reposition", {"shot_id": shot["id"], "motion": str(a["motion"]), "source": a.get("source"), "target": a.get("target"), "seconds": a.get("seconds")})
        return (f"Queued: animating {a.get('source') or 'the current keyframe'} of {shot['id']} so the pieces move into place; the best frame will become a new keyframe attempt (the old ones stay). Tell the user it is on its way "
                "and that the clip for this shot will be re-rendered from the new keyframe.", {"shot": shot["id"], "job": job.get("id") if isinstance(job, dict) else None})

    def _fix_clip(self, p: Project, a: dict):
        shot = p.shot(a.get("shot_id", ""))
        if not shot:
            return f"error: no shot {a.get('shot_id')}", {}
        e = videoloras.get(a.get("lora", ""))
        why = None if not e else (None if e["route"] == "v2v" else f"{e['id']} is not a repair LoRA")
        if not e or why or videoloras.status(self.app, p, e, shot):
            return f"error: cannot use '{a.get('lora')}' to fix a clip: {why or (videoloras.status(self.app, p, e, shot) if e else 'unknown LoRA; usable: ' + ', '.join(x['id'] for x in videoloras.usable(self.app, p, 'v2v')))}", {}
        if not p.final_file(shot, "video"):
            return f"error: {shot['id']} has no finished clip yet; fix_clip works on an existing clip", {}
        job = self.app.jobq.enqueue(p.id, "clip_fix", {"shot_id": shot["id"], "lora": e["id"], "instruction": str(a.get("instruction") or ""), "strength": a.get("strength")})
        return (f"Queued: {e['name']} on {shot['id']}. A changed version of the clip will appear as a new attempt (the original stays and can be selected again). Tell the user it is on its way.",
                {"shot": shot["id"], "lora": e["id"], "job": job.get("id") if isinstance(job, dict) else None})

    def _update_entity(self, p: Project, a: dict):
        e = p.entity(a.get("name", ""))
        if not e:
            return f"error: no entity '{a.get('name')}'; existing: {[x['name'] for x in p.data['entities']]}", {}
        etype = a.get("type") or e["entity_type"]
        desc = (a.get("description") or e["visual"]).strip()
        ua = e.get("user_asset")
        if a.get("reference_asset"):
            asset = p.asset(a["reference_asset"])
            if not asset or asset["kind"] != "image":
                return f"error: unknown image asset '{a['reference_asset']}'", {}
            ua = asset["id"]
        new = new_entity(e["id"], etype, e["name"], desc, p.data["plan"].get("style", ""), ua)
        new["order"] = e["order"]
        new["stages"]["keyframe"]["attempts"] = e["stages"]["keyframe"]["attempts"]
        new["stages"]["keyframe"]["budget_start"] = len(new["stages"]["keyframe"]["attempts"])
        p.data["entities"][p.data["entities"].index(e)] = new
        p.invalidate_entity(new)
        p.save()
        return f"Updated entity {new['name']}; its reference and the keyframes using it will be regenerated.", {"entity": new["id"]}

    def _start(self, p: Project, a: dict):
        if not p.data["shots"]:
            return "error: there is no plan yet — call save_plan first", {}
        # this tool runs inside the chat turn, which itself holds busy="chat:<pid>"; only *other* jobs block a start
        if self.app.busy and self.app.busy != f"chat:{p.id}":
            return f"error: the GPU is busy with another job ({self.app.busy})", {}
        return ("Generation requested. The app will now unload you from the GPU, render everything in ComfyUI and reload you "
                "afterwards to review the results. End your turn now with one short sentence."), \
            {"start": {"shot_ids": a.get("shot_ids"), "review": a.get("review", True)}}

    # ------------------------------------------------------------------ chat turn
    async def turn(self, p: Project, text: str | None, asset_ids: list[str], auto: bool = False, internal: bool = False) -> AsyncIterator[dict]:
        """One planner turn. `internal`: the app is instructing Qwen (not the user typing): the message is kept for the model but hidden from the chat window."""
        app = self.app
        cfg = app.cfg
        if text is not None:        # text=None: answer the messages the user already left in the chat while the GPU was busy (queuedchat.py)
            p.data["messages"].append({"role": "user", "content": text, "assets": asset_ids, "t": now(), **({"auto": True} if auto else {}), **({"hidden": True} if internal else {})})   # auto: the app answered for the user after no reply
            p.save()
            if not auto and not internal:
                from . import transcripts
                transcripts.on_user_message(app, p, text)             # pasted lyrics + a machine transcript: align them now (plain code, not left to the model)
        else:
            from . import queuedchat, transcripts
            for m in p.data["messages"]:                              # messages left while the GPU was busy, read in this turn
                if m["role"] == "user" and m.get("delivered_at") and time.time() - m["delivered_at"] < 30 and not m.get("lyrics_checked"):
                    m["lyrics_checked"] = True
                    transcripts.on_user_message(app, p, m["content"])
        yield {"type": "phase", "phase": "planner", "msg": f"Loading {cfg.planner_model}…"}
        act = getattr(app, "set_activity", lambda *a, **k: None)
        act("planner", "Qwen: reading your message and thinking", "Chat")
        await app.vram.to_planner("chat")
        act("planner", "Qwen: reading your message and thinking", "Chat")
        yield {"type": "phase", "phase": "planner", "msg": "ready"}

        start_req = None
        truncated = 0
        empty_retry = 0
        plan_changed, sb_rounds = False, 0
        for _ in range(24):  # tool loop (long plans arrive in batches)
            vision = await app.ollama.has_vision(cfg.planner_model)
            if not vision and not getattr(p, "_warned_vision", False):
                p._warned_vision = True
                yield {"type": "warning", "msg": f"{cfg.planner_model} has no vision projector — reference images are NOT visible to it."}
            messages = [{"role": "system", "content": self._system(p)}] + self._history(p, vision)
            content, thinking, calls = "", "", []
            opts = {"num_ctx": cfg.planner_ctx, "temperature": 0.7, "num_predict": -1}
            try:
                async for chunk in app.ollama.chat_stream(cfg.planner_model, messages, tools=self.tools_for(p) or None,
                                                          think=(cfg.planner_think and not truncated and not empty_retry) or None,
                                                          options=opts, keep_alive=cfg.planner_keep_alive):
                    m = chunk.get("message", {})
                    if m.get("thinking"):
                        thinking += m["thinking"]
                        act("planner", f"Qwen: thinking it through ({len(thinking) // 4} tokens so far)", "Chat")
                        yield {"type": "thinking", "text": m["thinking"]}
                    if m.get("content"):
                        content += m["content"]
                        act("planner", "Qwen: writing the reply", "Chat")
                        yield {"type": "token", "text": m["content"]}
                    if m.get("tool_calls"):
                        calls.extend(m["tool_calls"])
                        act("planner", "Qwen: calling " + ", ".join(c.get("function", {}).get("name", "a tool") for c in m["tool_calls"]), "Chat")
            except OllamaError as e:
                if "invalid tool call" not in str(e).lower() or truncated >= 2:
                    raise
                # the tool call ran past the output budget and was cut off mid-JSON: nothing was saved. Tell the model and retry smaller.
                truncated += 1
                yield {"type": "warning", "msg": f"The plan was too long for one tool call and got cut off — retrying in smaller batches (attempt {truncated}/2)."}
                p.data["messages"].append({"role": "user", "hidden": True, "t": now(), "content": (
                    "SYSTEM NOTE: your last tool call was cut off because it was too long, so NOTHING was saved. Do not think at length. "
                    "Call save_plan again with ONLY the first 6 shots (include title, script summary, style and the entities), keep every prompt under 60 words, "
                    "then continue with save_plan append=true calls of at most 6 shots each until the timeline is covered.")})
                continue
            am = {"role": "assistant", "content": content, "t": now()}
            if thinking:
                am["thinking"] = thinking
            if calls:
                am["tool_calls"] = calls
            p.data["messages"].append(am)
            if not calls and not content.strip() and thinking and not plan_changed and empty_retry < 2:
                # the whole output budget went into thinking (a long transcript + history fills the context): no reply, no tool call, nothing saved. Ask again without thinking.
                empty_retry += 1
                yield {"type": "warning", "msg": f"Qwen used its whole output budget thinking and produced no answer — asking again without thinking (attempt {empty_retry}/2)."}
                p.data["messages"].append({"role": "user", "hidden": True, "t": now(), "content": (
                    "SYSTEM NOTE: your last turn ended while you were still thinking, so NOTHING was saved and the user saw no answer. Do NOT think at length now. "
                    "Act immediately: if you were asked for a storyboard, call save_plan with ONLY the first 6 shots (title, script summary, style and the entities; every prompt under 60 words), "
                    "then continue with save_plan append=true calls of at most 6 shots each until the timeline is covered. Otherwise answer in two sentences.")})
                continue
            if not calls:
                if plan_changed and not start_req and cfg.storyboard_review and sb_rounds < 2 and p.data["shots"]:
                    # STAGE 1 critic: text-only storyboard checks before any GPU time is spent
                    sb_rounds += 1
                    yield {"type": "phase", "phase": "planner", "msg": "Critic: reviewing the storyboard…"}
                    rv = await app.critic.storyboard_review(p)
                    yield {"type": "critic", "stage": "storyboard", "verdict": rv["verdict"], "issues": rv["issues"][:12], "round": sb_rounds}
                    p.data["messages"].append({"role": "note", "content": (
                        f"🧐 Storyboard critic ({sb_rounds}/2): " + ("all four checks passed (coverage, continuity, shot clarity, pacing)."
                         if rv["verdict"] == "pass" else "problems found — " + "; ".join(rv["issues"][:6]))), "t": now()})
                    if rv["verdict"] == "fail":
                        plan_changed = False
                        p.data["messages"].append({"role": "user", "hidden": True, "t": now(), "content": (
                            "SYSTEM NOTE: the storyboard critic reviewed your plan and found these problems:\n- " + "\n- ".join(rv["issues"][:12]) +
                            "\nSuggested fixes: " + " ".join(rv["fixes"][:4]) +
                            "\nFix them now with update_shot / update_entity (or save_plan with append=true for added shots). Then tell the user in one or two sentences what you corrected.")})
                        continue
                break
            for c in calls:
                fn = c.get("function", {})
                name, args = fn.get("name"), fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                result, payload = self.run_tool(p, name, args)
                if name in ("save_plan", "update_shot", "update_entity") and not result.startswith("error"):
                    plan_changed = True
                p.data["messages"].append({"role": "tool", "tool_name": name, "content": result, "t": now()})
                yield {"type": "tool", "name": name, "args_summary": _summ(name, args), "result": result, "payload": payload}
                if name in ("save_plan", "update_shot"):
                    yield {"type": "project", "project": p.data["id"]}
                if payload.get("start"):
                    start_req = payload["start"]
            if start_req:
                break
        p.save()
        if start_req:
            yield {"type": "start_generation", **start_req}
        yield {"type": "done"}


def _summ(name: str, args: dict) -> str:
    if name == "save_plan":
        return f"{args.get('title', '')} — {len(args.get('shots') or [])} shots"
    if name == "update_shot":
        return f"{args.get('shot_id')}: {', '.join(k for k in args if k != 'shot_id')}"
    return ""
