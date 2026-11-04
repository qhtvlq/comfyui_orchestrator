# ComfyUI Orchestrator

A local chat app that turns *"make me a short film / TikTok / product teaser"* into rendered media, by
orchestrating **Ollama** (a big multimodal LLM) and **ComfyUI** (image / video / lip-sync models) on one GPU.

```
 you ──chat + images + audio──▶ PLANNER (Qwen 3.8 27B, vision)
                                  │ writes script, splits into shots, saves prompts
                                  ▼
                 unload Qwen ─▶ ComfyUI renders keyframes (Flux.2 Klein, optionally with your reference images)
                                  │            (optional small "runner" model sits beside ComfyUI for dispatch/triage)
                 free ComfyUI ─▶ Qwen reloads, LOOKS at every keyframe, compares to the plan
                                  │ misses → rewrites the prompt → back to ComfyUI (up to N attempts)
                 unload Qwen ─▶ ComfyUI animates keyframes (LTX 2.5: image→video, or image+audio→lip-sync)
                 free ComfyUI ─▶ Qwen reviews sampled frames of each clip, same revise loop
                                  ▼
                              ffmpeg assembles output/final.mp4 (master audio laid under it for audio-led films)
```

Everything runs on your machine. Only one "heavy" thing is on the GPU at a time, and the app does the
swapping (`/api/ps` → unload → `/free` → verify with `nvidia-smi`).

## Prerequisites

> **Only tested on Linux.** It may not work on Windows or macOS.

`pip install -r requirements.txt` installs the Python libraries only. You also need:

- **Python 3.10+**
- **Ollama** running on port 11434, with a vision-capable planner model pulled
- **ComfyUI** running on port 8188, with its model files and the LTX 2.5 / MiniMax H3 custom nodes (file list: [models_to_download/](models_to_download/README.md))
- **ffmpeg** and **ffprobe** (for example `sudo apt install ffmpeg`)
- **A strong NVIDIA GPU** (developed on a 32 GB RTX 5090; smaller cards need smaller model variants)
- **`config.json`**, copied from `config.example.json` with the paths changed to yours
- Optional: **Blender** (choreographed motion only) and the text-to-speech setup below

Notes: `requirements.txt` includes `demucs`, which pulls in torch (a multi-GB download and it can replace a
GPU-specific torch you already have). Transcription runs with the Python at `whisper_python` in `config.json`,
so that environment needs `faster-whisper` installed.

## Run

```bash
cd ComfyUI_Orchestrator
pip install -r requirements.txt        # everything pip can install
cp config.example.json config.json     # then edit paths/models, or use the Settings tab
./run.sh                               # → http://127.0.0.1:8777
```

Needs: Ollama (11434), ComfyUI (8188), `ffmpeg`/`ffprobe`. Optional: Blender (only for
choreographed motion; everything else works without it). Settings live in `config.json` (created from the
Settings tab) — URLs, models, review thresholds, etc.

## Setup details

* **Python 3.10+, Linux** (only tested on Linux). `requirements.txt` includes faster-whisper and demucs (which pulls in torch, a multi-GB download).
* **GPU:** developed on a single 32 GB card (RTX 5090). Smaller cards need smaller model variants; the planner
  (27B vision model) plus a video model are never loaded at the same time.
* **Ollama models:** pull or import a *vision-capable* planner (see "Vision setup note" under The models) and set
  `planner_model` in `config.json`. `runner_model` is optional.
* **ComfyUI + models:** install ComfyUI, put model files under its `models/` folder, and set `models_dir` to it. The
  Models tab lists what was found; the bundled workflows in `workflows/` name the exact files they expect.
  The LTX 2.5 / MiniMax H3 custom nodes must be installed in ComfyUI for video.
* **Text-to-speech (optional):** runs under ComfyUI's Python with a private copy of the libraries it needs:
  `pip install --target tts_site transformers==4.57.3 huggingface_hub==0.36.0 tokenizers==0.22.1`.
  Create voices from the Voices UI; they are stored in `voices/` (not tracked by git).
* **Blender (optional):** only for choreographed motion; it is found on `PATH`, otherwise edit `BLENDER` in `orchestrator/motiongfx.py`.
* **Licenses of models and tools:** see `THIRD_PARTY.md`.

## Using it

1. **New project**, then describe what you want. Attach reference images (📎, drag-drop or paste) and/or an
   audio file. Audio is transcribed with faster-whisper (if the venv in `whisper_python` exists) so the planner
   knows *what is said when* and can cut lip-sync shots on phrase boundaries.
2. The planner may ask a couple of questions, then writes the script and saves a **storyboard** (right pane).
   Every shot has: kind (`video` / `lipsync` / `image`), duration, a keyframe prompt, a motion prompt,
   reference images and (for audio-led shots) an audio range. Edit anything by hand — or just tell the planner.
3. Say "looks good, generate" (or press **Generate**). The status bar shows the phase:
   `planner` → `rendering` → (`reviewing`, only if automatic review is on) → … Each attempt, its reviewer score and the issues found are kept per
   shot; click an attempt to choose it as the final one. Shots that never reached the score threshold within
   the attempt budget are flagged ⚑ and keep their best attempt.
4. When all shots are done the final cut is assembled automatically (button **Assemble final** to redo it).

Per-shot **Regenerate keyframe + clip** / **clip only** are in the expanded shot card.

## Consistent characters, locations and props

When the planner writes the script it declares every **character, location and recurring prop** as an *entity*
(rich standalone visual description, optionally pointing at one of your uploaded images). The pipeline then runs
a `refs` stage **before** any keyframe: one reference image per entity, rendered once (character on a neutral
background, location without people, prop on a clean background), reviewed like any other result. Every shot
lists the entities it contains (max 3, characters first), and its keyframe is rendered with those references as
conditioning (`flux2_klein_edit1/2/3`) plus an automatic preamble ("image 1 shows Elias (the character) …"). The
**Cast & sets** section of the storyboard shows each reference, lets you edit its description, swap in your own
image, pick a different attempt, or regenerate it — which re-renders every shot built on it.

## The critic (how results are checked)

> **Off by default.** Automatic review (`auto_review` in `config.json`, or **Settings → Critic → Review results
> automatically**) is disabled out of the box: shots render once and are marked done, with no vision-model check and no
> re-rendering. Turn it on if you want the checks below to run on every keyframe and clip; it is slower and keeps the
> vision model busy between renders.

The vision model acts as a **skeptical QA reviewer** with many narrow checks; every check is one model call that returns
the same JSON (`description`, `inventory`, `findings[]` with item/expected/observed/**location**/severity, `verdict`,
`confidence`, `fix`). The prompts are plain files in `prompts/critic/*.txt` (shared ground rules in `_common.txt`) and are
re-read on every call, so you can edit them while the app runs. Code entry point: `Critic.run_check(check, images, context)`.

Rules enforced **in code**, not left to the model: describe-before-judge and count-before-judge are in the prompts, but
any critical finding forces `fail`; a finding without a location is discarded; `unsure` is never a pass — it is cropped,
zoomed and re-checked, then treated as a fail; a pass with confidence < 0.6 is `unsure`; invalid JSON twice = `unsure`.

| stage | checks (run cheapest-first, stop at the first failure) |
|---|---|
| storyboard (text only, right after the planner saves a plan; failures go back to the planner automatically, max 2 rounds) | coverage · continuity · shot clarity · pacing |
| keyframe | anatomy (image only; full image **and** a zoomed crop around each detected subject) · prompt adherence (judges the *opening state* for clips) · consistency vs each reference, side by side · style · technical |
| clip (≈6+ labeled frames: first, last, ≥4 between, more past 5 s) | start-frame match · anatomy over time · identity drift · motion · morphing/flicker · camera |
| lip-sync clip | speech content vs the script line · picture/audio sync (speech recognition vs mouth frames) |
| assembled movie | last frame of each shot vs first frame of the next, for shots sharing a character/location |

**After a failure:** the fixes are merged into one revised prompt (+ a negative prompt where the workflow has one — LTX; Flux/H3 get
positive wording only), a **new random seed** is drawn, and the shot is retried (max 4 attempts). After the cap the attempt with the
fewest critical (then minor) findings is kept and marked `needs_review`; the run continues. If 3+ shots fail the same consistency
check the run **stops** and re-runs the storyboard check with the failure pattern (a note appears in the chat for the planner).
Every attempt's full critic JSON, prompt and seed are saved in `shots/<id>/critic/`; `manifest.json` per project lists every
shot's final status (`pass` / `needs_review`), attempts used and best asset.

### Calibration (`critic_tests/`)
`critic_tests/bad/` and `good/` hold assets with a `.json` label (check, defect, expected item, location hints). Score any prompt
change with `python scripts/run_critic_tests.py [--set bad|good] --note "what I changed"` — it reports the detection rate on the
bad set, the false-fail rate on the good set and whether the finding's item/location is right, saves the run with a hash of the
prompt files and compares with the previous run. Keep a revision only if detection improves without a large rise in false fails.
In the UI, **Report missed defect** under a shot's attempts adds that asset to `bad/` with its label. The seed set is small
(9 bad / 19 good — aim for 30 / 20), so treat the rates as indicative only.

## Video models: LTX 2.5 or MiniMax H3

Pick per project (storyboard header 🎞 selector), per shot (shot editor → *Video model*), or set the default in
Settings. `ltx25_*` and `h3_*` workflows both offer image→video and image+audio→lip-sync. H3 runs the turbo
LoRA at ~0.6 MP, 3–15 s clips, and anchors your audio with `MiniMaxH3AddGuide` for lip-sync. The planner is only
shown the selected family's workflows and clip-length limits; if a family can't do a job it falls back to one that can.

## Image models: registry, router, locked look, bake-off

The app no longer defaults to one image model. On startup it **scans `models_dir`** (default `~/ComfyUI/models`, headers only — never
the weights) into `model_registry.json` and tells you what is new or flagged. Then, per project, a **router** chooses one *look*:

1. **brief → attributes** (LLM): medium, style category, style tags, readable-text needed?, new vs edit, reference images, aspect, count, speed vs quality, destination.
   A few clear-cut categories (line art, stickers, posters) are also enforced by keyword rules.
2. **capability filter** (code): drops models without readable-text support when text is required, models that don't fit in VRAM, missing files, unusable workflows.
3. **rank** (code): style fit → measured quality (bake-off + critic results) → speed. Until measured, the starting priors in `orchestrator/model_kb.py` apply;
   anything under `measured` in the registry overrides them; your bake-off preference outranks both.
4. **LoRAs** (LLM picks, code validates): only if the LoRA's base matches the model *and* its style tags match the brief, ≤ 3, strength 0.6–0.8.
   Untagged or unrelated LoRAs are never attached automatically.
5. **prompt style + settings**: sampler/steps/cfg/resolution from the registry entry; each shot's prompt is rewritten in the model's native style
   (SDXL tags + negative prompt, Ideogram 4 JSON with the project's art direction, Qwen edit instructions; Flux 2 / Z-Image / Krea 2 take detailed paragraphs).
6. **decision record** saved in the project (`look`: model, edit model for reference shots, text model for title cards, LoRAs, settings, reason, fallbacks, post steps,
   ranking, dropped candidates) and **locked**: every image of the project uses it. Exceptions that may switch model: title cards/graphics (`graphic` shots → Ideogram 4),
   reference-conditioned shots (edit model), and critic fallbacks. Shots are rendered grouped by model so each big model loads once per batch.

**Critic ↔ routing.** After two failed attempts with the same model on a shot the pipeline switches to the next model in the look's fallback chain (prompt rewritten for it,
its output compared against the look's approved reference by the style check) instead of only changing the seed; the attempt cap and best-of/`needs_review` rules still apply.
Every verdict is folded into the model's `measured[category]` and repeated defects into `weak_spots`, which the router reads next time.

**How LoRAs are verified.** A LoRA's *module names and input dimensions* are matched against the tensors of every installed base model (≥ 90 % → `high` confidence).
Diffusers/XLabs/renamed formats are classified from their key patterns (medium confidence) and are only attachable after a **test-load**: the app renders the same seed with and
without the LoRA on its suspected base and requires a measurable difference (Models → *Test-load unverified LoRAs*, or `POST /api/registry/verify`).

**Bake-off** (Models tab, or `POST /api/bakeoff`): 8 prompts per category in `bakeoff/prompts.json` (hands, crowds and a sentence of text included) × every candidate model
(with a matching verified LoRA) × seeds → critic scores, seconds/image and peak VRAM → `measured`, plus a contact sheet per category. *Prefer* stores your pick.
Outputs live in `bakeoff/<date>/…` and double as a regression set for the critic.

**Reference images: `direct` vs `replace`.** Text-to-image models (Krea 2, Z-Image, SDXL, Ideogram …) cannot take a reference, and the edit models re-render in their own
style. So a shot with character/prop references is made one of two ways (`ref_mode`: auto / direct / replace; per shot in the shot editor, default in Settings):
*direct* — an edit model (Klein, Qwen) sees the references; *replace* — the **look model draws the whole scene** with generic stand-ins ("a small red fox"), then
**Qwen Image Edit replaces the stand-in with the reference** (image 1 = scene, image 2/3 = character/prop) while keeping the scene's pose, lighting and style. `auto` uses
*direct* only when the look model shares the edit model's family (Klein) and *replace* otherwise; if direct editing keeps failing the critic's consistency/style checks,
the shot escalates to *replace* before any model is swapped. Locations are described in the scene prompt rather than swapped in. Each attempt records `strategy`,
the intermediate scene image (`base_file`) and the scene prompt.

**Benchmark** (Models tab → *Benchmark speed/VRAM*, `POST /api/benchmark`): seconds per image (warm) and peak VRAM for every installed model file, fp8/int8/NVFP4 variants separately.
`python scripts/scan_models.py` runs the scan from the command line and prints the report. Existing projects that already contain images keep their Flux 2 Klein look instead of being re-routed.

**Post steps** in a look's `post` list run on finished still images: `upscale` (4×) and `remove_background` (BiRefNet → PNG with alpha); `face_detail` is not wired yet.

**Verify-first report** (Models tab): misfiled or doubtful files found by the scan — LoRAs sitting in `checkpoints/`, helper models, the SD 1.5 class checkpoints, a 0-byte LoRA,
an unreferenced text encoder in `latent_upscale_models/`, the missing base Qwen-Image model, Klein 4B LoRAs without a 4B base — each with the evidence.

## Approval workflow (you decide the look, the references and the final cut)

New projects move through six stages: **Brief → Style samples → Reference images → Keyframes → Video clips → Review** (the *Workflow* tab).
You approve the brief, the style and the references; the critic screens keyframes and clips on its own.

- **Brief**: editable form (premise, tone, audience, length, aspect, must-haves, avoid), drafted from the chat. Approving it starts style exploration.
- **Style samples**: one representative scene rendered in 3-5 clearly different styles (default 4; the router may pick a different model/LoRAs per style). The critic only checks anatomy/technical defects and silently regenerates them. Per card: *Choose this one*, *Like this, but change X* (Edit with Qwen Image Edit, or Regenerate from a revised prompt; 3 variations), *Regenerate all*, *Combine ticked*. Unlimited rounds. Choosing writes `look_bible.json` (model, LoRAs + strengths, prompt prefix/suffix, negative, approved sample as style reference, palette, feedback history, sampler settings) and locks the look.
- **References**: the storyboard is drafted as text first. Each character/location/prop that appears in more than one shot gets 3 options in the approved look; *Choose*, *Regenerate with feedback* (feedback joins that asset's prompt history), *Vary*, *Edit*. *Approve all* stays disabled until every reference has a chosen image. Needing several looks for a character = several references.
- **Keyframes / clips**: run automatically (critic, 4 attempts, fallback, best-of flagged `needs_review`). By default the app pauses after keyframes so you can look at the filmstrip; the *auto-continue* toggle skips that pause.
- **Review**: per shot *Approve* (also for flagged shots), *Reject*, *Request change* (free text; the app says whether it will edit the keyframe, regenerate it, or redo only the clip, with asset count and time, and waits for your OK), *New seed*, version history/revert, *Trim* (assembly only, original kept), reorder, delete, add shot. Project-level: change the look, swap a reference.
- **Invalidation**: changes mark dependents `stale` and list them with an estimate; approved work is never regenerated without confirmation (`/change/plan` then `/change/apply` with `confirm:true`).
- **Persistence**: every generation is a job in `projects/<id>/jobs.json` written before it runs; a restart resumes the queue. Pause/resume/cancel from the Queue card. Results stream in as each image finishes.
- Projects created before this change keep the old one-shot Storyboard flow.
- Tests: `python -m pytest tests` (no GPU needed).

## Style words must not carry scene content

The approved look's **style words** (a prefix and suffix) are added to the prompt of every reference and keyframe. They are first written while the style samples are drawn, all of the same sample scene, and a model describing "the look of this picture" tends to describe the *picture*: one project's style words began `dark fantasy forest, cliff edge, bioluminescent moss, rolling fog, glowing deer eyes in shadows`, so an underwater location was sent to the image model as "dark fantasy forest ... glowing deer eyes ... an ethereal underwater world", and came back with trees and deer.

- **At the source:** the style proposals, feedback and combine steps are told the style words may describe only HOW things look (medium, rendering, texture, palette, lighting quality, mood, camera look), never WHAT is in the picture, and never contain "no X" phrases.
- **When a style is approved**, and **once automatically for projects approved before this existed (before their next reference, keyframe or clip job)**, the words are cleaned: "no gore / no human faces" are moved to the negative list (image models draw things named in a positive prompt, "no" or not); then Qwen keeps the how and drops or rewrites the what, knowing the film's other locations ("dark fantasy forest" becomes "dark fantasy"). Your original words are kept and the cleaning happens once per look. On the project above it kept `first-person POV, moonlit teal and silver palette, stylized 3d render, smooth surfaces, soft lighting, ethereal, mysterious, cinematic` and removed the forest, cliff, moss, fog and deer eyes.
- **You can see and control it:** on the References screen, *Style words added to every image* shows exactly what is added to every prompt, lets you edit it, *Clean again*, or *Restore the original*. A manual edit is never cleaned again behind your back. Images already made are not changed; regenerate the ones you want redone.

## What happens to audio you supply (transcribe / use as is / write a script)

Before anything is transcribed or written, the app decides what your audio is. Three plans, shown on the Script screen with **who decided and why**, changeable with one click (*It has words* / *Instrumental* / *New script and audio*) while the project is at the Script stage:

| Plan | When | What happens |
| --- | --- | --- |
| **Transcribe** | the audio has words: speech, a voiceover, a song with lyrics | it is transcribed (or your lyrics are aligned to it) and you fix the transcript |
| **Use as is** | instrumental music, or audio that is simply to be used as it is | **nothing is transcribed and no script is written.** The music is the master track; in music-video mode its tempo, bars and sections decide the cuts, you can edit the section map, and approving means "use the music as it is" |
| **Script** | you want a story with new audio (or attached nothing) | the supplied audio is set aside (it can be brought back), a script is written by the writer model and the speech is generated |

The criteria, first match wins: **(1)** your own words ("instrumental", "no lyrics", "just the music", "no vocals", "replace the audio", ...) or your button press; **(2)** the intent Qwen reads from your brief and messages (text only: it cannot hear); **(3)** the audio itself: a signal check (beat vs. speech) and then a vocal-separation probe measuring how much of the track has a voice, under 8% means instrumental; **(4)** a safety net after transcription: a music file that gives fewer than 6 words is switched to *instrumental* and its transcript discarded, because Whisper invents words ("thank you", repeated syllables) for music that has none. If the audio cannot be inspected it defaults to transcribe and says so.

New projects no longer transcribe at upload (that was what made Whisper hallucinate lyrics for instrumental tracks, which the planner then read). Verified on a real instrumental made by removing the vocals from the test song: decided *instrumental* in 15 s (a voice in 0% of the track) with no transcription and no script; the original song with vocals (a voice in 81%) went to transcription. For music with no words, sections are named from what the music does: sections that return are linked, and clearly louder sections are cut faster, like a chorus.

## If you do not answer (auto-answer)

When the assistant asks you something in the chat and you do not reply, it carries on by itself instead of waiting forever.

- After each reply the assistant's last message is checked (by the model itself, after a quick pre-filter for question-like text) for "am I waiting on the user, and what would I recommend?". Optional offers like "anything else?" do not count. The assistant is also told to end every question with its own recommendation.
- If it is waiting, a countdown starts (**Settings > Chat > `auto_answer_s`, default 120 seconds, 0 = never**) and appears above the message box: *"In 1:42 I'll go ahead with: ..."* with **Wait, I'll answer** (cancels it) and **Go ahead now**.
- When it runs out: a yes/no or "Do I go ahead?" becomes **"Yes, go ahead."**; a choice or an open question becomes the assistant's **own recommended answer**, said as you. It is sent as a normal message from you, marked "sent automatically" in the chat, and the assistant continues exactly as if you had typed it (tools, brief drafting, starting generation).
- Any message you send cancels it, and typing in the box pushes it back by at least a minute. Clicking an approval on a screen or starting generation also cancels it (the question is moot).
- It never takes the GPU from other work: if something else is running it waits for it to finish. At most **3 automatic replies in a row** (`auto_answer_max`; resets when you speak), so an assistant that keeps asking cannot run away with the project.
- The countdown is saved with the project, so a restart does not lose it (it resumes at least 30 seconds later, so a long outage never fires an old question instantly).

## Writing pipeline (the Script stage)

A **Script stage** sits between the brief and style exploration (stages: Brief → **Script** → Style → References → Keyframes → Clips → Review). Qwen stays the orchestrator and critic; a specialist writer model drafts and revises.

- **Routing**, decided per project and saved as a record (`writing.route`): *structure-only* work (music video, ad, explainer, voiceover) → Qwen alone, no bible, one review round; *short narrative* → Cydonia, light bible, two review rounds; *feature-length* → Cydonia level by level, full bible and continuity ledger. Override it on the Script screen or in intake chat ("use Cydonia", "Qwen only", "no script"). A project cut to supplied audio skips the stage. If the writer is not installed or fails twice, Qwen writes, the script is flagged `written_by_fallback` and a notice appears.
- **Text-model registry:** `text_models.json` (id, role, Ollama model, context window read from the model's metadata, `run_ctx`, `max_chunk_tokens`, prompt format, strengths, license note). Cydonia is served by the same Ollama (`hf.co/TheDrummer/Cydonia-24B-v4.3-GGUF:Q5_K_M`, Mistral `[INST]` template applied by Ollama). One text model is resident at a time; work is batched by model.
- **Flow:** writing brief → bible → scene plan (Qwen) → draft in chunks (writer) → format check in code (headings, character cues match the bible, no missing scenes; failures go straight back and do not use a review round) → Qwen review 1 → revise → Qwen review 2 → final revision → one final Qwen check that only records flags. **Hard cap: two reviews and two revisions per level**, counted in project state. Round 2 reports `fixed / partly / not_fixed / regressed` for every earlier finding (never re-raising a closed one) and adds only blocker/major findings; if round 2 finds nothing open, the second revision is skipped.
- **The small orchestrator** (`scriptlib.py`, plain code): groups findings by scene, fills chunks up to the writer's `max_chunk_tokens` counting the scenes, findings, triggered bible entries, neighbour summaries and voice notes, splits oversized findings at scene boundaries, splices rewritten scenes back by id, and asks once more for a malformed scene before keeping the old one.
- **Story bible:** the app owns `bible/bible.json` (characters, locations, rules, objects, timeline, tone, with trigger keywords). It does the lorebook job itself: only entries triggered by the scenes being written are sent. **Export to SillyTavern / Import edits back** use SillyTavern's World Info file in `SillyTavern/data/default-user/worlds/` (installed v1.19.0); there is no live integration. Human edits win. Character appearance text feeds the storyboard's reference entities.
- **Feature-length:** treatment (approve it first: the main human checkpoint) → outline → scene list → scenes written by sequence, each level with its own two-round cap, a continuity ledger entry after every scene (`bible/ledger.json`), and a final whole-script pass that only records flags.
- **Outputs:** `script/script.fountain`, `script/scenes.json` (scene id, heading, characters, `location_id`, summary, `visual_beats`, dialogue lines with speaker and text, estimated duration, status, flags) and the bible. The storyboard is drafted *from* `scenes.json`, and each shot carries the `scene_id` it covers.
- **Script screen:** the script, the critic's remaining flags (⚑, with the previous version of a scene), what changed between rounds, hand-edit a scene, *Rewrite with feedback* (a new pass with the same cap), *Approve script*. Editing a scene after style/references were approved shows the stale-asset plan first (that scene's shots, keyframes and clips; new characters get a reference row) and waits for confirmation.

## Audio and assembly (timeline, mix, preview)

The movie is rebuilt from `timeline.json` with ffmpeg and a few filters, not a model. **The app never generates music**: you attach your own, or export stems and score it in an editor.

- **`timeline.json`:** every shot in order (picture, start, length after trim, dialogue lines with offsets, its effects file, status) plus music placements and the mix settings. Trim, reorder and delete only change this file; nothing is regenerated.
- **Mix:** dialogue first at the reference level (0 dB), effects below it (-9 dB), music below both (-12 dB), music **ducked under dialogue** with sidechain compression, a limiter, short fades at every cut, and loudness normalised to the project target (default **-14 LUFS**, adjustable) with a verify-and-nudge step so the file really lands on target. The video model's own audio is **muted by default** (the mix uses approved speech and generated effects); tick *keep the video model's own audio* to bring it in.
- **Cached stems:** `output/stems/{dialogue,sfx,music}.wav` are rendered once and reused. A gain, mute, solo or loudness change re-runs only the final mix; changing one dialogue line or one clip re-renders only that stem / that picture.
- **Preview and checks (no model):** *Build preview* writes `output/preview.mp4` and checks: every shot has a picture, audio files exist, dialogue sits inside its shot, no two lines overlap unless the script says so, length matches the timeline, loudness within tolerance, no clipping, no shot silent while the rest has sound. Approving the review keeps the same render as `output/final.mp4`.
- **Music:** *Add music* stores your file untouched under `audio/music/`, places it on the timeline, and shows length, tempo and where its loud sections collide with dialogue (information, not a decision). No music is a valid result.
- **Export stems** (zip): dialogue, effects, music, picture with no audio and the mixed preview, all time-aligned, plus `timeline.json`, for your own editor.
- **Per-track control** in the review player: gain slider, mute and solo for dialogue / effects / music.
- **The listener (supplied audio):** the language model cannot hear (the installed Qwen has no audio input), so a small toolkit of specialist tools produces evidence and the user fixes the result. A project whose audio drives the film is routed to **transcription instead of script-writing**; the transcript is what you approve at the Script gate.
  - *Classify* speech / singing / mixed from the signal (beat periodicity; pitch steadiness is reported but not used because synthetic voices hold pitch like singers). You can correct the label and re-run.
  - *Transcribe* with faster-whisper (word timestamps, `condition_on_previous_text=False`). **Songs:** a vocal separator (HTDemucs) is used only to find where the singing is, then the *original mix* is transcribed region by region. Measured on the Midnight Bone Bus song against its real lyrics: transcribing the whole mix 95% word error; vocal stem 47%; vocal-regions pipeline **20%** (the spec's "about one word in five"). `large-v3` beat `large-v2` here (20% vs 32%), the opposite of the published benchmark, so v3 is the default and, when your lyrics are known, **both are run and the better alignment wins**.
  - *Vocal separation runs on the GPU when this Python's torch can use it, on the CPU otherwise* (`listener.separation_device`; about 0.3x real time, so a 4-minute song takes about a minute and a half). The torch in this Python (2.1.1, CUDA 12.1) predates the RTX 5090 and has no numpy-2 bridge, so tensors cross to and from numpy through `torchnp.py`. Whisper itself runs on the GPU as before.
  - *Known text* (lyrics pasted in the chat, or dialogue from the writing pipeline): transcription is skipped and your words are force-aligned to the audio; lines that do not match what the audio says are flagged, and every word keeps a time.
  - *Transcript editor:* words the model was unsure of are underlined (never silently dropped), retype a line (re-timed), assign a speaker, split / merge lines, mark sections you do not want. Approving saves `audio/transcript.json`, the only file later stages read; any later edit re-opens the approval. The storyboard for an audio-driven film is drafted from it (shots get `audio_start` / `audio_end`).
- **Voices and speech** (a **Voices** stage after the script, only when the script has dialogue or narration and no audio was supplied):
  - *Voice library* (`voices/`, shared by every project): a voice is made by **describing it** (the app generates 3 candidates to listen to) or from a **reference clip you supply** (you must tick that you have the right to use it; the app transcribes it if you give no text). Either way the chosen clip becomes a saved Qwen3-TTS clone prompt, and **every line of that character is spoken through it**, which is how a voice stays the same across a film. You approve a sample line per voice (or ask to hear another line) before any speech is made.
  - *Spoken-form script:* the original text is kept for subtitles; a separate copy goes to the voice. Numbers, years, currency, times, ordinals, decades and abbreviations (Dr./St. by context) are expanded by code; Qwen is asked only when a bare 4-digit number could be a year or a quantity, and for respellings of names. Respellings live in `<project>/voices/pronunciations.json`, so a name fixed once stays fixed.
  - *Generate and listen:* each line is spoken, then **Whisper transcribes it and the words are compared with the spoken form**. A failing line changes one thing (a new seed, or a respelling when a name was said wrong) and tries again, at most **4 attempts**; the best take is kept and flagged `needs_review`. Only the failed line is re-recorded, never the others. Batched by model (all TTS, unload, all checks, then Qwen for respellings).
  - *Measured on this machine:* a voice is designed in a few seconds, a line takes about 2-3 s to speak, and 10 test lines plus 8 script lines all passed the listen-back check with 0% word error on the first take. Voice identity stays steady across lines (per-voice pitch spread 9-16%) while two different voices stay clearly apart (67 Hz in the test).
  - *Placing lines:* after the storyboard exists, Qwen assigns each line to a shot of its scene and says whether the speaker is on screen. A shot's capacity is enforced in code (longest clip minus lead-in and tail), overflow spills into the next shot of the scene, and a scene with more speech than its shots can carry is **flagged**. **Speech length sets the shot length.** An on-screen speaker makes the shot `lipsync`, and the video model receives that shot's **approved speech file** (the mix uses the same file, never the video model's own audio). The storyboard draft is told each line's length.
  - *Editing:* change one line's text, spoken form, voice or a pronunciation; only that line is re-recorded, and after a clip exists the plan (that shot's clip, and its sound effects later) is shown and confirmed first.
  - *How it runs:* Qwen3-TTS runs in a worker process under **ComfyUI's Python** with a private copy of `transformers 4.57` in `tts_site/` (the pack's library does not work with transformers 5.x); killing the worker is how the GPU is handed back to the language models.
- **Music-video mode** (a sung song was supplied; switch on or off with the *This is a music video* box on the transcript screen). The song drives the edit and stays the **master audio** (full level; effects stay quiet at -18 dB and optional; no speech is generated):
  - *Song structure* (`audio/songmap.json`, editable): tempo, bars (the bar phase is where the accents fall), and sections. If your lyrics have `[Verse]` / `[Chorus]` headers, **those are the structure**, aligned to the audio and moved to the nearest bar line, with instrumental breaks found in the gaps and an intro and outro; `Final Chorus` is a chorus again. Without headers the sections are detected from the audio (beat-synchronous self-similarity) and repeats recognised by repeating lyric lines, but that is a first guess: the screen says so and every label, boundary, split and merge is editable. A repeated section points back at its first occurrence. Measured on Midnight Bone Bus: 152 bpm, 13 sections recovered exactly from your headers.
  - *Cut plan* (code, not the model): one shot slot per piece of the song, every slot inside the video model's clip limits, contiguous with no gap from 0 to the end of the song. Each slot knows which lyric lines it covers and whether the singing fills the slot. The pacing and the cut positions come from the music itself (see *Beats, onsets and the energy curve* below): shorter shots where the energy curve is high, each cut on a bar line or a strong beat or hit.
  - *Shot list* (Qwen): a concept with recurring characters, locations and props, one visual motif per kind of section, then the content of each slot, section by section. A section that **repeats is shown what its first occurrence looked like** and keeps the locations and motif while varying framing and action. `audio_start`, `audio_end` and `duration` always come from the cut plan. Lip-sync is allowed only on slots where the singing fills the slot and a character is in frame, and is **capped in code at about 55% of the sung slots** (choruses first), the rest becoming cutaways. Live: 46 shots tiled the 193 s song with no gaps.
  - *Stale rules:* each shot remembers the lyric lines and the section it spans. Editing a lyric line redoes **only the shots that cover it**; moving, splitting or merging a section redoes only the shots of the sections touched. Both show the plan first and need your confirmation. Splitting or merging transcript lines is blocked once shots exist (shots refer to line numbers); edit the text instead.
- Not built yet (the rest of the audio spec): sound effects (MMAudio's nodes need a ComfyUI restart to load), pronunciation (phoneme) and emotion checks, and a lip-sync test of the video models with generated speech (the wiring is in; I have not run LTX or MiniMax on it).

## Bundled workflows (`workflows/`)

| name | stage | what |
|---|---|---|
| `flux2_klein_t2i` | keyframe | Flux.2 Klein 9B text→image (4 steps, ~10 s) |
| `flux2_klein_edit1` / `edit2` / `edit3` | keyframe | Flux.2 Klein 9B edit with 1 / 2 / 3 reference images (character + location + prop) |
| `ltx25_i2v` | video | LTX 2.5 22B distilled image→video with generated audio |
| `ltx25_ia2v` | video | LTX 2.5 image + **your audio** → lip-sync/talking/singing clip |
| `h3_i2v` / `h3_ia2v` | video | MiniMax H3 turbo image→video / image + your audio → lip-sync |
| `z_image_turbo_t2i`, `krea2_turbo_t2i[_int8]`, `flux1_dev_t2i`, `flux2_dev_t2i` (GGUF), `flux2_klein_base_t2i`, `ideogram4_t2i[_nvfp4]`, `sdxl_t2i`, `sd15_t2i` | keyframe | text-to-image per architecture (checkpoint/file chosen by the router; built by `scripts/build_image_workflows.py`) |
| `qwen_edit_2511_1/2/3` | keyframe | Qwen Image Edit 2511 (Lightning 8-step) with 1–3 reference images |
| `post_upscale` | post | 4× model upscale |

They are generated from ComfyUI's own templates by `scripts/build_bundled_workflows.py` (it flattens the
subgraphs into API format, swaps in the models you have installed, and exposes size/seed/duration/prompt
as parameters). Workflows whose nodes or model files are missing on your ComfyUI show up as *problems*
in the Workflows tab and are never offered to the models.

### Add your own workflow

Either use the **Workflows → Import** form or the CLI:

```bash
python scripts/import_workflow.py my_wan_i2v.json --name wan22_i2v --stage video --kind video \
       --description "Wan 2.2 I2V — fast, energetic motion, no audio"
```

Both a normal saved workflow (UI format; subgraphs are flattened) and "Save (API Format)" JSON work. Then open
`workflows/<name>.meta.json` and check `params` — it maps logical inputs to `[node_id, input_name]`:
`prompt, seed, width, height, duration, fps, image, audio, audio_start, ref1, ref2`. `limits` gives the clip
length range, `min_refs/max_refs` the number of reference images a keyframe workflow takes. The description
is what the LLMs read when deciding which workflow fits a shot.

## The models

| role | default | notes |
|---|---|---|
| planner + reviewer | `qwen3.8-27b-vl:q5kxl` | must be **vision-capable**; see below |
| runner (optional) | `llama3.1:latest` | small model that lives next to ComfyUI while it renders |

**Runner modes** (`runner_mode`): `lazy` (default) loads the small model only when a decision is really
ambiguous — several workflows fit a shot, or a render failed with an unfamiliar error; `always` keeps it
resident for the whole render phase (costs ~5 GB VRAM that ComfyUI can't use); `off` is fully deterministic.
Out-of-memory errors are handled without any LLM: free everything, retry at 75 % resolution.

### Vision setup note (important)

Importing a bare GGUF into Ollama (`FROM Qwen3.8-27B-UD-Q5_K_XL.gguf`) gives a **text-only** model — Ollama
answers `image input is not supported … provide the mmproj`. The vision projector must be paired with it:

```bash
curl -L -o Qwen3.8-27B-mmproj-F16.gguf https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/mmproj-F16.gguf
cat > Modelfile <<'EOF'
FROM /path/to/Qwen3.8-27B-UD-Q5_K_XL.gguf
FROM /path/to/Qwen3.8-27B-mmproj-F16.gguf
EOF
ollama create qwen3.8-27b-vl:q5kxl -f Modelfile      # reuses the existing weights blob; adds only ~0.9 GB
```

The app checks `/api/show` for the `vision` capability; the top bar shows a warning if the planner can't see,
and the review step is skipped (rather than rubber-stamping everything) in that case.

## Layout

```
orchestrator/   server.py (REST+SSE) · planner.py (chat agent + tools) · pipeline.py (render/review loop)
                reviewer.py · runner.py · vram.py (GPU swapping) · comfy.py · ollama.py · ui2api.py · workflows.py
static/          the web UI (no build step)
workflows/       API graphs + .meta.json
projects/<id>/   project.json, assets/, shots/<sid>/ (every attempt kept), output/final.mp4
```

## Notes & limits

* The first load of each model costs time (Qwen 27B ≈ 10–20 s from page cache; LTX ≈ 30–60 s). Keyframes for
  *all* shots render before the first clip, and clips are reviewed in one batch, so model swaps happen a few
  times per run, not per shot.
* Clip lengths are bounded by the workflow (`limits`); the planner is told the range and `save_plan` reports
  violations back to it. Lip-sync segments are cut from the master audio by start/duration inside the graph.
* The reviewer can't hear: for lip-sync clips it checks mouth movement/face stability, not audio sync.
* One GPU job at a time (chat, render and assembly are mutually exclusive); the UI disables Send while busy.

## Decision timer for the workflow (autogate.py)

The chat auto-answer only covers questions the assistant asks in the chat. The workflow has its own decision points, which are buttons: approve the brief, the script or the voices, pick a style, pick a
reference image per item, continue to video. When the project is waiting on one of these, nothing is running, and you do nothing for `auto_answer_s` seconds (default 120), the app makes the choice itself
and carries on, then says in the chat what it chose.

* what it picks: the style Qwen recommends (it reads the brief and the samples), the best reference image per item (one the critic passed beats one it flagged, then the newest), a designed voice per
  speaker with the speech generated, and otherwise it approves what is on screen. The finished-film review is not on the timer unless you add `"review"` to `auto_gates` in the settings.
* a banner above the chat shows the countdown with **Wait, I'll decide** (that decision only) and **Go ahead now**. Any click, edit or typing on the project pushes the deadline back.
* it never counts down while a job is running, the GPU is busy, or a chat question has its own countdown. A step that fails is held and explained in the chat, not retried every few seconds; keyframes or
  clips that still fail after two automatic tries wait for you.
* **Generate** on a workflow project does what the timer would do next (it never runs the old one-button pipeline, which skipped the gates and stopped on its own after three failed checks).
  Keyframes show in the Workflow tab as soon as they exist.

## Longer and seamless shots (continuity.py)

A video model only makes clips up to a fixed length (LTX 2-10 s, MiniMax 3-15 s). Each video shot has a **continuity** setting, in Qwen's toolbox (`save_plan` / `update_shot`: `continuity`,
`segment_prompts`, `end_from`, `end_change`) and in the shot editor on the Storyboard tab:

* **single** (default): one clip from the keyframe.
* **extend**: a longer shot. Set the duration to the full length (say 18 s). The clip is made in segments of about the model's longest clip: segment 1 starts from the keyframe, every next one starts from
  the **last frame** of the one before, and they are joined into one clip (the repeated frame is dropped, the audio is faded a hair at each seam). `segment_prompts` gives the action of each segment;
  without them the shot's motion prompt is reused, told to carry on without a cut.
* **guided**: a longer shot of ONE fluid motion (a bird crossing the sky, a ship sailing, a skateboarder, a car, a runner). Chained segments drift: even when each starts on the last frame of the one before, the
  speed, direction and pose change from clip to clip (measured: a runner moved 5x faster in the second half of a chained shot). So the whole motion arc is rendered ONCE as a single fast clip (the longest the
  model makes; `guide_prompt` describes the entire motion as one quick action, and `end_from` can make it finish on a chosen picture); the guide is cut into one piece per segment, each piece is slowed back
  down to the pace of the final shot (frame interpolation, to an exact 8n+1 frame count), and each piece steers one segment through the Union Control IC-LoRA (workflow `ltx25_control`: Canny edges of each
  guide frame), the first segment starting on the keyframe and every next one on the last frame of the one before. The segments are joined. Same measurement on a guided shot: 3.9 vs 4.0 (steady pace).
  The guide clip is kept, so a critic retry only re-renders the segments. The Union Control LoRA is a 2.3 file that was tested working with the 2.5 model here; sizes must be multiples of 64 (the
  canvas presets are). Cost: one guide clip plus one render per segment. Qwen picks `extend` for a series of different moments and `guided` for one continuous movement.
* **first_last**: one clip that starts on the keyframe **and ends on a chosen picture** (workflow `ltx25_flf`, LTX with a guide on the last frame). `end_from` is `next_shot` (the next shot's keyframe, so the shot
  flows straight into the next one: a match cut), a shot id, or `generate` (the app edits this shot's keyframe by `end_change`, e.g. "the stag has turned to face the camera", keeping everything else).
  `extend` + `end_from` makes the last segment a first-and-last-frame clip, so a long shot also lands on that picture.
* **choreographed**: a clip whose motion is **planned and drawn first**, then repainted (see the next section). One clip; for a person or animal that must walk / run along a precise path, or a precise camera move.
* lip-sync and still shots stay single. If no two-frame workflow is installed the clip is still made, without the end picture, and the clip's note says so.
* the critic reviews the joined clip like any other; a clip made to end on another shot's keyframe is marked stale when that keyframe is re-rendered; time estimates count one render per segment.
* the segments of each clip are kept next to it (`video_aN_segK.mp4`), the Storyboard shows "⛓ N segments" and the end picture under the clip.

## Choreographed motion (choreo.py, motiongfx.py, scripts/blender_control.py)

`continuity: "choreographed"` (Qwen's `update_shot`, or the shot editor: *Continuity* + *Repaint with*). Plain image-to-video lets a walking person stand still or glide; this makes the movement come out as planned.

1. **Qwen plans the motion** from the shot's keyframe and `motion_prompt` (`motiongfx.plan_motion`): the horizon line, each subject (its box, kind, real height, pace still / walk / run), its path as keyframes, and the camera move (zoom / pan).
   A plan that would walk the subject out of the picture is clamped to stay in (the push-in zoom included).
2. **Blender draws an animatic** (`scripts/blender_control.py`, headless, Cycles on the CPU, no VRAM; about 1.5 min for 5 s): the keyframe's own background with the subject painted out (copied from clean pixels beside it), and over it
   a lit 3D figure placed where the subject's feet are in the keyframe, with a perspective camera that dollies / pans as planned. A person is a mannequin with a procedural walking or running gait (cadence from the pace, path from the plan),
   in **colours sampled from the keyframe's own person** (skin, hair, coat, trousers, shoes, and the coat's hem height). Anything else is an ellipsoid with a bob.
3. **A video model repaints it from the keyframe.** Setting `motion_engine` (per shot; default `choreo_engine` in config.json, `ltx`):
   * `ltx`: LTX 2.5 + the Union Control IC-LoRA (workflow `ltx25_control`, Canny edges of the animatic). Fastest (about 90 s for 5 s) and the most faithful to the keyframe.
   * `h3`: MiniMax H3 reference-to-video (workflow `h3_motion_ref`, keyframe = `<Picture 1>`, animatic = `<Video 1>`). About 210 s for 5 s; a looser identity but a freer performance, and it makes its own sound.

The plan and the animatic are cached on the shot (`motion_plan`) while the keyframe, the motion prompt and the length stay the same, so the critic's retries only re-render the clip. The storyboard shows the plan and a link to the animatic under the clip.

What the bake-off on one beach shot (2026-10-14, bakeoff/motion_1..3) showed, for choosing the control style: a 2D cut-out sliding over the plate makes every model glide with a frozen pose; a flat 3D silhouette or depth map gives a real gait on LTX and H3 but a mannequin-like
look on Wan; the detailed animatic above gave the best result on LTX and H3. **Wan 2.1 VACE** copies a detailed control literally instead of repainting it, so it is not offered (its workflow `wan_vace_control` stays in `workflows/` for experiments:
`python3 scripts/motion_bakeoff.py --keyframe kf.png --brief "..." --out bakeoff/x --models ltx,wan,h3 --styles blender_detailed,blender_silhouette` compares models and control styles side by side).

Limits: one clip (2-10 s on LTX, 3-15 s on H3); people work best (a clear full-body subject standing on the ground), other subjects are an ellipsoid; the subject's path is on the ground plane (it moves left / right / toward or away from the camera, it does not jump);
needs Blender (`motiongfx.BLENDER`, /snap/bin/blender) and the Qwen vision model for the plan.

## Beats, onsets and the energy curve drive the timing (audio_features.py)

Plain signal processing with librosa, no language model. One analysis pass over the audio gives (`audio_features.analyze`, cached in `<project>/audio/features.json` while the file is unchanged, stored in the song map too):

* **beats** and **bars** (beat tracking; the bar phase is where the accents fall),
* **onsets**: when something is struck or starts, each with a strength 0-1,
* an **energy curve**: loudness at 20 points per second, smoothed over 0.4 s, 1.0 = as loud as this music gets.

How they set the cut plan (`songmap.plan_slots` -> `audio_features.cut_times`):

* *How many shots*: the wanted shot length depends on the energy at that moment (the section kind's base length, 30% shorter at full energy, 30% longer in near silence, always inside the model's clip limits), integrated over the section. A swell into a chorus gets more cuts than the same length of verse.
* *Where they fall*: cuts are evenly spaced in that budget, so they bunch up where the music gets loud, then each snaps (within 30% of the local shot length, at most 1.2 s) to the best place: a **bar line** beats a **strong onset on a beat**, which beats a plain **beat**, which beats a strong **off-beat** hit. Nothing near enough: the cut stays where it is.
* Each shot's `audio_start` / `audio_end` / `duration` come straight from that plan, as before. A song map made before this existed has no onsets or energy curve and is cut on the bar lines as before; "Detect structure" again upgrades it.
* The song card draws the curves: energy (blue), onsets (white spikes, taller = stronger), bars (faint lines) and the planned cuts (orange) over the section colours.

Also available to anything that needs a time: `GET /api/projects/{pid}/audio/features` (the whole analysis for the master audio) and `GET /api/projects/{pid}/audio/snap?t=12.3&tol=0.6` (the best cut position near a time, which kind it is, and the energy there).

Measured on the 17-minute Leverage audio: analysis 2.6 s; with its transcript the cut plan made 288 slots (2.4-4.7 s) that tile the whole file, 119 cuts on a bar line, 167 on a strong hit on a beat and 1 on a plain beat; the quietest sections average about 4.1 s a shot against about 3.4 s in the loudest.

**Environment note:** librosa 0.10 calls `scipy.signal.hann`, which scipy removed in 1.13. With scipy 1.17 (installed 2026-10-16) its beat tracker raised an error that the music import swallowed, so tempo and beats came back empty. `audio_features.ensure_librosa_compat()` puts the window back where librosa looks (idempotent), and `tests/test_audio_features.py` fails if beat tracking ever stops working.

## Video LoRAs (video_loras.json, videoloras.py)

`video_loras.json` is what Qwen is told about each LTX LoRA (what it does, **use when**, **do not use when**, strength, trigger word, how to write the prompt). Edit that text to change how it chooses. The
app offers a LoRA to Qwen only when its file is in ComfyUI's loras folder, its LTX version matches the video model in use (LTX 2.5 now), and a workflow can run it; the Models tab lists every LoRA with
the reason when one is not usable (the LTX 2.3 / 2.0 ones need those models, "Ingredients" is not wired yet).

* **Shot LoRAs** (exploded view, BTS movie set, slow motion, cinemagraph) shape a clip while it is rendered. Qwen sets `video_loras` on a shot with `update_shot` (or tick them in the shot editor); the
  clip is re-rendered with them, trigger words added, at the tested strength (exploded view 0.5 and BTS 0.8 come from the model cards). At most two per shot.
* **Repair / effect LoRAs** (colourise, decompression, deblur, clean plate, water, day to night, 2x upscale) take a finished clip and make a changed version of it (video to video, workflow `ltx25_v2v`).
  Qwen uses the `fix_clip` tool (stages: clips, review), or press **Fix with a LoRA…** under a clip's attempts. The result is a new attempt, selected; the original attempt stays and can be selected again.
  The model works in 8n+1 frames, so a clip that comes back a few frames short has its last frame held and the original audio restored, so timing does not change.
* Qwen is told to use no LoRA by default, to re-render (not use a LoRA) for wrong content, anatomy, identity or motion, to fix one thing at a time, and to say which LoRA it used and why.

## Repositioning a keyframe with a clip (reposition.py)

When an image model keeps getting the ARRANGEMENT wrong (the raccoon is always under the table) but some image has all the pieces, the planner's **`reposition_keyframe`** tool (or **Reposition via a clip…**
under a shot's keyframe attempts) animates that image for a few seconds with a prompt that moves things into place ("the raccoon climbs onto the table and sits on top of it"), takes 7 frames from the end
of the clip, has Qwen look at them and choose the one that shows the wanted arrangement (sharpest, settled, not mid-motion; the last frame if no vision model), and makes it a new keyframe attempt (selected;
the critic reviews it; the old attempts stay). `source` can be the current keyframe (default), `attempt:N`, an uploaded image id, or `shot:sNN`; `target` is the wanted arrangement in words (default: the
shot's keyframe prompt). The clip and all candidate frames are kept next to the keyframe, and the shot's clip (and any clip made to end on this keyframe) is marked for re-rendering. Qwen is told to try a
better keyframe prompt first. It fixes arrangement, not missing pieces, style or anatomy, and the video model redraws the subject as it moves, so a character seen only from behind will not keep a face it
never showed; check the result.

## Export to Velorn (velorn_export.py)

**Export to Velorn** on the Review screen (or Qwen's `export_to_velorn` tool, or `POST /api/projects/{pid}/export/velorn`) writes the film as a NEW project folder under `~/Velorn` (`velorn_dir` in the settings)
that the Velorn editor opens with *Open project*. The format was written from Velorn's own source: a project is `project.comfystudio` (JSON) plus `assets/video|audio|images`; Velorn rebuilds its posters,
filmstrips and playback caches itself.

* **Video 1:** every shot in order (the clip, or its keyframe held for the shot's length), frame-aligned to the project's fps, with the app's trims kept non-destructive (the full clip is in the project).
* **Dialogue / Sound effects / Music:** each on its own audio track at its place on the timeline, with the mix's per-track gains and each music placement's trim, fades and gain. Muted / soloed tracks arrive
  muted (sound effects hidden from the mix still come in, on a muted track, so they can be switched on). In music-video mode the song that drives the film is the music track.
* **Video model audio** (optional): the sound the video model made for each clip, on its own track, linked to its picture.
* **Markers:** one per shot with its id and title, so a shot can be found in Velorn and sent back for regeneration.
* Not carried over: ducking of music under dialogue and loudness normalisation (use Velorn's own), and the shot-level prompts (they stay in this app).
* A folder is **never overwritten**: a second export becomes `<title> (2)`, so edits made in Velorn are not lost. Checked by loading the export through Velorn's own timeline and asset loaders (all assets resolve,
  clip positions / trims / gains as exported); not opened in the Velorn window itself.

## Qwen reads the transcript of your audio (transcripts.prompt_text)

When audio is uploaded to a workflow project it is transcribed straight away (a `transcribe` job: it classifies the audio first, and music with almost no words is set aside as instrumental instead of
getting invented lyrics). Unless you already said it is instrumental or to be replaced. The transcript is then part of what Qwen reads: the chat's asset list and the brief writer both show it
(time-stamped, speaker names, "may contain mistakes / not approved yet"; capped at ~12k characters), so the brief and the plot follow what is actually said. While it is still being made they are told so.
Fix wrong words in the transcript card on the **Script tab** (each line saves when you leave it); the Script step then keeps the transcript instead of redoing it, and the audio plan treats an existing
transcript as "transcribe".

## Your own pictures in the style samples (styles.decide_scene_refs)

When the style samples are made, Qwen first looks at the pictures you uploaded (with their names and notes) and says which of them show an item that **appears in the chosen scene** (the cereal box, a
character, a prop); pictures of things not in the scene are ignored. Every sample is drawn in its own style; once the samples are settled, a look-swap-look pass puts your real item in: (look) is a stand-in for it in the picture? if not, nothing is pasted
(the edit model would cover the scene with the product shot); (swap) Qwen Image Edit replaces it at the same place, size and angle, in that sample's art style; (look) is everything in the scene still there? if
not, the un-swapped picture is kept and the card says why. It is decided again at every round (a new upload counts, a removed one stops), at most two pictures per
sample. The sample card shows "📎 uses your picture: …"; if the swap fails the plain scene is kept and the card says so. Edit-route revisions ("like this, but…") start from a picture that already has the item.

## Talking to Qwen while the GPU is busy (queuedchat.py)

The Send button is never locked out by a render or another job. A message sent while the GPU is busy is saved in the chat marked **⏳ queued** (attachments too) instead of being refused. As soon as nothing is
using the GPU and no job is waiting, and a few seconds after your last queued message, Qwen is loaded and reads everything you left, in order, and answers it in one turn. If you send a message while the GPU is
free, or the auto-answer timer fires first, the queued ones are simply read in that turn. They stay in the chat, so every later Qwen turn also sees them.

## Job time estimates (stagejobs.JobRunner.learned_factor)

The "~60s" next to a job used to be a fixed guess for every step that had no formula of its own. Now each job stores its size-based formula (`base_s`), and the estimate shown is that formula times the median
`actual / formula` of the last 8 finished runs of the same step across all projects (needs 2+ runs; clamped to 0.25x-8x; resumed and instant runs are ignored). The queue shows how long a running job has been
going ("storyboard_draft · running 6:12 so far · usually ~6 min") and says "taking longer than usual" past 1.5x; hover for what the estimate is based on.

## References always reach the keyframes (entity_links.py)

Qwen lists, per shot, which reference pictures are visible (`entities`). Its re-saves of a plan kept dropping that list, and then the keyframes were drawn from words alone (a different mom, son and product
in every shot). Now: (1) a re-saved shot that is plainly the same one (same position and title) keeps the fields Qwen left out (references, audio range, scene...); (2) a shot with no references listed gets the
ones its keyframe prompt names (whole-word, character > location > prop, at most 3), when the plan is saved, when `update_shot` runs, when the references are approved, and just before the keyframes job
draws anything (a chat note says which), and at the end of the storyboard draft. (`POST /api/projects/{pid}/link_references` does the same on an old project by hand; there is no button, nothing needs it.) Anything Qwen or you listed is never changed.

## Style samples must show the scene, and how image models are ranked

* **Scene check.** For each scene Qwen lists the 2-5 things that must be visible for a picture to be that scene (every character, the key objects). Each style sample is first checked for them (one look by the
  vision model); a sample that leaves one out fails with "[scene] missing: a boy", the fix goes into the next attempt, and such failures weigh 10x in "keep the best". Anatomy and technical checks come after.
  The card shows "⚠ missing: …" when the kept attempt still lacks something.
* **Ranking against the average.** The critic is strict, so every model fails most attempts. Counting raw pass rates against untested models' default scores had pushed the most-used models (Flux 2, Qwen Image,
  Krea 2) below SDXL checkpoints that had never been tried. A measured model is now compared with the average pass rate of all measured models in that category (bounded 0.6x-1.2x of its prior, 10 pseudo-runs),
  and a defect counts as a weak spot only when it recurs in a fifth or more of that model's runs.
* **Scenes with several subjects** (two characters, or three or more things) mark down tag-prompt models (SDXL, SD 1.5) by 0.2: they draw one subject and drop the rest.

## One model at a time: how each step uses the GPU

Every step works in whole batches, so the LLM and the image model are each loaded as few times as possible:

* **Style samples:** Qwen plans all four → ComfyUI draws all four → Qwen looks at them once (does each show the scene? any flaws?) → shown to you. Flaws are **flagged, not redrawn** (`style_attempts`, default 2: the only
  reason for a second drawing is a sample that leaves out part of the scene). With an uploaded picture of something in the scene there is one more ComfyUI pass (the swap) and one look to confirm nothing was lost.
  This step used to redraw all four samples up to four times over critic nitpicks (25 minutes on one run).
* **References / keyframes / clips:** plan all → draw all → the critic checks all → the failed ones are re-planned together → draw all of those → … (`max_attempts`, default 4 rounds).
* **Shown as soon as rendered.** A reference or style picture appears the moment it exists, marked "⏳ rendered, being checked…", and loses the mark when the critic has looked at it. (Before, a picture only
  appeared after its check, so the first reference showed up alone while the rest, already rendered, waited their turn: it looked like the LLM was reloaded after one image.)

## Editing when a transcript line starts and ends

On the **Script tab** (transcript card) and in the Script step's transcript editor, each line's start and end are boxes (type `0:03.2` or `3.2`, press Enter or click away) with a **▶** that plays just that
stretch of the audio, so you can hear where a line really begins and ends. Changing a time spreads the line's words over the new span in the same proportions (flags such as "unsure" are kept). The lines stay in
order and inside the audio; overlapping a neighbour is allowed and the toast says by how much. An approved transcript is re-approved with the edit (later stages read the new times); shots already built on that line
are listed and marked stale first, as for a changed word. `PUT /api/projects/{pid}/transcript/lines/{id}` takes `start` and `end` next to `text`, `speaker` and `unwanted`.

## Best of three for every style sample (styles.takes_loop)

Each style sample is now drawn **three times** with the same prompt and a different seed (`style_variants`, default 3; 1 = draw once), all in one go with the image model loaded once. Qwen then looks at each
sample's three takes side by side (one comparison per style) and picks the best: first the one that shows the whole scene, then the fewest visible flaws (garbled text, extra tails or fingers), then the one that best
has the described look. Only that take is shown (the card says "🎯 best of 3 takes: <why>"); the other takes are kept as small thumbnails you can open, and the one you press "Choose this one" on is the shown one. The picked take is
then checked for the scene and the user's own item; if it still leaves out part of the scene, the style gets one more batch of three (with the missing part added to the prompt) and the new takes are compared with the
previous best. "Make variations" and "Combine" still make the 3 separate samples you asked for. Without a vision model the first take is shown.

## Keeping the planner fully on the GPU (vram.py)

Qwen (21.8 GB on disk, about 24 GB loaded with its context) must be loaded when ComfyUI has let go of the GPU. If it is loaded while ComfyUI still holds its image models, Ollama silently puts the layers that do
not fit on the CPU (one load had 18 of 66 layers on the GPU: 7.7 GB of the model), which is several times slower. Now: the hand-over re-asks ComfyUI to free its models every 5 s and waits up to 60 s for the memory to
actually drop (it used to give up after 20 s and load anyway); after loading, `/api/ps` is checked, and if less than 97% is on the GPU the app frees everything and loads it once more; if it still does not fit it
logs a WARNING. The GPU pill's tooltip shows "7.7 of 24 GB on the GPU ⚠ 69% on the CPU: slow" whenever a model is partly on the CPU.

## Style reference: "make it look like this" (styles.analyze_style_reference)

Upload an image in the style you want (**🎨 Upload a style reference** on the Style step or the Assets tab, or switch any uploaded picture to "Style reference" in the Assets tab). It is never drawn into the
film as an item; it is only a model for the look. When the styles are generated:

1. **Qwen studies it** (vision) and reverse-engineers the look: a name, what it is (medium, rendering, palette, lighting, composition), the 3-6 things that make it distinctive, and the prompt words that carry it
   (prefix, suffix, negative), described as how things look, never what is in the picture. Shown on the Style step; studied again only when the picture changes.
2. **Style 1 is the faithful reproduction** (marked "= your reference", using exactly the words worked out from the picture, and the model type/LoRAs the router picks for that medium); styles 2-4 are close
   variations that change one thing each (warmer palette, less detail, heavier outlines...), all in the reference's family. Without a reference, the four styles are as different as possible, as before.
3. **Best of three is judged against the reference**: Qwen sees the reference next to each style's three takes, rates how closely each take's look matches it (0-10, shown on the card as "🎨 match to your
   reference: 8/10") and prefers the closest after the scene and flaw checks.

The words from the chosen sample become the film's look as usual (applied to every reference, keyframe and clip prompt). Qwen also knows in chat which pictures are style references.

## Qwen reads how a picture was made (imagemeta.py)

Generated images usually carry their recipe inside the file, and the app reads it when a picture is uploaded: **ComfyUI** (the `prompt` graph, or just the editor's `workflow`: the model, every LoRA with
its strength, the positive and negative text followed through guidance / string / combine nodes, sampler settings, size, and extras such as ControlNet, IP-Adapter, an input image), **A1111 / Forge / SD.Next**
(PNG `parameters` or the JPEG/WebP EXIF comment, including `<lora:name:0.8>` tags), **InvokeAI**, and any other tool's PNG Comment / Description text, passed on as it is. The data exists only while the file has
not been re-saved, screenshotted or stripped by a website; pictures without it are simply read by eye.

* **In the chat**, Qwen sees it for every uploaded picture ("how this picture was made (read from the file): made with ComfyUI; model …; LoRAs …; prompt …"), so you can ask it how an image was made or to make something like it.
* **For a style reference** it is the best evidence of the look: Qwen is given the recipe with the picture and writes the style words from the prompt's STYLE words and the model/LoRAs that produced it. The model and LoRAs are
  matched by file name against what is installed here; when the reference's model is installed, **style 1 (the faithful one) is drawn with that very model, those LoRAs at their strengths and the same steps / cfg /
  sampler / scheduler**, and the Style step shows "✓ installed here … → style 1 uses them" (or "not installed here: …"). Styles 2-4 stay free variations. Details are in the Assets tab under "ℹ how it was made".

## What the Style step shows when you upload a style reference

The Style step now follows what the reference allows (`styles.reference_mode`):

| the reference | the Style step shows |
|---|---|
| none | 3-5 clearly different styles that fit the brief (as before) |
| its **recipe could be read** (a ComfyUI graph / A1111 text in the file) **and its model is installed here** | **ONE sample**: a new scene drawn with that same workflow (model, LoRAs at their strengths, steps, cfg, sampler, scheduler); the style words are worked out from the picture and its prompt. A note ("warmer") changes the words, never the recipe |
| no usable recipe (none in the file, or its model is not installed) | **4 different attempts at recreating it**: each uses a different image model (a different model family where possible, the best-ranked first), each a different wording of the same look (literal; rendering and material; lighting and grade; a looser reading in model terms), all staying in the reference's own category and medium. Qwen compares every take with the reference ("🎨 match to your reference: 7/10") and you choose the closest |

A banner says which case applies, and **Show me other styles instead** ignores the reference and proposes clearly different styles. "Make variations" and "Combine" work on any sample, as before.

**Marking a picture as the style reference:** use the 🎨 buttons, or just say so. A message that says it ("this is the style reference", "make it look like this", "in the same style as...") with the picture attached tags it automatically,
and Qwen has a `set_asset_role` tool for pictures uploaded earlier ("the second image is the style ref"). Before this, telling the chat changed nothing: the app only acts on the picture's role.

## The status line says what is happening (App.set_activity)

The pill at the top right used to show only where the model memory was ("planner · ready", the last thing a chat turn said), so a four-minute thinking pass looked idle. The server now keeps what it is doing and since when, and `/api/status`
reports it while busy. The pill reads, for example, `planner · Style options: planning the style options · 0:42`, `planner · Chat: thinking it through (6200 tokens so far) · 2:10`, `planner · Chat: writing the reply`,
`planner · Chat: calling save_plan`, or `comfy · Keyframes: drawing · 1:05`. Every Qwen step names itself (writing the image prompt for each style, comparing the takes and picking the best, studying your style reference,
checking your item is in each picture, drafting the storyboard...); the clock restarts whenever the step changes. When `planner_think` is on (config), a chat turn can think for minutes before it writes a word.

**Checking a swap.** After the user's picture is swapped in, the app checks that the rest of the scene survived and that the user's own item is in the picture. The scene's required item that the picture REPLACES (the stand-in, e.g. "a box
of 'Schmellog's' Trash Cereal") is not checked by the stand-in's description: the user's real box says something else, and a perfect swap used to be thrown away for that reason. A swap that really loses the scene is still
rejected, and the card has a "view the swap anyway" link to it.

## References stay in view

Once the references are approved the Workflow tab used to show only the keyframes, so they seemed to vanish (and a reference that is your own uploaded picture, like a product box, was never drawn at all: only generated
options were). Now the Keyframes, Clips and Review steps start with a **References used** card: the chosen image of every character, place and prop (your own picture for the ones you supplied, marked "your picture"),
each opening full size. Looking back at the References step (click it in the step bar) also shows your own picture for those rows.

## Use my own image (uploads.py)

Wherever the app generates a picture you pick or accept, **📤 Replace with my image / Use my image** lets you give it your own, and that picture becomes the final one for that slot (no critic, no regeneration):

* **References** (References step, and the Storyboard tab): the picture becomes one more option of that character / place / prop and is chosen at once (marked as yours). `POST /api/projects/{pid}/references/{id}/upload`.
* **Keyframes** (Keyframes step, Review, and the Storyboard tab's keyframe attempts): the picture becomes the shot's newest keyframe attempt and is the selected one, centre-cropped to the project's frame
  (`crop=false` keeps its own size). `POST /api/projects/{pid}/shots/{id}/keyframe/upload`.
* Pictures are normalised to a plain PNG (transparency on white, rotation applied, very large ones reduced to 2560 px; PNG, JPG and WebP, up to 40 MB) and anything that is not a picture is refused with a reason.
* **Nothing finished is redone behind your back.** If clips or keyframes were already made from the image you replace, you are told which shots and how long redoing them takes, and only they are redone (the app's usual change plan);
  with nothing drawn yet there is no question. Every older version stays in the history (choose another reference option, or pick an earlier keyframe attempt) so a replacement can be undone.
* Not offered for the style samples (their words and model come with them, so a foreign picture would have none), video clips, or end frames.


## Pause / Resume (use the GPU for something else)

**⏸ Pause** (top bar) stops the whole app, not just one job. The step in progress (a picture being drawn, Qwen finishing an answer) is allowed to finish, nothing new starts, and as soon as nothing is using the GPU
Qwen is unloaded and ComfyUI's models are freed. The status line says *pausing: finishing …* and then *paused*. **▶ Resume** loads the models again as they are needed and carries on where it stopped.
**Stop right now** (shown while it is still finishing) interrupts the picture instead; the running job goes back to the queue and starts again on Resume (saved pictures and clips are kept).

While paused: the decision timers and chat countdowns stand still (and are moved by the time you were paused when you resume), messages you type are saved and read by Qwen after Resume, and no job starts.
The paused state is stored in `paused.flag`, so a restart stays paused. Speech and transcription steps cannot be cut in half: they finish first.
A job you paused with its own Pause button is no longer restarted by the decision timer: it stays paused until you press its Resume.

## Rewind to an earlier step

Click a finished step in the stage bar to look back at it; the banner there has **↩ Rewind to <step> and start over** (offered for Style, References, Keyframes, Clips, Review). You are shown what will be removed and must confirm.
Everything made after that step is removed and the step is open again: rewinding to **Style** removes the chosen look, the storyboard (shots and reference list), references, keyframes, clips and the film, and keeps the style samples you were shown, so you can pick another or make new ones.
Rewinding to **References** keeps the storyboard and the reference options but un-picks them; **Keyframes** keeps the chosen references; **Clips** keeps the keyframes; **Review** keeps the clips. The brief, script and voices are never touched.
Removed files are moved into the project's `rewound/<date-time>/` folder instead of being erased (delete it to free the disk space). Queued jobs for the project are cancelled, and the 2-minute decision timer is put on hold so it does not choose for you. It refuses while the GPU is busy.

## Saying which style you want in the chat

At the Style step, tell the assistant which sample you want ("I like Soft Watercolor", "go with style 3", "the second one") and that one is locked and the storyboard starts: the assistant has a `choose_style` tool and is shown the sample ids.
As a safety net the decision timer reads the chat too: the newest message that names exactly one sample (by name, number or "the first one") and has no "not / don't / instead of" is chosen instead of Qwen's own favourite. If you name two, or say "I like it but make it darker", nothing is guessed.

## Video straight from the reference images (Ingredients LoRA)

A shot can skip its keyframe: set its **continuity** to *ingredients* (the shot editor, the Qwen `update_shot` tool, or the **🧩 Make clips straight from the references** button on the Keyframes step, which does it for every video shot of 6 s or less that lists its references).
The app lays the shot's chosen reference pictures (characters first and larger, then the location and props) on one black reference sheet at the clip's size and renders the clip with the LTX 2.5 Ingredients IC-LoRA (`workflows/ltx25_ingredients.json`), using its two-part prompt: *Reference sheet: … Generated video: …*.
The model was trained at about 768x448, 24 fps, 5 s (121 frames), so clips are made near that size and at most 6 s (the film scales them to the project size); the sheet is kept next to the clip (`shots/<id>/sheet_aN.png`). Keyframes of other shots are unaffected, and switching a shot back to another mode brings its keyframe back.

## Which video LoRAs the planner knows about

`video_loras.json` lists every LTX LoRA in your models folder (what it is, when to use it, when not to, strength, trigger word); Qwen reads that text for the ones that are usable right now. Three kinds are offered:
modifier LoRAs on a shot (`video_loras`: slow motion, cinemagraph, exploded view, BTS movie set), repair / effect LoRAs on a finished clip (`fix_clip`: colourise, deblur, remove compression, clean plate, water, day to night, 2x upscale), and the two the app drives through a shot setting
(**Ingredients** → `continuity=ingredients`, **Union Control** → `continuity=guided`); the planner is told which setting to use for each.
The LoRAs made for **LTX 2.3** (Crisp / Soft Enhance, 3DREAL, Post-Apocalyptic, Cyberpunk) cannot be used on the LTX 2.5 model by default. Settings → *Video LoRAs* → "Try video LoRAs made for LTX 2.3" offers them as **experimental** (untested here; Qwen only uses them when you ask for that look).
Still not usable: LipDub, Audio-Reactive, Transition, the 2.3 upscaler and the distilled LoRAs (they need a workflow the app does not have), and the old LTX-2 detailer. The Models tab shows the reason for each.

## "I will upload every reference" mode

If you already have a picture of every character, location and prop, switch the project to **uploaded references**: Brief/steps screen → *References:* → "I will upload every reference", or just tell the assistant (it asks once early on when it is unsure: "generate the reference images, or will you upload them all?", and calls `set_reference_mode`).
In this mode there is **no style step and nothing is drawn**. After the script the assistant drafts the storyboard and lists every character / location / prop by name; on the References step you pick the uploaded picture for each (a dropdown, **Match by file name**, or upload one right there). When every item has a picture, *Approve and make the clips* turns every shot into an Ingredients shot (no keyframes: see the section above) and goes straight to the clips.
Rules in this mode: shots are video shots of at most 6 s (stills become short clips; long shots must be split; lip-sync is not possible, so a planned lip-sync shot becomes an ordinary clip that keeps its place in the music), and each shot must list the items it needs. The decision timer never picks pictures for you: it waits, and approves once all are assigned. It can only be switched before any image has been generated; to change later use **↩ Rewind**.

## What the planner knows about prompting the video models and directing shots

The assistant's instructions now include a section from two plain-text files you can edit (no code change, just restart): `prompts/ltx_video_prompting.md` (how to write an LTX 2.5 motion prompt: one flowing present-tense paragraph, shot scale / angle / lens first, ONE camera move with an endpoint, specific sounds, image-to-video rules, and film grammar for a sequence of shots: variety of scale, screen direction, match cuts) and `prompts/minimax_h3_prompting.md` (from your MiniMax H3 skill sheet: stable truth before action, time-ranged beats, bound dialogue, short observable negatives).
The LTX file is distilled from Lightricks' own prompt-enhancer system prompts (shipped in ComfyUI-LTXVideo/system_prompts) plus two public LTX 2.5 guides; the music-video drafter gets a short version. The H3 file only covers what the app drives (first-frame image-to-video and picture + audio lip-sync); H3's Omni-Reference tokens and edit modes are not wired in, and it says so.

## MiniMax H3 straight from reference pictures (ref2va)

A shot with continuity **h3_refs** (shot editor → Continuity → "MiniMax H3 references", or `update_shot`) is made by ComfyUI's core *MiniMax H3 Reference to Video* node from the shot's reference pictures, with **no keyframe**. Unlike the LTX Ingredients LoRA, H3 takes the pictures **separately** (up to 9, in the order characters, locations, props), not one composite sheet.
The app writes the prompt in the form from your MiniMax H3 skill sheet: a `[REFERENCE USE]` block that tags each picture with the node's own tag and gives it one job and an exclusion (`<Picture 1> defines Mara's face, hair, body and wardrobe only. Ignore its background and pose.`), then `[SCENE]` (the shot's motion prompt) and short `[NEGATIVES]`. The Storyboard card shows the numbered pictures. Clips are 5-15 s at 24 fps, about 0.6 MP.
In "I will upload every reference" mode, approving the references picks the route per shot: H3 references when the shot's video model is MiniMax H3 (shot setting, project setting, or the Settings default), otherwise the LTX Ingredients sheet.
**Tested** (2026-10-10, one clip): Shannon + Hospital Room + Blanket, three separate pictures, 5 s at 1056x576 with the turbo LoRA and 6 steps: the clip showed the pink-haired, neck-tattooed character in the barred-window room under the teal blanket, with the requested slow push-in. Only that one clip has been rendered; the sampler settings (6 steps, turbo LoRA, shift 12/3) are copied from the app's H3 image-to-video workflow, not tuned for ref2va. The model file is `minimax_h3_ref2va_pruned_int8_convrot.safetensors`.

## License

MIT (see `LICENSE`), except `scripts/blender_control.py`, which is GPL-3.0-or-later because it runs inside Blender and
uses `bpy` (see `LICENSES/GPL-3.0.txt`). This project does not include or relicense any models; check the license of
each model you download, as some restrict commercial use.
