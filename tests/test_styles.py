"""Style-exploration logic with a fake LLM / router / renderer (no GPU, no models)."""
import asyncio, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pytest
from PIL import Image
from orchestrator import styles, gates, imagegen
from orchestrator.store import Store


def run(c): return asyncio.new_event_loop().run_until_complete(c)


class Fake:
    """Just enough of App for styles.py."""
    def __init__(self, p_dir_holder):
        self.calls = []
        self.cfg = type("C", (), {"planner_model": "q", "planner_ctx": 1024, "planner_keep_alive": "1m", "max_attempts": 2, "review_max_side": 128})()
        outer = self

        class O:
            async def chat(self, model, msgs, **kw):
                sysmsg = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""
                user = msgs[-1]["content"]
                outer.calls.append(sysmsg[:40])
                props = (kw.get("fmt") or {}).get("properties", {})
                if "scene" in props:
                    return {"content": json.dumps({"scene": "A fox kneels by a glowing lantern in a mushroom forest."})}
                if "styles" in props:
                    n = int(user.split("exactly ")[1].split()[0])
                    return {"content": json.dumps({"styles": [{"name": f"Style {i}", "description": f"look {i}", "category": "illustration", "medium": "painting", "style_tags": ["x"],
                            "prefix": f"style{i} prefix", "suffix": f"style{i} suffix", "negative": "blurry"} for i in range(n)]})}
                if "edit_instruction" in props:
                    return {"content": json.dumps({"edit_instruction": "Make it darker; keep the fox.", "name": "Darker", "description": "darker look", "prefix": "dark prefix", "suffix": "dark suffix",
                                                   "negative": "bright", "needs_different_model": False})}
                if "instruction" in props:
                    return {"content": json.dumps({"instruction": "Edit only: " + user.split("Comment:")[1].strip()})}
                if "prompt" in props and "negative" in props:   # refboard prompt revision: keep the current prompt and add the comment
                    cur = user.split("Current prompt:")[1].split("\nEarlier")[0].strip(); com = user.split("New comment:")[1].strip().strip('"')
                    return {"content": json.dumps({"prompt": cur + " | " + com, "negative": "extra"})}
                return {"content": "a muted palette with warm lantern light"}   # palette description
        self.ollama = O()

        class R:
            def registry(s): return {"models": {"m1": {"id": "m1", "base": "b", "workflows": {"t2i": "wf"}, "defaults": {}, "prompt_style": "natural_language_detailed"}}}
            async def decide(s, p, attrs, hint="", force_model=None, persist=False):
                return {"model": "m1", "loras": [{"name": "l.safetensors", "id": "l", "strength": 0.7}], "settings": {"steps": 8}, "edit_model": "e", "fallbacks": [], "prompt_style": "natural_language_detailed",
                        "reason": "r", "attributes": {"category": attrs["category"]}, "post": []}
            async def adapt_prompt(s, e, prompt, ctx): return {"prompt": prompt, "negative": ""}
        self.router = R()

        class V:
            async def to_planner(s, w=""): pass
            async def to_comfy(s, **k): pass
        self.vram = V()
        self.workflows = type("W", (), {"items": {"wf": type("X", (), {"meta": {"params": {"negative": 1}}})()}})()

        class Cr:
            async def merge_fixes(s, stage, prompt, neg, fixes, sup): return prompt + " +fix", neg
        self.critic = Cr()
        self.log = lambda m, level="info": None


@pytest.fixture
def env(monkeypatch):
    st = Store(tempfile.mkdtemp()); p = st.create("t"); p.data["brief"].update(premise="A fox finds a lantern", tone="cozy", audience="kids", must_have=["fox"], avoid=[])
    A = Fake(None); renders = []

    async def fake_t2i(app, pp, entry, prompt, negative, loras, settings, seed, canvas, dest, progress=None):
        (pp.dir / dest).parent.mkdir(parents=True, exist_ok=True); Image.new("RGB", (32, 32), (120, 10, 10)).save(pp.dir / dest); renders.append(("t2i", prompt)); return dest

    async def fake_edit(app, pp, instruction, refs, seed, canvas, dest, progress=None):
        (pp.dir / dest).parent.mkdir(parents=True, exist_ok=True); Image.new("RGB", (32, 32), (10, 10, 120)).save(pp.dir / dest); renders.append(("edit", instruction, refs)); return dest

    async def fake_screen(app, pp, rel, description, prompt): return {"pass": True, "fix": "", "critical": 0, "minor": 0, "issues": [], "verdict": "pass", "checks": []}
    monkeypatch.setattr(imagegen, "render_t2i", fake_t2i); monkeypatch.setattr(imagegen, "render_edit", fake_edit); monkeypatch.setattr(imagegen, "screen_image", fake_screen)
    return A, p, renders


def test_initial_round_gives_distinct_ids_one_scene_and_clean_samples(env):
    A, p, renders = env
    rnd = run(styles.initial_round(A, p, 4))
    ids = [s["id"] for s in rnd["samples"]]
    assert ids == ["st1", "st2", "st3", "st4"] and len(set(ids)) == 4
    assert p.data["styles"]["scene"].startswith("A fox kneels")                         # ONE scene for every sample
    assert all(styles.sample_best_attempt(s)["file"] for s in rnd["samples"]) and all(s["status"] == "passed" for s in rnd["samples"])
    assert all("A fox kneels" in r[1] for r in renders)                                  # every sample depicts the same scene
    with pytest.raises(ValueError): run(styles.initial_round(A, p, 2))                   # 3 to 5 only


def test_choose_writes_look_bible_locks_look_and_advances(env):
    A, p, _ = env
    run(styles.initial_round(A, p, 3)); gates.approve_gate(p, "brief"); gates.skip_script(p)
    bible = run(styles.choose(A, p, "st2"))
    assert (p.dir / "look_bible.json").exists() and (p.dir / "assets/styles/approved.png").exists()
    assert bible["model"] == "m1" and bible["loras"][0]["name"] == "l.safetensors" and bible["prefix"] == "style1 prefix" and "lantern" in bible["palette"]
    assert p.data["look"]["locked"] and p.data["look"]["prefix"] == "style1 prefix" and p.data["stage"] == "references" and p.data["gates"]["style"]


def test_feedback_edit_route_uses_edit_model_on_chosen_image_and_keeps_stack(env):
    A, p, renders = env
    run(styles.initial_round(A, p, 3))
    rnd = run(styles.revise_round(A, p, "st1", "darker, less cartoonish", route="edit", n=3))
    assert rnd["kind"] == "revise" and rnd["route"] == "edit" and len(rnd["samples"]) == 3
    assert [r[0] for r in renders[-3:]] == ["edit"] * 3 and renders[-1][2] == [styles.sample_best_attempt(styles.find_sample(p, "st1"))["file"]]
    s = rnd["samples"][0]
    assert s["model"] == "m1" and s["loras"] == styles.find_sample(p, "st1")["loras"]    # same model + LoRAs
    assert s["prefix"] == "dark prefix" and s["feedback"] == ["darker, less cartoonish"]   # revised words are what later stages will use
    assert len({x["id"] for x in rnd["samples"]}) == 3 and not {x["id"] for x in rnd["samples"]} & {"st1", "st2", "st3"}


def test_feedback_regenerate_route_makes_new_images_from_revised_prompt(env):
    A, p, renders = env
    run(styles.initial_round(A, p, 3))
    rnd = run(styles.revise_round(A, p, "st2", "warmer", route="regenerate", n=3))
    assert [r[0] for r in renders[-3:]] == ["t2i"] * 3 and "dark prefix" in renders[-1][1]


def test_combine_and_regenerate_all_and_unlimited_rounds(env):
    A, p, _ = env
    run(styles.initial_round(A, p, 4))
    c = run(styles.combine_round(A, p, "palette from #2, lighting from #4", ["st2", "st4"], n=3))
    assert c["kind"] == "combine" and c["samples"][0]["lineage"] == ["st2", "st4"] and c["samples"][0]["model"] == "m1"
    r3 = run(styles.regenerate_all(A, p, "more painterly options", 5))
    assert len(r3["samples"]) == 5 and r3["note"] == "more painterly options" and len(p.data["styles"]["rounds"]) == 3     # no limit on rounds
    ids = [s["id"] for r in p.data["styles"]["rounds"] for s in r["samples"]]
    assert len(ids) == len(set(ids))



def _vision(A, present_by_file=None, elements=None):
    """Give the fake app eyes: `present_by_file(path_suffix, names) -> {name: bool}` answers 'is it in the picture', and the scene's elements are `elements`."""
    A.ollama.has_vision = lambda m: _true()
    seen = {"calls": []}

    async def call(prompt, images, schema):
        names = [l[2:] for l in prompt.splitlines() if l.startswith("- ")]
        seen["calls"].append(names)
        ans = (present_by_file or (lambda n: {}))(names)
        return {"items": [{"name": n, "present": ans.get(n, True)} for n in names]}
    A.critic._call = call
    inner = A.ollama.chat

    async def chat(model, msgs, **kw):
        props = (kw.get("fmt") or {}).get("properties", {})
        if "elements" in props:
            return {"content": json.dumps({"elements": elements if elements is not None else [{"name": "a fox", "kind": "character"}, {"name": "a lantern", "kind": "object"}]})}
        return await inner(model, msgs, **kw)
    A.ollama.chat = chat
    return seen


async def _true(): return True


def _with_upload(env, uses, name="trash_cereal_box.png", note="the product"):
    A, p, renders = env
    f = p.dir / "assets" / "img1_box.png"
    f.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (200, 200, 0)).save(f)
    p.data["assets"].append({"id": "img1", "name": name, "kind": "image", "role": "reference", "note": note, "path": "assets/img1_box.png"})
    inner = A.ollama.chat

    async def chat(model, msgs, **kw):
        if "uses" in (kw.get("fmt") or {}).get("properties", {}):
            return {"content": json.dumps({"uses": uses, "reason": "r"})}
        return await inner(model, msgs, **kw)
    A.ollama.chat = chat
    return A, p, renders


def test_a_sample_that_leaves_out_part_of_the_scene_fails_and_is_told_what_is_missing(env):
    A, p, renders = env
    n = {"k": 0}
    def present(names):
        n["k"] += 1
        return {"a lantern": n["k"] > 4}                      # the first render of each of the 4 samples has no lantern; the retries do
    _vision(A, present)
    rnd = run(styles.initial_round(A, p, 4))
    assert p.data["styles"]["scene_elements"] == [{"name": "a fox", "kind": "character"}, {"name": "a lantern", "kind": "object"}]
    for s in rnd["samples"]:
        first = s["attempts"][0]["review"]
        assert first["verdict"] == "fail" and first["failed_check"] == "scene_coverage" and first["issues"] == ["[scene] missing: a lantern"] and first["critical"] == 10
        assert s["status"] == "passed" and len(s["attempts"]) == 2 and "+fix" in s["prompt"]      # the fix went into the next prompt


def test_the_scene_check_never_fails_a_sample_when_it_cannot_look(env):
    A, p, renders = env                                        # the plain fake has no vision model
    rnd = run(styles.initial_round(A, p, 3))
    assert all(s["status"] == "passed" and len(s["attempts"]) == 1 for s in rnd["samples"])


def test_your_picture_replaces_the_stand_in_only_where_there_is_one_and_only_if_nothing_is_lost(env):
    A, p, renders = _with_upload(env, [{"id": "img1", "label": "the Trash Cereal box"}])
    def present(names):
        return {}                                              # everything asked about is in the picture
    seen = _vision(A, present)
    rnd = run(styles.initial_round(A, p, 3))
    assert p.data["styles"]["scene_refs"] == [{"id": "img1", "label": "the Trash Cereal box", "file": "assets/img1_box.png"}]
    edits = [r for r in renders if r[0] == "edit"]
    assert len(edits) == 3
    for kind, inst, refs in edits:
        assert refs[0].endswith("a1.png") and refs[1] == "assets/img1_box.png"
        assert "replace only the Trash Cereal box" in inst and "SAME position, size and angle" in inst and "do not cover" in inst
    for s in rnd["samples"]:
        a = s["attempts"][0]
        assert a["swapped"] == ["the Trash Cereal box"] and a["file"].endswith("a1_ref.png") and a["scene_file"].endswith("a1.png")
    assert any("the Trash Cereal box" in c for c in seen["calls"][:3])      # it asked about the stand-in while screening (no extra model load before the swap)


def test_no_stand_in_in_the_picture_means_no_swap_instead_of_pasting_the_product_over_the_scene(env):
    A, p, renders = _with_upload(env, [{"id": "img1", "label": "the Trash Cereal box"}])
    _vision(A, lambda names: {"the Trash Cereal box": False})
    rnd = run(styles.initial_round(A, p, 3))
    assert not [r for r in renders if r[0] == "edit"]
    a = rnd["samples"][0]["attempts"][0]
    assert a["file"].endswith("a1.png") and "not in the picture" in a["swap_skipped"] and not a.get("swapped")


def test_a_swap_that_loses_part_of_the_scene_is_thrown_away(env):
    A, p, renders = _with_upload(env, [{"id": "img1", "label": "the box"}])
    state = {"after_edit": False}
    def present(names):
        if names == ["the box"]:
            return {}
        return {"a fox": not any(r[0] == "edit" for r in renders)}       # once an edit exists, the fox is gone from what is looked at
    _vision(A, present)
    rnd = run(styles.initial_round(A, p, 3))
    a = rnd["samples"][0]["attempts"][0]
    assert a["file"].endswith("a1.png") and "the swap lost a fox" in a["swap_rejected"] and not a.get("swapped")


def test_pictures_of_things_not_in_the_scene_change_nothing(env):
    A, p, renders = _with_upload(env, [])
    rnd = run(styles.initial_round(A, p, 3))
    assert p.data["styles"]["scene_refs"] == [] and not [r for r in renders if r[0] == "edit"] and all(not s.get("refs") for s in rnd["samples"])


def test_a_scene_with_two_characters_or_three_things_is_marked_multi_subject():
    assert styles.multi_subject([{"name": "a raccoon", "kind": "character"}, {"name": "a boy", "kind": "character"}])
    assert styles.multi_subject([{"name": "a fox", "kind": "character"}, {"name": "a lantern", "kind": "object"}, {"name": "a door", "kind": "object"}])
    assert not styles.multi_subject([{"name": "a fox", "kind": "character"}, {"name": "a lantern", "kind": "object"}])


def test_style_samples_are_drawn_once_flaws_are_flagged_not_redrawn(env, monkeypatch):
    A, p, renders = env
    A.cfg.style_attempts = 2
    async def picky(app, pp, rel, description, prompt):
        return {"pass": False, "fix": "fix the bandana text", "critical": 1, "minor": 0, "issues": ["garbled text on the bandana"], "verdict": "fail", "checks": []}
    monkeypatch.setattr(imagegen, "screen_image", picky)
    phases = []
    class V:
        async def to_planner(s, w=""): phases.append("llm")
        async def to_comfy(s, **k): phases.append("comfy")
    A.vram = V()
    rnd = run(styles.initial_round(A, p, 4))
    assert [len(s["attempts"]) for s in rnd["samples"]] == [1, 1, 1, 1] and len([r for r in renders if r[0] == "t2i"]) == 4       # one drawing each, however picky the critic
    assert all(s["status"] == "needs_review" and s["attempts"][0]["review"]["issues"] == ["garbled text on the bandana"] for s in rnd["samples"])
    assert phases.count("comfy") == 1                                                                                           # the image model was loaded exactly once


def _takes_env(A, picks, missing=None, scene_elements=None):
    """Vision for the take comparison: `picks` = list of best-take numbers returned for each comparison, in order; `missing(call_no, n)` -> items missing in take n."""
    A.cfg.style_variants = 3
    A.ollama.has_vision = lambda m: _true()
    calls = {"pick": 0, "present": 0, "prompts": []}

    async def call(prompt, images, schema):
        props = schema.get("properties", {})
        if "pictures" in props:
            k = calls["pick"]; calls["pick"] += 1; calls["prompts"].append((prompt, len(images)))
            best = picks[k % len(picks)]
            return {"pictures": [{"n": n, "missing": (missing(k, n) if missing else []), "defects": ["garbled word"] if n == 1 else []} for n in range(1, len(images) + 1)], "best": best, "reason": f"take {best} is the cleanest"}
        calls["present"] += 1
        names = [l[2:] for l in prompt.splitlines() if l.startswith("- ")]
        return {"items": [{"name": n, "present": True} for n in names]}
    A.critic._call = call
    inner = A.ollama.chat

    async def chat(model, msgs, **kw):
        if "elements" in (kw.get("fmt") or {}).get("properties", {}):
            return {"content": json.dumps({"elements": scene_elements or [{"name": "a fox", "kind": "character"}, {"name": "a lantern", "kind": "object"}]})}
        return await inner(model, msgs, **kw)
    A.ollama.chat = chat
    return calls


def test_each_style_is_drawn_three_times_with_different_seeds_and_qwen_picks_the_best_take(env):
    A, p, renders = env
    seeds = []
    async def t2i(app, pp, entry, prompt, negative, loras, settings, seed, canvas, dest, progress=None):
        (pp.dir / dest).parent.mkdir(parents=True, exist_ok=True); Image.new("RGB", (32, 32), (120, 10, 10)).save(pp.dir / dest); renders.append(("t2i", prompt)); seeds.append(seed); return dest
    imagegen.render_t2i = t2i
    calls = _takes_env(A, picks=[3, 2, 1, 2])
    phases = []
    class V:
        async def to_planner(s, w=""): phases.append("llm")
        async def to_comfy(s, **k): phases.append("comfy")
    A.vram = V()
    rnd = run(styles.initial_round(A, p, 4))
    assert len([r for r in renders if r[0] == "t2i"]) == 12 and len(set(seeds)) == 12                                  # 4 styles x 3 takes, every seed different
    for s, best in zip(rnd["samples"], [3, 2, 1, 2]):
        assert len(s["attempts"]) == 3 and s["best"] == best - 1 and s["takes"] == 3 and s["pick_reason"] == f"take {best} is the cleanest" and s["status"] == "passed"
        assert len({a["prompt"] for a in s["attempts"]}) == 1                                                            # the same prompt every time
        assert s["attempts"][0]["compare"]["defects"] == ["garbled word"] and styles.sample_best_attempt(s) is s["attempts"][best - 1]
    assert phases.count("comfy") == 1 and calls["pick"] == 4 and all(n == 3 for _, n in calls["prompts"])               # one load of the image model; one comparison per style, three pictures each
    assert "a fox, a lantern" in calls["prompts"][0][0] and "must be clearly visible" in calls["prompts"][0][0]


def test_a_style_whose_best_take_still_misses_part_of_the_scene_gets_one_more_batch_and_is_compared_with_the_old_best(env):
    A, p, renders = env
    state = {"round": 0}
    calls = _takes_env(A, picks=[1])
    inner = A.critic._call
    async def call(prompt, images, schema):
        r = await inner(prompt, images, schema)
        if "items" in r:                                                   # the scene check of the winner: the lantern is missing the first time each style is checked
            state["round"] += 1
            for it in r["items"]:
                if it["name"] == "a lantern":
                    it["present"] = state["round"] > 4
        return r
    A.critic._call = call
    rnd = run(styles.initial_round(A, p, 4))
    for s in rnd["samples"]:
        assert len(s["attempts"]) == 6 and s["status"] == "passed" and "+fix" in s["prompt"]                         # 3 + 3 takes, the missing item went into the second batch's prompt
    assert calls["pick"] == 8
    assert all(n == 4 for _, n in calls["prompts"][4:])                                                           # second comparison: 3 new takes + the previous best


def test_without_vision_the_first_take_is_shown_and_nothing_breaks(env):
    A, p, renders = env
    A.cfg.style_variants = 3
    rnd = run(styles.initial_round(A, p, 3))
    for s in rnd["samples"]:
        assert len(s["attempts"]) == 3 and s["best"] == 0 and "first take" in s["pick_reason"] and s["status"] == "passed"


def test_variations_and_one_take_runs_still_draw_each_picture_once(env):
    A, p, renders = env
    A.cfg.style_variants = 1
    rnd = run(styles.initial_round(A, p, 3))
    assert [len(s["attempts"]) for s in rnd["samples"]] == [1, 1, 1] and not any(s.get("takes") for s in rnd["samples"])


ANALYSIS = {"name": "Gouache Storybook", "description": "Flat gouache shapes with visible paper grain. Warm, muted palette.", "medium": "painting", "category": "illustration", "rendering": "flat opaque gouache, no outlines, paper grain",
            "palette": "ochre, teal, cream", "lighting": "soft overcast", "composition": "centered, simple", "distinctive": ["paper grain", "no outlines", "matte colour"], "style_tags": ["gouache", "storybook"],
            "prefix": "flat gouache painting, matte opaque colour, visible paper grain", "suffix": ", muted ochre and teal palette, soft overcast light", "negative": "gloss, 3d render, outlines, photo"}


def _style_ref_env(env, name="mood.png"):
    A, p, renders = env
    f = p.dir / "assets" / "img2_mood.png"
    f.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (200, 170, 90)).save(f)
    p.data["assets"].append({"id": "img2", "name": name, "kind": "image", "role": "style", "note": "", "path": "assets/img2_mood.png", "created": "t"})
    inner = A.ollama.chat
    seen = {"analysis": 0, "propose": []}

    async def chat(model, msgs, **kw):
        props = (kw.get("fmt") or {}).get("properties", {})
        if "rendering" in props:
            seen["analysis"] += 1; seen["analysis_images"] = msgs[-1].get("images")
            return {"content": json.dumps(ANALYSIS)}
        if "styles" in props:
            seen["propose"].append(msgs[-1]["content"]); seen["propose_images"] = msgs[-1].get("images")
        return await inner(model, msgs, **kw)
    A.ollama.chat = chat
    return A, p, renders, seen


def test_a_style_reference_is_never_treated_as_an_item_to_put_in_the_scene(env):
    A, p, renders, _ = _style_ref_env(env)
    assert styles.user_images(p) == [] and [a["id"] for a in styles.style_refs(p)] == ["img2"]
    run(styles.decide_scene_refs(A, p, "A fox by a lantern"))
    assert p.data["styles"]["scene_refs"] == []


def test_a_reference_with_no_usable_recipe_gives_four_different_attempts_at_recreating_it_each_with_its_own_model(env):
    A, p, renders, seen = _style_ref_env(env)
    reg = A.router.registry()
    for i, (mid, base) in enumerate((("mA", "bA"), ("mB", "bB"), ("mC", "bC"), ("mD", "bA"))):
        reg["models"][mid] = {"id": mid, "kind": "t2i", "ready": True, "base": base, "workflows": {"t2i": "wf"}, "defaults": {}, "prompt_style": "natural_language_detailed", "strengths": {}}
    A.router.registry = lambda: reg
    A.router.filter_candidates = lambda r, attrs, vram: ([reg["models"][k] for k in ("mA", "mB", "mC", "mD")], [])
    A.router.rank = lambda cands, attrs, r: [{"id": e["id"]} for e in cands]
    forced = []
    inner = A.router.decide
    async def decide(p_, attrs, hint="", force_model=None, persist=False):
        forced.append(force_model)
        d = await inner(p_, attrs, hint, None, persist)
        return {**d, "model": force_model or d["model"]}
    A.router.decide = decide
    rnd = run(styles.initial_round(A, p, 4))
    assert seen["analysis"] == 1 and seen["analysis_images"] and p.data["styles"]["reference_analysis"]["name"] == "Gouache Storybook" and p.data["styles"]["mode"] == "attempts"
    assert "RECREATE its look" in seen["propose"][0] and "DIFFERENT attempts" in seen["propose"][0] and seen["propose_images"]
    assert len(rnd["samples"]) == 4 and all(s["from_reference"] and s["category"] == "illustration" and s["medium"] == "painting" for s in rnd["samples"])   # all stay in the reference's own family
    assert forced == ["mA", "mB", "mC", "mD"][:2] + ["mC", "mD"] or forced[:3] == ["mA", "mB", "mC"]                                                     # a different base each first
    assert [s["model"] for s in rnd["samples"]][:3] == ["mA", "mB", "mC"]
    run(styles.analyze_style_reference(A, p))                                  # the same picture: not studied again
    assert seen["analysis"] == 1
    p.data["assets"][-1]["created"] = "changed"
    run(styles.analyze_style_reference(A, p))
    assert seen["analysis"] == 2                                               # a different picture: studied again


def test_asking_for_other_styles_ignores_the_reference_and_gives_clearly_different_ones(env):
    A, p, renders, seen = _style_ref_env(env)
    rnd = run(styles.initial_round(A, p, 4, free=True))
    assert p.data["styles"]["mode"] == "none" and not any(s.get("from_reference") for s in rnd["samples"]) and "CLEARLY DIFFERENT" in seen["propose"][0] and "STYLE REFERENCE" not in seen["propose"][0]


def test_without_a_reference_nothing_changes_and_removing_it_forgets_the_analysis(env):
    A, p, renders, seen = _style_ref_env(env)
    run(styles.analyze_style_reference(A, p))
    p.data["assets"][-1]["role"] = "reference"                                 # no longer a style reference
    assert run(styles.analyze_style_reference(A, p)) is None and "reference_analysis" not in p.data["styles"]
    p.data["assets"].clear()
    rnd = run(styles.initial_round(A, p, 3))
    assert not any(s.get("from_reference") for s in rnd["samples"]) and "STYLE REFERENCE" not in seen["propose"][-1]


def test_the_takes_are_compared_against_the_reference_and_each_gets_a_match_score(env):
    A, p, renders, seen = _style_ref_env(env)
    A.cfg.style_variants = 3
    A.ollama.has_vision = lambda m: _true()
    got = {}
    async def call(prompt, images, schema):
        props = schema.get("properties", {})
        if "pictures" in props:
            got["images"], got["prompt"] = len(images), prompt
            n = len(images) - 1
            return {"pictures": [{"n": i, "missing": [], "defects": [], "style_match": 5 + i} for i in range(1, n + 1)], "best": 3, "reason": "closest to the reference"}
        names = [l[2:] for l in prompt.splitlines() if l.startswith("- ")]
        return {"items": [{"name": n, "present": True} for n in names]}
    A.critic._call = call
    rnd = run(styles.initial_round(A, p, 3))
    s = rnd["samples"][0]
    assert got["images"] == 4 and "FIRST 1 image(s) are the user's STYLE REFERENCE" in got["prompt"] and "closest to the style reference" in got["prompt"]      # the reference + the 3 takes
    assert s["best"] == 2 and [a["compare"]["style_match"] for a in s["attempts"]] == [6, 7, 8]


def test_the_asset_endpoint_switches_a_picture_between_item_and_style_reference(tmp_path):
    import os
    from fastapi.testclient import TestClient
    from orchestrator import server
    os.environ["ORCH_PROJECTS"] = str(tmp_path)
    api = server.create_app(); api.state.orch.store.root = Path(tmp_path)
    c = TestClient(api)
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    png = tmp_path / "a.png"; Image.new("RGB", (16, 16)).save(png)
    a = c.post(f"/api/projects/{pid}/assets", files={"file": ("a.png", png.read_bytes(), "image/png")}, data={"role": "style"}).json()
    assert a["role"] == "style"
    b = c.post(f"/api/projects/{pid}/assets", files={"file": ("b.png", png.read_bytes(), "image/png")}, data={"role": "whatever"}).json()
    assert b["role"] == "reference"                                             # unknown roles become a normal item picture
    assert c.patch(f"/api/projects/{pid}/assets/{b['id']}", json={"role": "bogus"}).status_code == 400
    A = api.state.orch
    A.store.get(pid).data["entities"] = [{"id": "e1", "name": "Box", "user_asset": b["id"], "entity_type": "prop", "stages": {}}]
    r = c.patch(f"/api/projects/{pid}/assets/{b['id']}", json={"role": "style"})
    assert r.status_code == 409 and "Box uses this picture" in r.json()["detail"]                 # a picture that IS an item's reference image cannot become a style reference
    A.store.get(pid).data["entities"] = []
    assert c.patch(f"/api/projects/{pid}/assets/{b['id']}", json={"role": "style"}).json()["role"] == "style"
    assert c.patch(f"/api/projects/{pid}/assets/{b['id']}", json={"role": "reference"}).json()["role"] == "reference"


def _recipe_png(p, graph_model="m1", loras=None):
    """The style reference picture carries a ComfyUI recipe."""
    import json as _j
    from PIL.PngImagePlugin import PngInfo
    g = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": f"{graph_model}.safetensors"}},
         "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "flat gouache painting, matte colour, paper grain, a girl with a kite"}},
         "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "gloss, 3d"}},
         "4": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 31, "cfg": 5.5, "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0, "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["5", 0]}},
         "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 576, "batch_size": 1}}}
    for i, (n, s) in enumerate(loras or [], 6):
        g[str(i)] = {"class_type": "LoraLoader", "inputs": {"lora_name": f"{n}.safetensors", "strength_model": s, "strength_clip": s, "model": ["1", 0]}}
    pi = PngInfo(); pi.add_text("prompt", _j.dumps(g))
    Image.new("RGB", (64, 64), (200, 170, 90)).save(p.dir / "assets" / "img2_mood.png", pnginfo=pi)


def test_a_readable_recipe_with_an_installed_model_gives_ONE_sample_drawn_with_that_workflow(env, monkeypatch):
    A, p, renders, seen = _style_ref_env(env)
    _recipe_png(p, "m1", [("gouache_lora", 0.65)])
    reg = A.router.registry()
    reg["models"]["gouache_lora"] = {"id": "gouache_lora", "kind": "lora", "base": "b", "path": "loras/gouache_lora.safetensors"}
    reg["models"]["m1"].update(kind="t2i", ready=True, path="checkpoints/m1.safetensors")
    A.router.registry = lambda: reg
    decided = []
    inner_decide = A.router.decide
    async def decide(p_, attrs, hint="", force_model=None, persist=False):
        d = await inner_decide(p_, attrs, hint, force_model, persist)
        decided.append((force_model, d)); return d
    A.router.decide = decide
    prompts = []
    inner = A.ollama.chat
    async def chat(model, msgs, **kw):
        if "rendering" in (kw.get("fmt") or {}).get("properties", {}):
            prompts.append(msgs[-1]["content"])
        return await inner(model, msgs, **kw)
    A.ollama.chat = chat
    rnd = run(styles.initial_round(A, p, 4))
    assert "flat gouache painting, matte colour, paper grain" in prompts[0] and "model: m1" in prompts[0] and "gouache_lora (0.65)" in prompts[0] and "STYLE words" in prompts[0]
    src = p.data["styles"]["reference_analysis"]["source"]
    assert src["model"] == "m1" and src["matched"]["model_id"] == "m1" and [l["id"] for l in src["matched"]["loras"]] == ["gouache_lora"] and "steps 31" in src["recipe"]
    assert p.data["styles"]["mode"] == "recipe" and len(rnd["samples"]) == 1 and [f for f, _ in decided] == ["m1"]            # ONE sample, pinned to the reference's own model
    assert not seen["propose"]                                                                                                 # no styles were proposed at all
    first = rnd["samples"][0]
    assert first["from_reference"] and first["prefix"] == ANALYSIS["prefix"] and first["name"] == "Gouache Storybook"
    assert first["loras"] == [{"name": "gouache_lora.safetensors", "id": "gouache_lora", "strength": 0.65}]
    assert first["settings"]["steps"] == 31 and first["settings"]["cfg"] == 5.5 and first["settings"]["sampler"] == "dpmpp_2m" and first["settings"]["scheduler"] == "karras"
    assert first["decision"]["from_reference_recipe"]


def test_a_note_on_the_recipe_sample_changes_its_words_but_keeps_its_model(env):
    A, p, renders, seen = _style_ref_env(env)
    _recipe_png(p, "m1", [])
    reg = A.router.registry(); reg["models"]["m1"].update(kind="t2i", ready=True, path="checkpoints/m1.safetensors"); A.router.registry = lambda: reg
    rnd = run(styles.initial_round(A, p, 4, note="make it warmer"))
    s = rnd["samples"][0]
    assert len(rnd["samples"]) == 1 and s["model"] == "m1" and s["prefix"] == "dark prefix" and s["from_reference"]            # the fake feedback model answers "dark prefix"


def test_a_recipe_naming_a_model_that_is_not_installed_is_still_used_for_the_words_but_pins_nothing(env):
    A, p, renders, seen = _style_ref_env(env)
    _recipe_png(p, "someone_elses_model")
    rnd = run(styles.initial_round(A, p, 3))
    src = p.data["styles"]["reference_analysis"]["source"]
    assert src["matched"]["model_id"] is None and src["matched"]["missing"] == ["someone_elses_model"]
    assert rnd["samples"][0]["from_reference"] and not rnd["samples"][0]["decision"].get("from_reference_recipe")


def test_qwen_sees_how_uploaded_pictures_were_made_in_the_chat_context(env):
    from orchestrator import planner
    A, p, renders, seen = _style_ref_env(env)
    _recipe_png(p, "m1", [("gouache_lora", 0.65)])
    txt = planner.describe_assets(p)
    assert "STYLE REFERENCE" in txt and "how this picture was made (read from the file): made with ComfyUI; model: m1; LoRAs: gouache_lora (0.65)" in txt and "flat gouache painting" in txt
    assert p.data["assets"][-1]["meta"]["model"] == "m1"                                     # read once and kept on the asset


def test_saying_a_picture_is_the_style_reference_in_a_message_tags_it(tmp_path):
    import os
    from fastapi.testclient import TestClient
    from orchestrator import server
    os.environ["ORCH_PROJECTS"] = str(tmp_path)
    api = server.create_app(); api.state.orch.store.root = Path(tmp_path)
    A = api.state.orch
    c = TestClient(api)
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    png = tmp_path / "a.png"; Image.new("RGB", (16, 16)).save(png)
    a = c.post(f"/api/projects/{pid}/assets", files={"file": ("a.png", png.read_bytes(), "image/png")}).json()
    b = c.post(f"/api/projects/{pid}/assets", files={"file": ("b.png", png.read_bytes(), "image/png")}).json()
    assert a["role"] == "reference"
    A.busy = "job:x"                                                             # queued path (no model needed): the tagging happens before anything else
    assert c.post(f"/api/projects/{pid}/chat", json={"text": "Here is the style reference for the look of the film.", "assets": [a["id"]]}).json()["queued"]
    got = {x["id"]: x["role"] for x in c.get(f"/api/projects/{pid}").json()["assets"]}
    assert got == {a["id"]: "style", b["id"]: "reference"}
    assert any("Marked img1 as a style reference" in m.get("content", "") for m in c.get(f"/api/projects/{pid}").json()["messages"])
    c.post(f"/api/projects/{pid}/chat", json={"text": "And this is the cereal box.", "assets": [b["id"]]})
    assert {x["id"]: x["role"] for x in c.get(f"/api/projects/{pid}").json()["assets"]}[b["id"]] == "reference"          # no style phrase: unchanged
    assert styles.says_style_reference("make it look like this") and styles.says_style_reference("use this as a style reference") and styles.says_style_reference("in the same style as the picture")
    assert not styles.says_style_reference("a bowl of cereal") and not styles.says_style_reference("the style of the 90s is fine")


def test_the_planner_tool_tags_a_picture_and_the_planner_is_allowed_it_from_the_intake_on():
    from orchestrator.planner import Planner, TOOLS
    A, p = Fake(None), None
    st = Store(tempfile.mkdtemp()); p = st.create("t")
    p.data["assets"].append({"id": "img1", "name": "x.png", "kind": "image", "role": "reference", "path": "assets/x.png", "meta": None})
    pl = Planner.__new__(Planner)
    pl.app = A
    names = {t["function"]["name"] for t in TOOLS}
    assert "set_asset_role" in names
    p.data["workflow"] = "gated"
    for stage in ("intake", "script", "voices", "style"):
        p.data["stage"] = stage
        assert "set_asset_role" in {t["function"]["name"] for t in Planner.tools_for(p)}
    msg, info = pl.run_tool(p, "set_asset_role", {"asset_id": "img1", "role": "style"})
    assert "STYLE REFERENCE" in msg and p.data["assets"][0]["role"] == "style" and info == {"asset": "img1", "role": "style"}
    assert pl.run_tool(p, "set_asset_role", {"asset_id": "img9", "role": "style"})[0].startswith("error: no uploaded picture")
    assert pl.run_tool(p, "set_asset_role", {"asset_id": "img1", "role": "bogus"})[0].startswith("error: role must be")
    msg, _ = pl.run_tool(p, "set_asset_role", {"asset_id": "img1", "role": "reference"})
    assert "appears in the film" in msg and p.data["assets"][0]["role"] == "reference"


def test_the_scene_item_that_the_users_picture_replaces_is_not_checked_by_the_stand_ins_description(env):
    # the scene's item is "a box of Schmellog's Trash Cereal"; the user's real box says only TRASH. After the swap it must be checked as the user's own box.
    A, p, renders = _with_upload(env, [{"id": "img1", "label": "Trash Cereal Box"}])
    asked = []
    def present(names):
        asked.append(list(names))
        return {}
    _vision(A, present, elements=[{"name": "a fox", "kind": "character"}, {"name": "a box of 'Schmellog's' Trash Cereal", "kind": "object"}])
    rnd = run(styles.initial_round(A, p, 3))
    a = rnd["samples"][0]["attempts"][0]
    assert a["swapped"] == ["Trash Cereal Box"] and a["file"].endswith("_ref.png") and not a.get("swap_rejected")
    after = asked[-3:]                                                                              # the last looks, one per sample, are the post-swap checks
    assert all(sorted(q) == ["Trash Cereal Box", "a fox"] for q in after)                           # the fox and the user's own box; the stand-in's description is not asked about
    assert styles.stands_in_for("box of 'Schmellog's' Trash Cereal", [{"label": "Trash Cereal Box"}]) and styles.stands_in_for("a cereal box", [{"label": "Trash Cereal Box"}])
    assert not styles.stands_in_for("CGI raccoon", [{"label": "Trash Cereal Box"}]) and not styles.stands_in_for("shattered window", [{"label": "Trash Cereal Box"}])


def test_a_swap_that_really_loses_the_scene_is_still_rejected_but_can_be_looked_at(env):
    A, p, renders = _with_upload(env, [{"id": "img1", "label": "Trash Cereal Box"}])
    def present(names):
        return {"a fox": not any(r[0] == "edit" for r in renders)} if "Trash Cereal Box" in names else {}
    _vision(A, present, elements=[{"name": "a fox", "kind": "character"}, {"name": "a cereal box", "kind": "object"}])
    rnd = run(styles.initial_round(A, p, 3))
    a = rnd["samples"][0]["attempts"][0]
    assert "the swap lost a fox" in a["swap_rejected"] and a["file"].endswith("a1.png") and a["swap_candidate"].endswith("a1_ref.png")


# ---------------------------------------------------------------- the style the user NAMES in the chat is the one that is chosen
def _named_project(msgs):
    import tempfile
    from orchestrator.store import Store
    p = Store(tempfile.mkdtemp()).create("t")
    samples = [{"id": f"st{i}", "name": n, "description": "d", "attempts": [{"file": f"a{i}.png"}], "best": 0} for i, n in enumerate(["Clinical Grain", "Soft Watercolor", "Neon Noir"], 1)]
    p.data["styles"] = {"scene": "", "rounds": [{"id": "r1", "t": 100.0, "samples": samples}], "chosen": None}
    p.data["messages"] = [{"role": "user", "content": m, "t": 200.0 + i} for i, m in enumerate(msgs)]
    return p


def test_a_style_named_in_the_chat_is_found_by_name_number_or_ordinal():
    from orchestrator import styles as S
    assert S.stated_preference(_named_project(["I like the Soft Watercolor style"]))["sample_id"] == "st2"
    assert S.stated_preference(_named_project(["let's go with style 3"]))["sample_id"] == "st3"
    assert S.stated_preference(_named_project(["the first one please"]))["sample_id"] == "st1"
    assert S.stated_preference(_named_project(["I like neon noir", "actually clinical grain is better"]))["sample_id"] == "st1"      # the newest word wins


def test_it_does_not_guess_when_the_user_said_not_or_named_two():
    from orchestrator import styles as S
    assert S.stated_preference(_named_project(["I don't like Neon Noir"])) is None
    assert S.stated_preference(_named_project(["Neon Noir or Soft Watercolor?"])) is None
    assert S.stated_preference(_named_project(["make it darker"])) is None


def test_the_timer_picks_what_the_user_asked_for_not_qwens_favourite():
    import asyncio
    from orchestrator import autopick
    p = _named_project(["I like the Soft Watercolor style"])
    chosen, notes = [], []

    class App:
        def log(self, *a, **k):
            pass
    async def fake_choose(app, p_, sid, attempt=None):
        chosen.append(sid)
    async def boom(*a, **k):
        raise AssertionError("Qwen must not be asked when the user already said")
    from orchestrator import styles as S, autogate
    orig = (S.choose, autogate.note, __import__("orchestrator.writing", fromlist=["x"]).ask_qwen)
    import orchestrator.writing as W
    S.choose, autogate.note, W.ask_qwen = fake_choose, lambda app, p_, t, for_model=True: notes.append(t), boom
    try:
        asyncio.run(autopick.pick_style(App(), p, lambda *a: None))
    finally:
        S.choose, autogate.note, W.ask_qwen = orig
    assert chosen == ["st2"] and "Soft Watercolor" in notes[0] and "you said" in notes[0]


def test_the_choose_style_tool_records_the_choice_and_queues_the_pick():
    from orchestrator.planner import Planner
    p = _named_project([])
    p.data["stage"] = "style"
    queued = []
    pl = Planner.__new__(Planner)
    pl.app = type("A", (), {"jobq": type("J", (), {"enqueue": lambda s, pid, kind, prm=None: queued.append(kind)})()})()
    txt, ev = pl.run_tool(p, "choose_style", {"sample_id": "st3"})
    assert ev == {"style": "st3"} and queued == ["style_auto"] and p.data["styles"]["preferred"]["sample_id"] == "st3"
    assert pl.run_tool(p, "choose_style", {"sample_id": "nope"})[0].startswith("error: no style sample")
    p.data["workflow"] = "gated"
    assert "st1 = Clinical Grain" in Planner._style_list(p) and "choose_style" in [t["function"]["name"] for t in Planner.tools_for(p)]


def test_fill_words_builds_prefix_from_tags_when_blank():
    sp = styles.fill_words({"name": "x", "description": "d", "style_tags": ["oil painting", "impasto", "warm light"], "prefix": " ", "suffix": ""})
    assert sp["prefix"].startswith("oil painting") and sp["words_from_tags"]
    kept = {"prefix": "a", "suffix": "", "style_tags": ["t"]}
    assert styles.fill_words(kept)["prefix"] == "a"


def test_too_similar_flags_same_words_only():
    a = {"prefix": "oil painting, visible brushstrokes", "suffix": "canvas texture"}
    assert styles.too_similar(a, {"prefix": "Oil painting, visible brushstrokes", "suffix": "canvas texture"})
    assert not styles.too_similar(a, {"prefix": "cel shaded anime, bold outlines", "suffix": "flat colour"})
