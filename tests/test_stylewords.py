"""The approved look's style words must describe HOW things look, never WHAT the sample scene showed (no models)."""
import asyncio, json, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from orchestrator import styles, gates
from orchestrator.store import Store


def run(c): return asyncio.new_event_loop().run_until_complete(c)


PREFIX = ("first-person POV, dark fantasy forest, cliff edge, bioluminescent moss, rolling fog, glowing deer eyes in shadows, moonlit teal and silver palette, stylized 3d render, "
          "smooth surfaces, soft lighting, ethereal, mysterious, cinematic, no human faces, no bright saturated colors, no fast editing, no modern technology, no gore")


def test_no_x_phrases_move_out_of_the_positive_prompt_where_models_would_draw_them():
    pre, suf, neg = styles.move_negations(PREFIX, "darker, ethereal, no text, avoid blur", "photorealistic, sketch")
    assert "no gore" not in pre and "no human faces" not in pre and "stylized 3d render" in pre and "dark fantasy forest" in pre        # code only moves negations; content is the model's call (and "ethereal" was already in the prefix: no duplicate)
    assert neg == "photorealistic, sketch, human faces, bright saturated colors, fast editing, modern technology, gore, text, blur" and suf == ["darker"]
    assert styles.move_negations("a, a, b", "b", "")[:2] == (["a", "b"], [])                                                          # duplicates collapse


class FakeApp:
    def __init__(self, clean=None):
        self.cfg = type("C", (), {"planner_model": "q", "planner_ctx": 2048, "planner_keep_alive": "1m"})()
        self.logs, self.clean, self.asked = [], clean, []
        outer = self
        class O:
            async def chat(s, model, msgs, **kw):
                outer.asked.append(msgs[-1]["content"])
                if outer.clean is None:
                    raise RuntimeError("model down")
                return {"content": json.dumps(outer.clean)}
        self.ollama = O()
    def log(self, m, level="info"): self.logs.append(m)


def look_project():
    p = Store(tempfile.mkdtemp()).create("deer")
    gates.init_workflow(p)
    p.data["look_bible"] = {"name": "Stylized 3D Storybook", "description": "dark fantasy storybook", "prefix": PREFIX, "suffix": "darker, ethereal, immersive", "negative": "photorealistic, text",
                            "scene": "a cliff edge in a dark fantasy forest where a pair of glowing deer eyes watches from the shadows"}
    p.data["look"] = {"prefix": PREFIX, "suffix": "darker, ethereal, immersive", "negative": "photorealistic, text", "from_look_bible": True}
    p.data["entities"] = [{"id": "e4", "entity_type": "location", "name": "The Deep"}]
    return p


GOOD = {"prefix": ["first-person POV", "dark fantasy", "moonlit teal and silver palette", "stylized 3d render", "smooth surfaces", "soft lighting", "ethereal", "mysterious", "cinematic"],
        "suffix": ["darker", "ethereal", "immersive"], "removed": ["cliff edge", "bioluminescent moss", "rolling fog", "glowing deer eyes in shadows", "forest"]}


def test_the_style_words_are_cleaned_once_and_the_originals_are_kept():
    p = look_project()
    app = FakeApp(GOOD)
    r = run(styles.clean_look(app, p))
    lb = p.data["look_bible"]
    assert r["changed"] and "deer" not in lb["prefix"] and "forest" not in lb["prefix"] and "stylized 3d render" in lb["prefix"] and "dark fantasy" in lb["prefix"]
    assert "gore" in lb["negative"] and "human faces" in lb["negative"] and "no gore" not in lb["prefix"]
    assert lb["prefix_raw"] == PREFIX and lb["scene_free"] and p.data["look"]["prefix"] == lb["prefix"] and "deer" not in p.data["plan"]["style"]                 # everything that reads the look is in step
    assert "The Deep" in app.asked[0] and "glowing deer eyes" in app.asked[0]                                                                              # the model is told the OTHER places the style must work for
    assert json.loads((p.dir / "look_bible.json").read_text())["prefix"] == lb["prefix"]
    n = len(app.asked)
    assert run(styles.clean_look(app, p))["changed"] is False and len(app.asked) == n                                                                      # done once per look


def test_if_the_model_is_down_only_the_negations_move_and_it_is_retried_next_time():
    p = look_project()
    app = FakeApp(None)
    run(styles.clean_look(app, p))
    lb = p.data["look_bible"]
    assert "no gore" not in lb["prefix"] and "gore" in lb["negative"] and "deer eyes" in lb["prefix"] and lb["scene_free"] is False and app.logs
    app.clean = GOOD
    run(styles.clean_look(app, p))
    assert p.data["look_bible"]["scene_free"] and "deer" not in p.data["look_bible"]["prefix"]


def test_a_model_answer_that_empties_the_style_is_ignored():
    p = look_project()
    run(styles.clean_look(FakeApp({"prefix": [], "suffix": [], "removed": ["everything"]}), p))
    assert "stylized 3d render" in p.data["look_bible"]["prefix"]                                                  # never leave a look with no style words at all


def test_the_user_can_edit_or_restore_the_style_words():
    p = look_project()
    run(styles.clean_look(FakeApp(GOOD), p))
    out = styles.set_words(p, prefix="watercolor, soft edges", negative="text")
    assert out["prefix"] == "watercolor, soft edges" and p.data["look"]["prefix"] == "watercolor, soft edges" and p.data["look_bible"]["scene_free"]
    assert styles.set_words(p, restore=True)["prefix"] == PREFIX                                                  # the original, deer and all, if they want it back
    assert run(styles.clean_look(FakeApp(GOOD), p))["changed"] is False                                           # and it is NOT cleaned again behind their back
