"""Model ranking: a model is judged against the average of the measured models, not against the untested ones' default scores."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
from orchestrator.router import Router


def model(mid, prior, style="natural_language_detailed", measured=None, weak=None):
    return {"id": mid, "strengths": {"cinematic": prior}, "prompt_style": style, "measured": {"cinematic": measured} if measured else {}, "weak_spots": weak or {}, "speed_prior": 0.5, "loras": []}


def rank(models, **attrs):
    reg = {"models": {m["id"]: m for m in models}}
    return [x["id"] for x in Router.__new__(Router).rank(models, {"category": "cinematic", "style_tags": [], "priority": "quality", **attrs}, reg)], reg


def test_a_much_used_good_model_is_not_ranked_below_one_that_was_never_tried():
    # the critic is strict: every model passes only a few percent of its attempts. The strong model has been used a lot; the weak checkpoint never.
    strong = model("flux2", 0.95, measured={"n": 80, "pass": 6})
    other = model("qwen", 0.75, measured={"n": 40, "pass": 3})
    untried = model("old_sdxl", 0.65, style="tags_with_negative")
    order, reg = rank([untried, other, strong])
    assert order[0] == "flux2" and order.index("qwen") < order.index("old_sdxl")
    base = Router.category_baseline(reg, "cinematic")
    assert abs(base - 9 / 120) < 1e-9
    q, src = Router._measured_quality(strong, "cinematic", 0.95, base)
    assert 0.9 <= q <= 1.0 and "vs 8% average" in src                       # at the average pass rate it keeps its prior, instead of dropping to 6/80


def test_better_or_worse_than_average_moves_the_score_within_bounds():
    base = 0.10
    good = Router._measured_quality(model("a", 0.7, measured={"n": 50, "pass": 20}), "cinematic", 0.7, base)[0]
    bad = Router._measured_quality(model("b", 0.7, measured={"n": 50, "pass": 0}), "cinematic", 0.7, base)[0]
    few = Router._measured_quality(model("c", 0.7, measured={"n": 2, "pass": 0}), "cinematic", 0.7, base)[0]
    assert good == 0.7 * 1.2 and bad == 0.7 * 0.6 and 0.55 < few < 0.7       # two failures move it only a little
    assert Router._measured_quality(model("d", 0.7), "cinematic", 0.7, base) == (0.7, "prior")
    assert Router._measured_quality(model("e", 0.7, measured={"n": 3, "pass": 0}), "cinematic", 0.7, None)[0] == 0.7     # no average known yet: the prior stands
    assert Router.category_baseline({"models": {"x": model("x", 0.5, measured={"n": 3, "pass": 1})}}, "cinematic") is None


def test_tag_prompt_models_are_marked_down_for_scenes_with_several_subjects():
    sdxl = model("sdxl", 0.80, style="tags_with_negative")
    nat = model("natural", 0.70)
    assert rank([sdxl, nat])[0][0] == "sdxl"
    assert rank([sdxl, nat], multi_subject=True)[0][0] == "natural"


def test_a_defect_counts_as_a_weak_spot_only_when_it_keeps_coming_back_for_that_model():
    busy = model("busy", 0.8, measured={"n": 100, "pass": 8}, weak={"cinematic:hands": 5, "cinematic:text": 4, "cinematic:tails": 3})        # 3-5 of 100 runs: noise from heavy use
    flaky = model("flaky", 0.8, measured={"n": 10, "pass": 1}, weak={"cinematic:hands": 5, "cinematic:text": 4, "cinematic:tails": 3})       # 30-50% of its runs
    r = Router.__new__(Router)
    reg = {"models": {"busy": busy, "flaky": flaky}}
    got = {x["id"]: x["penalty"] for x in r.rank([busy, flaky], {"category": "cinematic", "style_tags": [], "priority": "quality"}, reg)}
    assert got == {"busy": 0.0, "flaky": 0.09}
