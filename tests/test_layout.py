"""Layout placement math and the non-cumulative retry prompt (no GPU)."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
from orchestrator import layout
from orchestrator.store import working_prompt, new_shot
from PIL import Image


def sub(rel, **kw):
    return {"entity_id": "e1", "anchor": "glass double doors", "relation": rel, "cx": 0.4, "feet_y": 0.85, "height": 0.3, **kw}


def test_at_snaps_to_feature_centre_and_base():
    s = layout.snap_subject(sub("at"), [300, 100, 700, 800])      # a door centred at x=0.5 whose base is at y=0.8
    assert abs(s["cx"] - 0.5) < 1e-6 and abs(s["feet_y"] - 0.82) < 1e-6
    assert s["snapped_to"]["anchor"] == "glass double doors"


def test_beside_stays_clear_and_on_top_uses_top_edge():
    left = layout.snap_subject(sub("beside_left"), [400, 100, 600, 800], fallback_w=0.1)
    right = layout.snap_subject(sub("beside_right"), [400, 100, 600, 800], fallback_w=0.1)
    assert left["cx"] < 0.4 and right["cx"] > 0.6
    top = layout.snap_subject(sub("on_top_of"), [100, 500, 400, 700])
    assert abs(top["feet_y"] - 0.5) < 1e-6


def test_free_or_unmeasured_keeps_the_planners_numbers():
    assert layout.snap_subject(sub("free"), [0, 0, 1000, 1000]) == sub("free")
    assert layout.snap_subject(sub("at"), None) == sub("at")
    far = layout.snap_subject(sub("beside_right"), [950, 100, 1000, 800], fallback_w=0.3)
    assert far["cx"] <= 0.95                                        # clamped inside the frame


def test_layout_image_draws_one_blob_per_subject(tmp_path):
    depth = tmp_path / "d.png"
    Image.new("L", (64, 36), 100).save(depth)
    out = layout.make_layout(depth, [sub("free", cx=0.25), sub("free", cx=0.75)], {"e1": "character"}, tmp_path / "l.png", (640, 360))
    im = Image.open(out).convert("L")
    assert im.getpixel((160, 300)) > im.getpixel((320, 300))       # nearer (lighter) at the subject's spot than between the two
    assert im.getpixel((480, 300)) > im.getpixel((320, 300))


def test_working_prompt_never_touches_the_storyboard_text():
    s = new_shot(1, keyframe_prompt="the raccoon at the door")
    assert working_prompt(s) == "the raccoon at the door"
    s["stages"]["keyframe"]["working_prompt"] = "the raccoon at the door, exactly one tail"
    assert working_prompt(s) == "the raccoon at the door, exactly one tail" and s["keyframe_prompt"] == "the raccoon at the door"


def test_placement_errors_match_left_to_right_and_flag_distance():
    subs = [{"entity_id": "e1", "cx": 0.3, "feet_y": 0.8}, {"entity_id": "e1", "cx": 0.7, "feet_y": 0.8}]
    ok = layout.placement_errors([[620, 500, 780, 800], [220, 500, 380, 800]], subs)       # given out of order: 0.30 and 0.70 centres, base 0.80
    assert [e["ok"] for e in ok] == [True, True]
    off = layout.placement_errors([[620, 500, 780, 800], [100, 500, 200, 800]], subs)      # the left one landed at x=0.15 instead of 0.30
    assert [e["ok"] for e in off] == [False, True] and off[0]["dx"] < -0.1
