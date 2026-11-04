"""Review-stage state operations (no GPU)."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import pytest
from orchestrator import gates, review
from test_gates import mk, settle_all


def reviewed():
    p = settle_all(mk())
    p.data["stage"] = "review"
    for g in ("brief", "style", "references", "keyframes"):
        p.data["gates"][g] = "t"
    return p


def test_trim_reorder_delete_regenerate_nothing():
    p = reviewed()
    review.trim(p, "s01", 0.5, 3.0)
    assert p.shot("s01")["trim"] == [0.5, 3.0]
    review.reorder(p, ["s03", "s01", "s02"])
    assert [s["id"] for s in p.data["shots"]] == ["s03", "s01", "s02"]
    review.delete(p, "s02")
    assert [s["order"] for s in p.data["shots"]] == [1, 2]
    assert not p.data.get("stale") and p.data["stage"] == "review"
    with pytest.raises(ValueError):
        review.trim(p, "s01", 3, 1)
    with pytest.raises(ValueError):
        review.reorder(p, ["s01"])


def test_insert_only_new_shot_reopens_keyframes():
    p = reviewed()
    s = review.insert(p, "s01", "a new shot", "pan left")
    assert [x["id"] for x in p.data["shots"]] == ["s01", s["id"], "s02", "s03"] and p.data["stage"] == "keyframes"
    assert p.shot("s02")["stages"]["keyframe"]["status"] == "done"


def test_revert_and_approve_needs_review():
    p = reviewed()
    st = p.shot("s01")["stages"]["video"]
    st["attempts"].append({"n": 2, "file": "x/v2.mp4", "prompt": "p", "seed": 2, "stale": True})
    st["selected"] = 1
    st["unresolved"] = True
    review.approve(p, "s01")
    assert st["unresolved"] is False and st["attempts"][1]["human"]["decision"] == "approve"
    review.revert(p, "s01", "video", 1)
    assert st["selected"] == 0
    with pytest.raises(KeyError):
        review.revert(p, "s01", "video", 9)


def test_change_apply_after_confirm_marks_only_that_shot():
    p = reviewed()
    prop = {"action": "regenerate_clip", "text": "slower", "motion_prompt": "slow pan", "change": {"type": "regenerate_clip", "shot_id": "s02"}}
    review.apply_proposal(p, "s02", prop)
    assert p.shot("s02")["motion_prompt"] == "slow pan"
    assert p.data["stale"] == ["clip_s02"] and p.data["stage"] == "clips"
    assert p.shot("s01")["stages"]["video"]["status"] == "done"
