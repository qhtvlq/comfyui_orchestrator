"""Reference-board logic with fakes (no GPU, no models)."""
import asyncio, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json, pytest
from PIL import Image
from orchestrator import refboard, gates, imagegen
from orchestrator.store import Store, new_entity
from test_styles import Fake, run


@pytest.fixture
def env(monkeypatch):
    st = Store(tempfile.mkdtemp()); p = st.create("t")
    p.data["look"] = {"model": "m1", "loras": [{"name": "l", "id": "l", "strength": .7}], "settings": {}, "project_look": "storybook"}
    p.data["look_bible"] = {"prefix": "watercolor,", "suffix": ", pastel", "negative": "blurry"}
    p.data["entities"] = [new_entity("e1", "character", "Fox", "small red fox"), new_entity("e2", "location", "Forest", "mushroom forest"), new_entity("e3", "prop", "Lantern", "brass lantern")]
    A = Fake(None); log = []
    fails = {"e2": 0}

    async def t2i(app, pp, entry, prompt, negative, loras, settings, seed, canvas, dest, progress=None):
        (pp.dir / dest).parent.mkdir(parents=True, exist_ok=True); Image.new("RGB", (32, 32), (9, 9, 9)).save(pp.dir / dest); log.append(("t2i", prompt, canvas)); return dest

    async def edit(app, pp, instruction, refs, seed, canvas, dest, progress=None):
        (pp.dir / dest).parent.mkdir(parents=True, exist_ok=True); Image.new("RGB", (32, 32), (99, 9, 9)).save(pp.dir / dest); log.append(("edit", instruction, refs)); return dest

    async def screen(app, pp, rel, description, prompt):
        bad = "/e2/" in rel and fails["e2"] == 1                      # simulate: the Forest can never pass
        return {"pass": not bad, "fix": "fix" if bad else "", "critical": 1 if bad else 0, "minor": 0, "issues": [], "verdict": "fail" if bad else "pass", "checks": []}
    monkeypatch.setattr(imagegen, "render_t2i", t2i); monkeypatch.setattr(imagegen, "render_edit", edit); monkeypatch.setattr(imagegen, "screen_image", screen)
    return A, p, log, fails


def test_three_options_per_reference_in_the_approved_look(env):
    A, p, log, _ = env
    run(refboard.generate_all(A, p))
    assert all(len(refboard.candidates(e)) == 3 for e in p.data["entities"])
    assert all(c[1].startswith("watercolor,") and c[1].endswith(", pastel") for c in log if c[0] == "t2i")      # look bible words carried
    assert [c[2] for c in log if "red fox" in c[1]][0] == (832, 1216)                                            # characters: tall neutral view
    assert not refboard.is_complete(p)["can_approve"]
    with pytest.raises(ValueError): p.data["gates"].update(brief=1, script=1, voices=1, style=1); gates.approve_gate(p, "references")   # disabled until chosen


def test_choose_all_then_approve(env):
    A, p, _, _ = env
    run(refboard.generate_all(A, p)); p.data["gates"].update(brief=1, script=1, voices=1, style=1)
    for e in p.data["entities"][:2]: refboard.choose(p, e["id"], refboard.candidates(e)[1]["id"])
    assert not refboard.is_complete(p)["can_approve"]
    e3 = p.data["entities"][2]; refboard.choose(p, "e3", refboard.candidates(e3)[0]["id"])
    assert refboard.is_complete(p)["can_approve"] and gates.approve_gate(p, "references") == "keyframes"
    ch = p.final_file(p.entity("e1"), "keyframe"); assert ch.endswith(".png") and p.entity("e1")["chosen"] == "e1_c2"       # canonical reference = the picked image


def test_regenerate_with_feedback_keeps_feedback_in_later_rounds(env):
    A, p, log, _ = env
    run(refboard.generate_all(A, p)); n0 = len(log)
    run(refboard.regenerate_with_feedback(A, p, "e1", "older, shorter hair, no glasses", 3))
    e = p.entity("e1")
    assert len(refboard.candidates(e)) == 6 and e["feedback"] == ["older, shorter hair, no glasses"] and e["prompt_history"][0]["feedback"].startswith("older")
    run(refboard.regenerate_with_feedback(A, p, "e1", "warmer eyes", 3))
    assert p.entity("e1")["feedback"] == ["older, shorter hair, no glasses", "warmer eyes"] and len(refboard.candidates(p.entity("e1"))) == 9
    assert "older, shorter hair" in [c for c in log if c[0] == "t2i"][-1][1]               # earlier feedback is still in the prompt


def test_keep_and_vary_and_edit_use_the_edit_model_on_the_right_image(env):
    A, p, log, _ = env
    run(refboard.generate_all(A, p)); e = p.entity("e1"); first = refboard.candidates(e)[0]
    refboard.choose(p, "e1", first["id"])
    run(refboard.keep_and_vary(A, p, "e1", n=3))
    assert [c[0] for c in log[-3:]] == ["edit"] * 3 and log[-1][2] == [first["file"]] and "subtle variation" in log[-1][1]
    target = refboard.candidates(e)[1]
    run(refboard.edit_candidate(A, p, "e1", target["id"], "make the tail bushier"))
    assert log[-1][0] == "edit" and log[-1][2] == [target["file"]] and refboard.candidates(e)[-1]["parent"] == target["id"]


def test_reference_that_cannot_pass_is_shown_flagged_not_hidden(env):
    A, p, _, fails = env
    fails["e2"] = 1
    run(refboard.generate_all(A, p, ["e2"]))
    cs = refboard.candidates(p.entity("e2"))
    assert len(cs) == 3 and all(c["flagged"] for c in cs)          # what exists is shown, flagged — the run is never stalled


def test_every_picture_is_shown_as_soon_as_it_is_rendered_marked_being_checked_until_the_critic_has_looked(env, monkeypatch):
    A, p, log, _ = env
    seen = []
    async def screen(app, pp, rel, description, prompt):
        # by the time the critic looks at the FIRST picture, all nine are already on the board, marked pending
        seen.append([(c["id"], bool(c.get("pending"))) for e in pp.data["entities"] for c in refboard.candidates(e)])
        return {"pass": True, "fix": "", "critical": 0, "minor": 0, "issues": [], "verdict": "pass", "checks": []}
    monkeypatch.setattr(imagegen, "screen_image", screen)
    run(refboard.generate_all(A, p))
    assert len(seen[0]) == 9 and all(pending for _, pending in seen[0])
    assert sum(1 for _, pending in seen[-1] if pending) == 1                       # checked one by one: only the last is still waiting
    assert all(len(refboard.candidates(e)) == 3 and not any(c.get("pending") for c in refboard.candidates(e)) for e in p.data["entities"])
