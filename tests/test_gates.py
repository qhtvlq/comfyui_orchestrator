"""Pure-state tests for the gated workflow (no GPU, no models)."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pytest
from orchestrator import gates
from orchestrator.store import Store, new_shot, new_entity


def mk():
    st = Store(tempfile.mkdtemp())
    p = st.create("t")
    gates.init_workflow(p)
    e1 = new_entity("e1", "character", "Mara", "red hair"); e2 = new_entity("e2", "location", "Kitchen", "a kitchen")
    p.data["entities"] = [e1, e2]
    for i in (1, 2, 3):
        s = new_shot(i, title=f"s{i}", kind="video"); s["entities"] = ["e1"] if i < 3 else ["e1", "e2"]
        p.data["shots"].append(s)
    return p


def settle_all(p):
    for it in p.data["entities"] + p.data["shots"]:
        for stg in ("keyframe", "video"):
            st = it["stages"][stg]
            st["attempts"].append({"n": 1, "file": f"x/{it['id']}_{stg}.png", "prompt": "p", "seed": 1, "render_s": 10})
            st["status"] = "done"
    return p


def test_init_defaults():
    p = mk()
    assert p.data["stage"] == "intake" and p.data["gates"]["brief"] is None and gates.is_gated(p)


def test_gate_order_and_cannot_skip():
    p = mk()
    ok, why = gates.can_enter(p, "references")
    assert not ok and "brief" in why
    with pytest.raises(ValueError):
        gates.approve_gate(p, "brief")              # empty brief
    p.data["brief"]["premise"] = "a story"
    assert gates.approve_gate(p, "brief") == "script" and p.data["brief"]["confirmed"]       # the script stage comes next
    with pytest.raises(ValueError):
        gates.approve_gate(p, "style")              # script not approved or skipped yet
    with pytest.raises(ValueError):
        gates.approve_gate(p, "script")             # nothing written yet
    assert gates.skip_script(p) == "style"
    with pytest.raises(ValueError):
        gates.approve_gate(p, "style")              # no look bible yet
    p.data["look_bible"] = {"model": "m"}
    assert gates.approve_gate(p, "style") == "references"


def test_references_approval_needs_every_choice():
    p = mk(); p.data["brief"]["premise"] = "x"; gates.approve_gate(p, "brief"); gates.skip_script(p); p.data["look_bible"] = {"model": "m"}; gates.approve_gate(p, "style")
    with pytest.raises(ValueError) as ei:
        gates.approve_gate(p, "references")
    assert "Mara" in str(ei.value) and "Kitchen" in str(ei.value)
    for e in p.data["entities"]:
        st = e["stages"]["keyframe"]; st["attempts"].append({"n": 1, "file": "a.png"}); st["status"] = "done"; st["selected"] = 0
    assert gates.approve_gate(p, "references") == "keyframes"


def test_keyframe_pause_then_clips():
    p = mk(); p.data["gates"].update(brief=1, script=1, voices=1, style=1, references=1); p.data["stage"] = "keyframes"
    for s in p.data["shots"]: s["stages"]["keyframe"]["status"] = "done"
    assert gates.settle_stage(p) == "keyframes" and p.data["awaiting"] == "keyframe_checkpoint"   # default: pause
    gates.approve_gate(p, "keyframes")
    assert p.data["stage"] == "clips"
    p2 = mk(); p2.data["gates"].update(brief=1, script=1, voices=1, style=1, references=1); p2.data["stage"] = "keyframes"; p2.data["auto_continue"] = True
    for s in p2.data["shots"]: s["stages"]["keyframe"]["status"] = "done"
    assert gates.settle_stage(p2) == "clips"


def test_clips_settle_to_review():
    p = mk(); p.data["stage"] = "clips"
    for s in p.data["shots"]: s["stages"]["keyframe"]["status"] = "done"; s["stages"]["video"]["status"] = "done"
    assert gates.settle_stage(p) == "review"


def test_invalidation_table():
    p = settle_all(mk()); p.data["stage"] = "review"
    ids = lambda c: sorted(a["id"] for a in gates.plan_change(p, c)["stale"])
    assert ids({"type": "edit_shot", "shot_id": "s02"}) == ["clip_s02", "kf_s02"]                       # keyframe and clip
    assert ids({"type": "regenerate_clip", "shot_id": "s02"}) == ["clip_s02"]                           # clip only
    pl = gates.plan_change(p, {"type": "swap_reference", "entity_id": "e1"})
    assert len(pl["stale"]) == 6 and pl["needs_choice"]                                                  # every kf+clip with that reference
    assert len(gates.plan_change(p, {"type": "swap_reference", "entity_id": "e1", "shot_ids": ["s01"]})["stale"]) == 2
    assert len(gates.plan_change(p, {"type": "swap_reference", "entity_id": "e2"})["stale"]) == 2      # only s03 uses the kitchen
    look = gates.plan_change(p, {"type": "change_look"})
    assert look["images"] == 2 + 3 and look["clips"] == 3 and look["requires_confirmation"]            # refs + keyframes + clips
    for t in ("add_shot", "delete_shot", "reorder", "trim", "edit_brief"):
        assert gates.plan_change(p, {"type": t})["stale"] == []                                          # nothing regenerated
    assert gates.plan_change(p, {"type": "regenerate_clip", "shot_id": "s01"})["eta_s"] > 0


def test_apply_change_marks_stale_and_keeps_versions():
    p = settle_all(mk()); p.data["stage"] = "review"
    gates.apply_change(p, {"type": "regenerate_clip", "shot_id": "s01"})
    s1 = p.shot("s01")
    assert s1["stages"]["video"]["status"] == "pending" and s1["stages"]["keyframe"]["status"] == "done"   # keyframe stays
    assert s1["stages"]["video"]["attempts"][0]["stale"] and len(s1["stages"]["video"]["attempts"]) == 1     # old version kept
    assert "clip_s01" in p.data["stale"] and p.data["stage"] == "clips"
    recs = {r["id"]: r for r in gates.asset_records(p)}
    assert recs["clip_s01_v1"]["status"] == "stale" and recs["kf_s01_v1"]["status"] in ("approved", "candidate")
    assert recs["clip_s01_v1"]["depends_on"][-1] == "kf_s01"


def test_change_look_goes_back_to_style_and_clears_gates():
    p = settle_all(mk()); p.data["stage"] = "review"; p.data["gates"].update(brief=1, style=1, references=1, keyframes=1); p.data["look"] = {"model": "x"}
    gates.apply_change(p, {"type": "change_look"})
    assert p.data["stage"] == "style" and p.data["gates"]["style"] is None and p.data["gates"]["references"] is None and p.data["gates"]["brief"] == 1
    assert "look" not in p.data and all(s["stages"]["keyframe"]["status"] == "pending" for s in p.data["shots"])


def test_asset_status_values():
    p = settle_all(mk())
    p.shot("s01")["stages"]["keyframe"]["unresolved"] = True
    p.shot("s02")["stages"]["keyframe"]["attempts"][0]["human"] = {"decision": "reject", "feedback": "no"}
    r = {x["id"]: x["status"] for x in gates.asset_records(p)}
    assert r["kf_s01_v1"] == "needs_review" and r["kf_s02_v1"] == "rejected" and r["kf_s03_v1"] == "approved"


def test_job_queue_survives_restart():
    d = Path(tempfile.mkdtemp()); jl = gates.JobLog(d)
    a = jl.add("keyframes", {"shots": ["s01"]}, 120); b = jl.add("clips", {}, 400)
    jl.update(a["id"], status="running"); jl.update(b["id"], status="done")
    again = gates.JobLog(d)                         # "restart"
    re = again.requeue_interrupted()
    assert [j["id"] for j in re] == [a["id"]] and again.load()[0]["note"] == "resumed after restart"


def test_cannot_approve_a_later_gate_out_of_order():
    p = mk(); p.data["look_bible"] = {"model": "m"}
    for g in ("script", "style", "references", "keyframes"):
        with pytest.raises(ValueError):
            gates.approve_gate(p, g)
    assert p.data["stage"] == "intake"


def test_voices_stage_only_exists_for_projects_with_dialogue_and_no_supplied_audio():
    p = mk(); p.data["brief"]["premise"] = "x"; gates.approve_gate(p, "brief")
    p.data["script"] = {"scenes": [1], "meta": [{"scene_id": 1, "dialogue": []}]}                 # a script with no spoken lines
    assert gates.approve_gate(p, "script") == "style" and p.data["gates"]["voices"] == "skipped"
    q = mk(); q.data["brief"]["premise"] = "x"; gates.approve_gate(q, "brief")
    q.data["script"] = {"scenes": [1], "meta": [{"scene_id": 1, "dialogue": [{"speaker": "mara", "text": "hi"}]}]}
    assert gates.approve_gate(q, "script") == "voices" and q.data["stage"] == "voices" and q.data["gates"]["voices"] is None
    ok, why = gates.can_enter(q, "style")
    assert not ok and "voices" in why
    with pytest.raises(ValueError):
        gates.approve_gate(q, "voices")                                                               # nothing spoken yet
    q.data["speech"] = {"lines": [{"line": 1, "file": None}]}
    with pytest.raises(ValueError):
        gates.approve_gate(q, "voices")                                                               # a line still has no audio
    q.data["speech"]["lines"][0]["file"] = "audio/speech/line_001.wav"
    assert gates.approve_gate(q, "voices") == "style"
    r = mk(); r.data["brief"]["premise"] = "x"; gates.approve_gate(r, "brief")
    r.data["script"] = {"scenes": [1], "meta": [{"scene_id": 1, "dialogue": [{"speaker": "mara", "text": "hi"}]}]}
    r.data["assets"].append({"id": "a", "kind": "audio", "role": "master", "path": "x.wav", "name": "x"})
    assert gates.approve_gate(r, "script") == "style"                                                 # supplied audio: no speech to generate


def test_a_changed_dialogue_line_makes_only_that_shots_clip_stale():
    p = settle_all(mk())
    p.data["stage"] = "review"
    for g in ("brief", "script", "voices", "style", "references", "keyframes"):
        p.data["gates"][g] = "t"
    pl = gates.plan_change(p, {"type": "edit_dialogue", "shot_id": "s02", "line": 3})
    assert [a["id"] for a in pl["stale"]] == ["clip_s02"] and pl["clips"] == 1 and pl["images"] == 0
