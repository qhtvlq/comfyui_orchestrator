"""The decision timer for workflow gates (no models, no GPU: the gate runner and the job queue are fakes)."""
import asyncio, sys, tempfile, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from orchestrator import autogate as AG, gates, refboard
from orchestrator.store import Store


def run(c): return asyncio.new_event_loop().run_until_complete(c)


class Bus:
    def emit(self, *a, **k): pass


class Q:
    def __init__(self): self.jobs = []
    def enqueue(self, pid, kind, params): self.jobs.append((kind, params)); return {"kind": kind}


class App:
    def __init__(self, secs=1, auto_gates=None):
        self.store = Store(tempfile.mkdtemp())
        self.cfg = type("C", (), {"auto_answer_s": secs, "auto_gates": auto_gates or AG.DEFAULT_GATES})()
        self.busy, self.jobq, self.approved = None, Q(), []
        async def gate_runner(pid, gate):
            self.approved.append(gate)
        self.gate_runner = gate_runner
    def bus(self, pid): return Bus()


def project(app, stage, **data):
    p = app.store.create("t")
    p.data["stage"] = stage
    p.data.update(data)
    p.data["brief"].update(premise="a stag", confirmed=False)
    p.data["messages"] = [{"role": "user", "content": "x"}]
    p.save()
    return p


def ent(eid, files=(), chosen=False, flagged=()):
    e = {"id": eid, "name": eid.title(), "entity_type": "character", "stages": {"keyframe": {"status": "done" if chosen else "pending", "attempts": [{}] if chosen else [], "selected": 0 if chosen else None}},
         "candidates": [{"id": f"{eid}_c{i}", "n": i, "file": f, "t": f"2026-01-0{i}", "flagged": f in flagged} for i, f in enumerate(files, 1)]}
    if chosen: e["chosen"] = f"{eid}_c1"
    return e


def test_best_candidate_prefers_unflagged_then_newest():
    e = ent("a", ["1.png", "2.png", "3.png"], flagged=["3.png"])
    assert refboard.best_candidate(e)["file"] == "2.png"
    assert refboard.best_candidate(ent("b")) is None


def test_it_waits_for_each_decision_and_counts_down_once():
    app = App(secs=60)
    p = project(app, "intake")
    assert AG.tick(app, p) is None and p.data["pending_gate"]["gate"] == "brief"
    first = p.data["pending_gate"]["deadline"]
    assert AG.tick(app, p) is None and p.data["pending_gate"]["deadline"] == first        # the same decision keeps its clock
    p.data["pending_gate"]["deadline"] = time.time() - 1
    assert AG.tick(app, p)["gate"] == "brief"


def test_nothing_counts_down_while_busy_or_a_job_runs_or_it_is_switched_off():
    app = App()
    p = project(app, "intake")
    app.busy = "job:x"
    assert AG.waiting_on(app, p) is None
    app.busy = None
    gates.JobLog(p.dir).add("keyframes", {})
    assert AG.waiting_on(app, p) is None
    app2 = App(secs=0)
    assert AG.tick(app2, project(app2, "intake")) is None
    app3 = App(auto_gates=["style"])
    p3 = project(app3, "intake")
    AG.tick(app3, p3)
    assert not p3.data.get("pending_gate")                                                 # brief is not in the list


def test_touch_pushes_the_deadline_and_hold_stops_it_for_that_decision_only():
    app = App(secs=60)
    p = project(app, "intake")
    AG.tick(app, p)
    p.data["pending_gate"]["deadline"] = time.time() + 5
    AG.touch(app, p.id)
    assert p.data["pending_gate"]["deadline"] > time.time() + 50
    assert AG.hold(app, p) and AG.tick(app, p) is None and not p.data["pending_gate"]
    p.data["stage"] = "script"
    p.data["script"] = {"scenes": [{"id": 1}]}
    AG.tick(app, p)
    assert p.data["pending_gate"]["gate"] == "script"                                      # a new decision gets its own wait


def test_references_generate_first_then_pick_the_best_and_approve():
    app = App()
    p = project(app, "references", shots=[{"id": "s01"}], entities=[ent("mara", ["1.png", "2.png"], flagged=["2.png"]), ent("stag"), ])
    sit = AG.waiting_on(app, p)
    assert sit["action"] == "refs_generate"
    p.data["entities"][1] = ent("stag", ["a.png", "b.png"])
    sit = AG.waiting_on(app, p)
    assert sit["action"] == "refs_choose_all" and "Mara" in sit["summary"]
    chosen = []
    orig = refboard.choose
    refboard.choose = lambda pp, eid, cid: chosen.append((eid, cid))
    try:
        run(AG.perform(app, p, sit, "No decision in 2 minutes"))
    finally:
        refboard.choose = orig
    assert chosen == [("mara", "mara_c1"), ("stag", "stag_c2")] and app.approved == ["references"]
    assert "went ahead" in p.data["messages"][-1]["content"] and "No decision in 2 minutes" in p.data["messages"][-1]["content"]


def test_keyframe_checkpoint_continues_to_the_clips():
    app = App()
    p = project(app, "keyframes", awaiting="keyframe_checkpoint", shots=[])
    sit = AG.waiting_on(app, p)
    assert sit["action"] == "gate:keyframes"
    run(AG.perform(app, p, sit, "You pressed Generate"))
    assert app.approved == ["keyframes"]


def test_a_failing_step_is_held_and_explained_not_retried_every_few_seconds():
    app = App(secs=1)
    async def boom(pid, gate): raise ValueError("every reference needs a chosen image first")
    app.gate_runner = boom
    p = project(app, "intake")
    AG.tick(app, p)
    p.data["pending_gate"]["deadline"] = 0
    async def once():
        due = AG.tick(app, p)
        try:
            await AG.perform(app, p, due, "No decision")
        except Exception as e:
            p.data["gate_hold"] = AG._key(due, p)
    run(once())
    assert AG.tick(app, p) is None and p.data["gate_hold"] == "intake:gate:brief"


def test_the_review_is_not_on_the_timer_by_default():
    app = App()
    p = project(app, "review")
    sit = AG.waiting_on(app, p)
    assert sit and not AG.allowed(app, sit)


def test_references_already_made_by_the_old_flow_are_not_regenerated():
    app = App()
    done = ent("old")
    done["candidates"] = []
    done["stages"]["keyframe"]["attempts"] = [{"file": "a.png"}, {"file": "b.png"}]
    p = project(app, "references", shots=[{"id": "s01"}], entities=[done])
    sit = AG.waiting_on(app, p)
    assert sit["action"] == "refs_choose_all" and "Old" in sit["summary"]
    chosen = []
    run(AG.perform(app, p, sit, "x"))
    assert gates.reference_chosen(done) and done["stages"]["keyframe"]["selected"] == 1 and app.approved == ["references"]      # the image the user was shown


def test_a_hold_on_the_style_choice_ends_when_new_samples_arrive():
    app = App(secs=60)
    p = project(app, "style", styles={"scene": "s", "rounds": [{"id": "r1", "samples": [{"id": "st1", "attempts": [{"file": "a.png"}]}]}], "chosen": None})
    AG.tick(app, p)
    assert p.data["pending_gate"]["action"] == "style_auto" and AG.hold(app, p) and AG.tick(app, p) is None and not p.data.get("pending_gate")
    p.data["styles"]["rounds"].append({"id": "r2", "samples": [{"id": "st2", "attempts": [{"file": "b.png"}]}]})          # the user regenerated the styles
    AG.tick(app, p)
    assert p.data["pending_gate"]["action"] == "style_auto"                                                                  # the timer applies to the new samples again
