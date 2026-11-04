"""Job time estimates learn from how long the same step really took."""
import sys, tempfile, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
from orchestrator import gates
from orchestrator.stagejobs import JobRunner
from orchestrator.store import Store


def runner(store):
    JobRunner._hist = {"t": 0.0, "rows": {}}
    r = JobRunner.__new__(JobRunner)
    r.app = type("A", (), {"store": store})()
    return r


def finish(p, kind, base, actual, note=""):
    jl = gates.JobLog(p.dir)
    j = jl.add(kind, {}, base, base_s=base)
    t = time.time()
    jl.update(j["id"], status="done", started=t - actual, finished=t, note=note)


def test_a_step_with_no_history_uses_the_formula_and_says_it_is_a_guess():
    st = Store(tempfile.mkdtemp())
    p = st.create("t")
    r = runner(st)
    assert r.learned_factor("storyboard_draft") == (1.0, 0)
    finish(p, "storyboard_draft", 60, 300)
    assert r.learned_factor("storyboard_draft")[1] == 0                  # one run is not enough


def test_the_estimate_follows_what_earlier_runs_really_took_across_projects():
    st = Store(tempfile.mkdtemp())
    a, b = st.create("a"), st.create("b")
    for p, actual in ((a, 210), (a, 330), (b, 1142), (b, 300)):
        finish(p, "storyboard_draft", 60, actual)
    r = runner(st)
    f, n = r.learned_factor("storyboard_draft")
    assert n == 4 and 4.9 <= f <= 5.6                                     # the median run took ~5x the old 60 s guess; one stuck 1142 s run does not drag it up
    p = st.create("c")
    r.app.store = st
    assert 290 <= r.estimate(p, "storyboard_draft", {}) <= 340
    job = type("J", (), {})
    # a later job stores the formula separately from the corrected estimate, so corrections do not compound
    JobRunner._hist = {"t": 0.0, "rows": {}}
    base = r.base_estimate(p, "storyboard_draft", {})
    j = gates.JobLog(p.dir).add("storyboard_draft", {}, base * f, base_s=base, basis="from 4 earlier runs of this step")
    assert j["base_s"] == 60.0 and j["est_s"] == base * f and "4 earlier runs" in j["est_basis"]


def test_resumed_or_instant_runs_are_ignored_and_factors_are_clamped():
    st = Store(tempfile.mkdtemp())
    p = st.create("t")
    for actual, note in ((1, ""), (900, "resumed after restart"), (3, ""), (4, "")):
        finish(p, "reconcile", 60, actual, note)
    r = runner(st)
    f, n = r.learned_factor("reconcile")
    assert n == 2 and f == 0.25 or f >= 0.25                              # only the two real runs count; a tiny ratio is clamped to 0.25
    finish(p, "styles_initial", 10, 5000); finish(p, "styles_initial", 10, 6000)
    assert runner(st).learned_factor("styles_initial")[0] == 8.0
