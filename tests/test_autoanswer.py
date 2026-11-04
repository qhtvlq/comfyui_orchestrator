"""The auto-answer countdown: when the assistant asks and nobody replies, it goes ahead (no models: the model call and the chat turn are fakes)."""
import asyncio, json, sys, tempfile, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from orchestrator import autoanswer as AA
from orchestrator.store import Store


def run(c): return asyncio.new_event_loop().run_until_complete(c)


class Bus:
    def __init__(self): self.events = []
    def emit(self, kind, **kw): self.events.append((kind, kw))


class App:
    def __init__(self, secs=1, answer=None, tmp=None):
        self.store = Store(tmp or tempfile.mkdtemp())
        self.cfg = type("C", (), {"auto_answer_s": secs, "auto_answer_max": 3, "planner_model": "q", "planner_ctx": 2048, "planner_keep_alive": "1m"})()
        self.busy, self.tasks, self.buses, self.fired, self.model_calls = None, {}, {}, [], 0
        from orchestrator.pause import PauseControl
        self.pause = PauseControl(self)
        self.answer = answer if answer is not None else {"waiting": True, "kind": "confirm", "question": "Shall I start?", "reply": "Yes, go ahead."}
        outer = self

        class O:
            async def chat(s, model, msgs, **kw):
                outer.model_calls += 1
                return {"content": json.dumps(outer.answer)}
        self.ollama = O()
        async def runner(pid, text, auto=True):
            outer.fired.append((pid, text, auto))
        self.turn_runner = runner
    def bus(self, pid): return self.buses.setdefault(pid, Bus())
    def log(self, *a, **k): pass


def asked(app, text="I can make this a 30 second film. Shall I go ahead and write the plan?"):
    p = app.store.create("t")
    p.data["messages"] = [{"role": "user", "content": "make a film"}, {"role": "assistant", "content": text}]
    p.save()
    return p


def test_a_message_that_asks_nothing_costs_no_model_call():
    app = App()
    p = asked(app, "Here is the plan. It has 6 shots.")
    assert run(AA.arm(app, p)) is None and app.model_calls == 0                                       # no '?' and no asking phrases: not even classified
    p2 = asked(app, "Do you like it?")
    app.answer = {"waiting": False, "kind": "open", "question": "", "reply": ""}
    assert run(AA.arm(app, p2)) is None and app.model_calls == 1                                       # looks like a question, the model says it is not waiting (an optional offer)


def test_a_confirmation_is_answered_yes_and_a_choice_with_its_own_recommendation():
    app = App()
    p = asked(app)
    pq = run(AA.arm(app, p))
    assert pq["kind"] == "confirm" and pq["text"] == "(No reply in 1 second, so go ahead.) Yes, go ahead." and p.data["pending_question"]["deadline"] == pytest.approx(time.time() + 1, abs=0.5)
    app.answer = {"waiting": True, "kind": "choice", "question": "Which look?", "reply": "Go with the watercolor look."}
    pq2 = run(AA.arm(app, p))
    assert pq2["id"] != pq["id"] and pq2["text"].startswith("(No reply in 1 second, so go with your recommendation.)") and pq2["text"].endswith("Go with the watercolor look.")
    assert AA.reply_text("confirm", "Yes.", 120).startswith("(No reply in 2 minutes, so go ahead.)")


def test_after_the_wait_it_goes_ahead_once_and_marks_it_automatic():
    async def go():
        app = App(secs=1)
        p = asked(app)
        await AA.arm(app, p)
        await asyncio.sleep(2.2)
        return app, p
    app, p = run(go())
    assert len(app.fired) == 1 and app.fired[0][1].endswith("Yes, go ahead.") and app.fired[0][2] is True
    assert p.data["pending_question"] is None and p.data["auto_chain"] == 1


def test_any_message_from_the_user_cancels_it_and_resets_the_chain():
    async def go():
        app = App(secs=1)
        p = asked(app)
        p.data["auto_chain"] = 2
        await AA.arm(app, p)
        AA.cancel(app, p)                                                       # what the chat endpoint does when the user sends a message
        await asyncio.sleep(1.6)
        return app, p
    app, p = run(go())
    assert app.fired == [] and p.data["pending_question"] is None and p.data["auto_chain"] == 0


def test_it_waits_while_the_gpu_is_busy_and_never_interrupts_other_work():
    async def go():
        app = App(secs=1)
        app.busy = "pipeline:x"
        p = asked(app)
        await AA.arm(app, p)
        await asyncio.sleep(2.0)
        before = list(app.fired)
        app.busy = None
        await asyncio.sleep(5.5)
        return before, app.fired
    before, after = run(go())
    assert before == [] and len(after) == 1


def test_at_most_three_automatic_replies_in_a_row():
    app = App()
    p = asked(app)
    p.data["auto_chain"] = 3
    assert run(AA.arm(app, p)) is None and app.model_calls == 0 and any(k == "warning" for k, _ in app.bus(p.id).events)
    p.data["auto_chain"] = 2
    assert run(AA.arm(app, p)) is not None


def test_typing_pushes_the_deadline_back_go_now_pulls_it_in_and_zero_turns_the_feature_off():
    app = App(secs=1)
    p = asked(app)
    run(AA.arm(app, p))
    assert AA.touch(p) and p.data["pending_question"]["deadline"] > time.time() + 50                       # composing an answer: at least a minute more
    assert AA.go_now(p) and p.data["pending_question"]["deadline"] == 0.0
    AA.cancel(app, p, keep_chain=True)
    assert not AA.touch(p) and not AA.go_now(p)
    off = App(secs=0)
    q = asked(off)
    assert run(AA.arm(off, q)) is None and off.model_calls == 0


def test_a_countdown_saved_with_the_project_is_re_armed_after_a_restart():
    tmp = tempfile.mkdtemp()
    a1 = App(secs=1, tmp=tmp)
    p = asked(a1)
    run(AA.arm(a1, p))
    pid = p.id
    async def restart():
        a2 = App(secs=1, tmp=tmp)                                                                          # a new process reading the same projects
        assert AA.rearm_all(a2) == 1
        pq = a2.store.get(pid).data["pending_question"]
        assert pq["deadline"] >= time.time() + 28                                                          # a stale question never fires instantly after an outage
        a2.store.get(pid).data["pending_question"]["deadline"] = time.time() + 0.5
        await asyncio.sleep(4.0)
        return a2
    a2 = run(restart())
    assert len(a2.fired) == 1 and a2.fired[0][0] == pid
