"""Global pause / resume: nothing new starts, the models are unloaded, and everything carries on from where it was."""
import asyncio
import tempfile
from pathlib import Path

from orchestrator import autogate, queuedchat
from orchestrator.pause import PauseControl


class Ollama:
    def __init__(self):
        self.unloaded = 0

    async def unload_all(self, *a, **k):
        self.unloaded += 1
        return ["qwen"]


class Comfy:
    def __init__(self):
        self.running, self.freed, self.interrupted = 0, 0, 0

    async def queue_info(self):
        return {"queue_running": [1] * self.running, "queue_pending": []}

    async def free(self, *a, **k):
        self.freed += 1

    async def interrupt(self):
        self.interrupted += 1


class Vram:
    phase = "planner"


class Store:
    def list(self):
        return []


class App:
    def __init__(self, flag=None):
        self.ollama, self.comfy, self.vram, self.store = Ollama(), Comfy(), Vram(), Store()
        self.busy, self.tasks, self.buses = None, {}, {}
        self.pause = PauseControl(self, flag)

    def log(self, *a, **k):
        pass


def run(c):
    return asyncio.run(c)


def test_pause_waits_for_the_running_step_then_unloads_and_resume_releases_waiters():
    async def go():
        app = App()
        pc = app.pause
        order = []

        async def work():
            async with pc.step():
                order.append("first call started")
                await asyncio.sleep(0.5)
                order.append("first call done")
            async with pc.step():
                order.append("second call")      # must not start while paused

        t = asyncio.create_task(work())
        await asyncio.sleep(0.1)
        await pc.pause()
        assert pc.state() == "pausing" and pc.status()["waiting_for"]
        await asyncio.sleep(3.5)
        assert pc.state() == "paused" and app.ollama.unloaded == 1 and app.comfy.freed == 1
        assert order == ["first call started", "first call done"]
        await pc.resume()
        await asyncio.wait_for(t, 2)
        return order, pc.state()
    order, state = run(go())
    assert order[-1] == "second call" and state == "running"


def test_it_does_not_unload_while_comfyui_is_still_drawing():
    async def go():
        app = App()
        app.comfy.running = 1
        await app.pause.pause()
        await asyncio.sleep(2.5)
        mid = (app.pause.state(), app.ollama.unloaded)
        app.comfy.running = 0
        await asyncio.sleep(3)
        return mid, app.pause.state(), app.ollama.unloaded
    mid, state, unloaded = run(go())
    assert mid == ("pausing", 0) and state == "paused" and unloaded == 1


def test_paused_state_survives_a_restart():
    async def go():
        flag = Path(tempfile.mkdtemp()) / "paused.flag"
        a = App(flag)
        await a.pause.pause()
        assert flag.exists()
        b = App(flag)                      # a new process
        assert b.pause.paused
        await b.pause.resume()
        return flag.exists(), App(flag).pause.paused
    assert run(go()) == (False, False)


def test_resume_moves_the_countdowns_by_the_time_paused():
    from orchestrator.store import Store as RealStore
    async def go():
        app = App()
        app.store = RealStore(tempfile.mkdtemp())
        p = app.store.create("t") if hasattr(app.store, "create") else None
        p.data["pending_gate"] = {"key": "k", "deadline": 1000.0}
        p.save()
        app.pause.paused, app.pause.since = True, __import__("time").time() - 50
        app.pause._event.clear()
        await app.pause.resume()
        return app.store.get(p.id).data["pending_gate"]["deadline"]
    assert 1049 < run(go()) < 1053


def test_stop_now_interrupts_comfyui_and_puts_the_running_job_back_in_the_queue():
    from orchestrator.store import Store as RealStore
    from orchestrator import gates
    async def go():
        app = App()
        app.store = RealStore(tempfile.mkdtemp())
        p = app.store.create("t")
        jl = gates.JobLog(p.dir)
        j = jl.add("keyframes", {})
        jl.update(j["id"], status="running")
        app.busy = f"job:keyframes:{p.id}"

        async def forever():
            await asyncio.sleep(60)
        t = asyncio.create_task(forever())
        app.tasks[f"pipeline:{p.id}"] = t
        app.jobq = type("J", (), {"q": asyncio.Queue()})()
        await app.pause.pause(now=True)
        await asyncio.sleep(0)
        st = jl.load()[0]["status"]
        cancelled = t.cancelled() or t.cancelling()
        await app.pause.resume()
        return st, cancelled, app.comfy.interrupted, app.jobq.q.qsize()
    st, cancelled, interrupted, queued = run(go())
    assert st == "queued" and cancelled and interrupted == 1 and queued == 1


def test_timers_and_queued_chat_do_nothing_while_paused():
    app = App()
    app.pause.paused = True
    assert queuedchat.idle(type("A", (), {"busy": None, "pause": app.pause, "jobq": None})()) is False


def test_a_job_you_paused_blocks_the_decision_timer_from_restarting_it():
    from orchestrator.store import Store as RealStore
    from orchestrator import gates
    s = RealStore(tempfile.mkdtemp())
    p = s.create("t")
    jl = gates.JobLog(p.dir)
    j = jl.add("keyframes", {})
    jl.update(j["id"], status="paused")
    assert autogate._jobs_active(p) is True

def test_cloud_provider_pause_does_not_unload_ollama():
    async def go():
        app = App()
        app.cfg = type(
            "Config", (),
            {"llm_provider": "openai_compatible"}
        )()

        await app.pause.pause()
        await app.pause._settle_task

        return (
            app.ollama.unloaded,
            app.comfy.freed,
            app.pause.state(),
        )

    assert run(go()) == (0, 1, "paused")
