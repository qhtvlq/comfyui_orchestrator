"""The GPU hand-over between ComfyUI and the planner: wait for ComfyUI to let go, and check the planner really landed on the GPU."""
import asyncio, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from orchestrator import vram as V

GB = 1073741824


def run(c): return asyncio.new_event_loop().run_until_complete(c)


class World:
    """A GPU of 32 GB. ComfyUI holds `comfy_gb` until it is asked to free (and `releases_after` free calls have been made); Ollama puts as many layers on the GPU as fit."""
    def __init__(self, comfy_gb=23.0, releases_after=1, model_gb=21.8):
        self.comfy, self.model_gb, self.releases_after, self.free_calls, self.loaded, self.loads, self.logs = comfy_gb, model_gb, releases_after, 0, None, 0, []
        outer = self

        class Comfy:
            async def free(s, a=True, b=True):
                outer.free_calls += 1
                if outer.free_calls >= outer.releases_after:
                    outer.comfy = 0.9
        class Ollama:
            async def ps(s):
                return [outer.loaded] if outer.loaded else []
            async def load(s, model, ctx, ka):
                outer.loads += 1
                room = 32 - outer.comfy - 1.0
                on_gpu = min(outer.model_gb + 2.2, room)
                outer.loaded = {"name": model, "size": int((outer.model_gb + 2.2) * GB), "size_vram": int(on_gpu * GB)}
            async def unload(s, model):
                outer.loaded = None
            async def unload_all(s, except_models=(), wait=30.0):
                if outer.loaded and outer.loaded["name"] not in except_models:
                    outer.loaded = None
        cfg = type("C", (), {"planner_model": "qwen", "planner_ctx": 49152, "planner_keep_alive": "30m", "runner_model": "", "runner_mode": "off", "runner_ctx": 2048})()
        self.mgr = V.VramManager(cfg, Ollama(), Comfy())
        self.mgr.log = self.logs.append

    async def gpu(self):
        used = self.comfy + (self.loaded["size_vram"] / GB if self.loaded else 0)
        return {"name": "g", "used_mb": int(used * 1024), "total_mb": 32 * 1024}


@pytest.fixture(autouse=True)
def no_real_nvidia(monkeypatch):
    async def none(): return None
    monkeypatch.setattr(V, "comfy_gpu_mb", none)           # the tests use the estimate; the direct reading is tested below


@pytest.fixture
def fast(monkeypatch):
    async def nosleep(s): return None
    monkeypatch.setattr(V.asyncio, "sleep", nosleep)


def test_the_planner_is_loaded_only_after_comfyui_has_really_let_go(fast, monkeypatch):
    w = World(comfy_gb=23.0, releases_after=3)             # ComfyUI ignores the first two requests (busy), then frees
    monkeypatch.setattr(V, "gpu_usage", w.gpu)
    run(w.mgr.to_planner("test"))
    assert w.free_calls >= 3                                # it asked again instead of giving up
    assert w.loaded["size_vram"] == w.loaded["size"] and w.loads == 1                      # all of it on the GPU, loaded once
    assert not any("WARNING" in m or "only" in m for m in w.logs)


def test_if_the_model_still_lands_partly_on_the_cpu_it_is_freed_and_loaded_again(fast, monkeypatch):
    w = World(comfy_gb=23.0, releases_after=99)             # the 60 s wait ends with ComfyUI still holding 23 GB
    monkeypatch.setattr(V, "gpu_usage", w.gpu)
    orig_load = w.mgr.ollama.load
    state = {"n": 0}
    async def load(model, ctx, ka):
        state["n"] += 1
        if state["n"] == 2:
            w.comfy = 0.9                                   # by the second try ComfyUI has let go
        await orig_load(model, ctx, ka)
    w.mgr.ollama.load = load
    run(w.mgr.to_planner("test"))
    assert state["n"] == 2 and w.loaded["size_vram"] == w.loaded["size"]
    assert any("did not release the GPU within 60 s" in m for m in w.logs) and any("landed only" in m and "% on the GPU" in m for m in w.logs)


def test_a_model_that_cannot_fit_is_reported_not_silently_slow(fast, monkeypatch):
    w = World(comfy_gb=23.0, releases_after=99)
    monkeypatch.setattr(V, "gpu_usage", w.gpu)
    run(w.mgr.to_planner("test"))
    assert w.loaded["size_vram"] < w.loaded["size"] and any(m.startswith("WARNING") and "CPU" in m for m in w.logs)


def test_status_says_how_much_of_the_model_is_on_the_gpu(fast, monkeypatch):
    w = World(comfy_gb=23.0, releases_after=99)
    monkeypatch.setattr(V, "gpu_usage", w.gpu)
    run(w.mgr.to_planner("test"))
    st = run(w.mgr.status())
    m = st["ollama_loaded"][0]
    assert m["size_gb"] > 20 and m["size_vram_gb"] < 10 and m["gpu_pct"] < 40


def test_a_copy_left_partly_on_the_cpu_by_an_earlier_moment_is_replaced_not_reused(fast, monkeypatch):
    w = World(comfy_gb=0.9, releases_after=1)
    monkeypatch.setattr(V, "gpu_usage", w.gpu)
    w.loaded = {"name": "qwen", "size": int(24.6 * GB), "size_vram": int(7.7 * GB)}         # Ollama still holds the old, mostly-CPU copy (e.g. after the app restarted)
    run(w.mgr.to_planner("test"))
    assert w.loaded["size_vram"] == w.loaded["size"] and w.loads == 1 and any("partly on the CPU" in m for m in w.logs)
    w.logs.clear(); w.loads = 0
    run(w.mgr.to_planner("again"))                                                           # now fully on the GPU: nothing is reloaded
    assert w.loads == 0 and not w.logs


def test_comfyuis_own_memory_is_read_directly_so_ollamas_working_memory_is_not_counted_as_its(fast, monkeypatch):
    w = World(comfy_gb=0.9, releases_after=1)
    w.loaded = {"name": "qwen", "size": int(24.6 * GB), "size_vram": int(7.7 * GB)}          # Ollama holds ~1.5 GB more than /api/ps says (KV cache, buffers)
    async def gpu():
        return {"name": "g", "used_mb": int((0.9 + 7.7 + 1.9) * 1024), "total_mb": 32 * 1024}
    async def direct(): return 932
    monkeypatch.setattr(V, "gpu_usage", gpu)
    monkeypatch.setattr(V, "comfy_gpu_mb", direct)
    assert run(w.mgr._comfy_release()) is True and not w.logs                                  # without the direct reading this reported "2.8 GB still held" after a full minute


def test_the_status_line_is_told_what_is_being_done_at_each_hand_over(fast, monkeypatch):
    w = World(comfy_gb=0.9, releases_after=1)
    monkeypatch.setattr(V, "gpu_usage", w.gpu)
    seen = []
    w.mgr.on_activity = lambda phase, msg: seen.append((phase, msg))
    run(w.mgr.to_planner("style prompts"))
    run(w.mgr.to_planner("choosing the best take"))                          # already resident: the line still changes
    run(w.mgr.to_planner("something new"))                                    # unknown reasons are shown as they are
    run(w.mgr.to_comfy())
    assert seen == [("planner", "Qwen: writing the image prompt for each style"), ("planner", "Qwen: comparing the takes and picking the best"), ("planner", "Qwen: something new"), ("comfy", "ComfyUI: drawing")]


def test_the_app_keeps_what_it_is_doing_with_a_clock_and_only_reports_it_while_busy(tmp_path):
    import os, time
    from fastapi.testclient import TestClient
    from orchestrator import server
    os.environ["ORCH_PROJECTS"] = str(tmp_path)
    api = server.create_app(); A = api.state.orch
    A.store.root = Path(tmp_path)
    c = TestClient(api)
    assert c.get("/api/status").json()["activity"] is None                     # idle: nothing to report
    A.busy = "job:styles_initial:x"
    A.set_activity("working", "starting", "Style options")
    t0 = A.activity["since"]
    A.vram.on_activity("planner", "Qwen: planning the style options")
    A.set_activity("planner", "Qwen: planning the style options")                 # the same step again: the clock keeps running
    assert A.activity["since"] == t0 or A.activity["since"] >= t0
    s = c.get("/api/status").json()
    assert s["activity"]["job"] == "Style options" and s["activity"]["msg"] == "Qwen: planning the style options" and s["activity"]["phase"] == "planner" and s["server_now"] >= s["activity"]["since"]
    A.busy = None
