"""After a crash / lost ComfyUI connection nothing may stay 'running', and ComfyUI is relieved before the machine runs out of RAM."""
import asyncio, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
from orchestrator.comfy import Comfy
from orchestrator.stagejobs import JobRunner
from orchestrator.store import Store, new_shot, new_entity


def test_stages_left_running_by_an_interrupted_job_go_back_to_pending():
    p = Store(tempfile.mkdtemp()).create("t")
    s1, s2 = new_shot(1), new_shot(2)
    e = new_entity("e1", "prop", "Box", "a box")
    s1["stages"]["keyframe"]["status"] = "running"
    s2["stages"]["video"]["status"] = "running"
    e["stages"]["keyframe"]["status"] = "done"
    p.data["shots"], p.data["entities"] = [s1, s2], [e]
    assert JobRunner.reset_stale_running(p) == 2
    assert s1["stages"]["keyframe"]["status"] == "pending" and s2["stages"]["video"]["status"] == "pending" and e["stages"]["keyframe"]["status"] == "done"
    assert JobRunner.reset_stale_running(p) == 0


def test_comfyui_is_told_to_drop_its_cached_models_when_free_ram_is_low():
    calls = []

    class C(Comfy):
        def __init__(self, free_gb):
            super().__init__("http://x")
            self.free_gb = free_gb
        def _client(self, timeout=30):
            outer = self
            class R:
                def json(s): return {"system": {"ram_free": outer.free_gb * 1e9}}
            class H:
                async def __aenter__(s): return s
                async def __aexit__(s, *a): return False
                async def get(s, path): return R()
            return H()
        async def free(self, *a, **k): calls.append(a)
    async def go():
        low, ok = C(3), C(40)
        a = await low.relieve_memory(every_s=0)
        b = await ok.relieve_memory(every_s=0)
        c = await low.relieve_memory(every_s=999)           # checked a moment ago: not again
        return a, b, c
    import orchestrator.comfy as cm
    real = asyncio.sleep
    cm.asyncio.sleep = lambda *_: real(0)
    try:
        r = asyncio.run(go())
    finally:
        cm.asyncio.sleep = real
    assert r == (True, False, False) and len(calls) == 1
