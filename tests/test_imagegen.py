"""ScreenedBatch logic with fake render/screen (no GPU)."""
import asyncio, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image
from orchestrator.imagegen import ScreenedBatch
from orchestrator.store import Store


class Vram:
    def __init__(self): self.log = []
    async def to_comfy(self): self.log.append("comfy")
    async def to_planner(self, why=""): self.log.append("planner")


def mk():
    st = Store(tempfile.mkdtemp()); p = st.create("t"); (p.dir / "assets/styles").mkdir(parents=True, exist_ok=True); return p


def run(coro): return asyncio.get_event_loop_policy().new_event_loop().run_until_complete(coro)


def test_pass_retry_and_best_of():
    p = mk(); vram = Vram(); ready = []; revised = []
    verdicts = {"A": [True], "B": [False, False, True], "C": [False] * 4}      # per-spec verdict per attempt number
    crit = {"C": [5, 3, 4, 3]}                                                    # C's critical counts: best attempt is #2 (first with 3)

    async def render(s, seed, n):
        rel = f"assets/styles/{s['id']}_{n}.png"; Image.new("RGB", (64, 64), (n * 20, 0, 0)).save(p.dir / rel); return rel

    async def screen(s, rel):
        n = int(rel.split("_")[-1].split(".")[0]); ok = verdicts[s["id"]][n - 1]
        return {"pass": ok, "fix": "" if ok else f"fix-{s['id']}-{n}", "critical": 0 if ok else crit.get(s["id"], [1] * 9)[n - 1], "minor": 0, "issues": [], "verdict": "pass" if ok else "fail", "checks": []}

    def revise(s, v): revised.append((s["id"], v["fix"])); s["prompt"] += " | " + v["fix"]

    def on_ready(s, att, flagged): ready.append((s["id"], att["n"], flagged))

    specs = [{"id": i, "prompt": "p", "negative": "", "attempts": [], "status": None} for i in "ABC"]
    out = run(ScreenedBatch(None, p, render, screen, revise, on_ready, max_attempts=4, vram=vram).run(specs))
    st = {s["id"]: (s["status"], len(s["attempts"])) for s in out}
    assert st == {"A": ("passed", 1), "B": ("passed", 3), "C": ("needs_review", 4)}
    assert ("A", 1, False) in ready and ("B", 3, False) in ready and ("C", 2, True) in ready      # C settled on its best attempt (fewest critical), flagged
    assert ("B", "fix-B-1") in revised and ("B", "fix-B-2") in revised and not any(x[0] == "A" for x in revised)
    assert "fix-B-1" in out[1]["attempts"][2]["prompt"]                                              # the fix reached the next attempt's prompt
    assert vram.log[:2] == ["comfy", "planner"] and vram.log.count("comfy") == 4                     # models swap once per round, not per image
    assert [a["seed"] for a in out[1]["attempts"]] == sorted({a["seed"] for a in out[1]["attempts"]}, key=[a["seed"] for a in out[1]["attempts"]].index)  # a fresh seed every try


def test_render_failure_counts_as_an_attempt_and_never_stalls():
    p = mk()

    async def render(s, seed, n): raise RuntimeError("oom")
    async def screen(s, rel): raise AssertionError("never called")
    out = run(ScreenedBatch(None, p, render, screen, lambda s, v: None, None, max_attempts=2, vram=Vram()).run([{"id": "X", "prompt": "p", "attempts": [], "status": None}]))
    assert out[0]["status"] == "failed" and len(out[0]["attempts"]) == 2 and out[0]["attempts"][0]["error"] == "oom"
