"""Messages sent while the GPU is busy are saved and delivered when Qwen can run again."""
import asyncio, os, sys, tempfile, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
from fastapi.testclient import TestClient
from orchestrator import queuedchat as Q, server
from orchestrator.store import Store


def client(tmp):
    os.environ["ORCH_PROJECTS"] = str(tmp)
    api = server.create_app()
    api.state.orch.store.root = Path(tmp)
    return TestClient(api), api.state.orch


def test_a_message_sent_while_busy_is_saved_not_refused(tmp_path):
    c, A = client(tmp_path)
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    A.busy = "job:clips:xyz"
    r = c.post(f"/api/projects/{pid}/chat", json={"text": "Make the raccoon bigger in the kitchen shots.", "assets": []})
    assert r.status_code == 200 and r.json() == {"queued": True, "busy": "job:clips:xyz"}
    m = c.get(f"/api/projects/{pid}").json()["messages"][-1]
    assert m["role"] == "user" and m["queued"] is True and m["content"].startswith("Make the raccoon bigger") and m["queued_at"] > 0
    assert c.post(f"/api/projects/{pid}/chat", json={"text": "", "assets": []}).status_code == 400          # empty is still refused


def test_delivery_waits_for_an_idle_gpu_an_empty_job_queue_and_a_quiet_moment():
    p = Store(tempfile.mkdtemp()).create("t")
    q = asyncio.Queue()
    app = type("A", (), {"busy": "job:x", "jobq": type("J", (), {"q": q})(), "pause": type("P", (), {"paused": False})()})()
    Q.queue_message(p, "one", [])
    assert Q.waiting(p) and not Q.due(app, p)                                   # the GPU is busy
    app.busy = None
    assert not Q.due(app, p)                                                    # just sent: wait a moment in case more is coming
    for m in Q.waiting(p):
        m["queued_at"] = time.time() - Q.QUIET_S - 1
    assert Q.due(app, p)
    q.put_nowait(("pid", "job"))
    assert not Q.due(app, p)                                                    # another job is waiting for the GPU
    q.get_nowait()
    assert Q.due(app, p)


def test_release_marks_everything_read_and_a_turn_without_text_adds_no_message():
    p = Store(tempfile.mkdtemp()).create("t")
    Q.queue_message(p, "one", []); Q.queue_message(p, "two", [])
    assert Q.release(p) == 2 and not Q.waiting(p) and all(m["delivered_at"] for m in p.data["messages"])
    from orchestrator.planner import Planner

    class O:
        async def has_vision(s, m): return False
        async def chat_stream(s, *a, **k):
            seen.append([m["content"] for m in a[1] if m["role"] == "user"])
            yield {"message": {"content": "ok"}}
    class V:
        async def to_planner(s, w=""): pass
    seen = []
    app = type("A", (), {"ollama": O(), "vram": V(), "cfg": type("C", (), {"planner_model": "q", "planner_think": False, "planner_ctx": 1024, "planner_keep_alive": "1m", "review_max_side": 128})()})()
    pl = Planner(app)
    pl._system = lambda p: "sys"
    async def go():
        async for _ in pl.turn(p, None, []):
            pass
    asyncio.new_event_loop().run_until_complete(go())
    assert len([m for m in p.data["messages"] if m["role"] == "user"]) == 2                  # nothing new was added
    assert seen[0] == ["one", "two"]                                                         # Qwen read both, in order
