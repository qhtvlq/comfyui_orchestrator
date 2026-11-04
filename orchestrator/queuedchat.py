"""Messages sent while the GPU is busy (a render, a transcription, Qwen already answering) are not refused: they are saved in the chat marked `queued`, and as soon as Qwen can run
again (nothing is using the GPU and no job is waiting) they are delivered as one chat turn, so Qwen reads everything that was said in the meantime and answers it.

  * the message is a normal user message in the project's chat (so every later Qwen turn sees it), plus  queued: True,  queued_at: <time>
  * delivery waits a few seconds after the LAST queued message, so several messages arrive together
  * a message the user sends while the GPU is free works as before"""
from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .app import App
    from .store import Project

TICK_S = 3.0
QUIET_S = 6.0          # wait this long after the newest queued message before delivering


def queue_message(p: "Project", text: str, asset_ids: list[str]) -> dict:
    from .store import now
    m = {"role": "user", "content": text or "(attached files)", "assets": asset_ids, "t": now(), "queued": True, "queued_at": time.time()}
    p.data["messages"].append(m)
    p.save()
    return m


def waiting(p: "Project") -> list[dict]:
    return [m for m in p.data.get("messages", []) if m.get("queued")]


def idle(app: "App") -> bool:
    """Nothing is using the GPU and no job is waiting for it."""
    q = getattr(getattr(app, "jobq", None), "q", None)
    return not app.busy and not app.pause.paused and (q is None or q.empty())


def due(app: "App", p: "Project") -> bool:
    w = waiting(p)
    return bool(w) and idle(app) and time.time() - max(m.get("queued_at", 0) for m in w) >= QUIET_S


def release(p: "Project") -> int:
    """The queued messages are about to be read: they stop being 'queued'."""
    n = 0
    for m in waiting(p):
        m["queued"] = False
        m["delivered_at"] = time.time()
        n += 1
    p.save()
    return n


async def loop(app: "App") -> None:
    while True:
        try:
            await asyncio.sleep(TICK_S)
            if not getattr(app, "queue_runner", None):
                continue
            for s in app.store.list():
                p = app.store.get(s["id"])
                if due(app, p):
                    await app.queue_runner(p.id)
                    break                           # one project at a time: the GPU is busy again now
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            print(f"[queuedchat] {type(e).__name__}: {e}")
