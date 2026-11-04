"""Auto-answer: when the assistant asks the user something and gets no reply in a while, it carries on by itself.

After each chat turn the assistant's last message is checked (by the model itself, with a cheap regex pre-filter) for "am I waiting on the user, and what would I
recommend?". If it is, a countdown starts (config `auto_answer_s`, default 120 s, 0 = off) and is saved with the project, so a restart does not lose it:

  * a yes/no ("Do I go ahead and do this?")  -> an automatic "Yes, go ahead."
  * a choice or an open question             -> the assistant's own recommended answer, said as the user
  * the user sending ANY message cancels it; typing in the box pushes it back; the UI can hold it or fire it now
  * it never fires while the GPU is busy with something else (it waits), and at most `auto_answer_max` automatic replies in a row (the counter resets when the
    user speaks) so an assistant that keeps asking cannot run away with the project

The automatic reply is an ordinary user message flagged `auto`, so the transcript shows exactly what happened and why."""
from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .app import App
    from .store import Project

LOOKS_LIKE_A_QUESTION = re.compile(r"\?|let me know|shall i|should i|would you like|do you want|ready to|go ahead|okay to|ok to|please confirm|your call|up to you", re.I)
SCHEMA = {"type": "object", "properties": {
    "waiting": {"type": "boolean", "description": "true only if the message ends by asking the user for an answer, a decision or a go-ahead that you need before you can continue"},
    "kind": {"type": "string", "enum": ["confirm", "choice", "open"], "description": "confirm = a yes/no or 'shall I go ahead?'; choice = pick between options; open = a question with no fixed options"},
    "question": {"type": "string", "description": "the question, in one short sentence"},
    "reply": {"type": "string", "description": "the answer YOU recommend, written as the user would say it. For a confirmation: 'Yes, go ahead.' For a choice: the option you recommended. For an open question: a sensible default you pick."}},
    "required": ["waiting", "kind", "question", "reply"]}
TOUCH_S = 60                          # typing in the message box pushes the deadline back to at least this far ahead


def pending(p: "Project") -> dict | None:
    return p.data.get("pending_question")


def _emit(app: "App", pid: str, kind: str, **kw) -> None:
    try:
        app.bus(pid).emit(kind, **kw)
    except Exception:
        pass


def last_assistant_text(p: "Project") -> str | None:
    """The assistant's final words of the last turn, if nothing from the user came after them."""
    for m in reversed([m for m in p.data["messages"] if not m.get("hidden")]):
        if m["role"] == "user":
            return None
        if m["role"] == "assistant" and (m.get("content") or "").strip():
            return m["content"].strip()
    return None


async def classify(app: "App", p: "Project") -> dict | None:
    text = last_assistant_text(p)
    if not text or not LOOKS_LIKE_A_QUESTION.search(text[-700:]):
        return None
    cfg = app.cfg
    ctx = [m for m in p.data["messages"] if not m.get("hidden") and m["role"] in ("user", "assistant") and (m.get("content") or "").strip()][-4:]
    convo = "\n".join(f"{m['role'].upper()}: {m['content'][:600]}" for m in ctx)
    try:
        r = await app.ollama.chat(cfg.planner_model, [
            {"role": "system", "content": "You look at the end of a conversation between a user and an AI film-production assistant and decide whether the assistant is now WAITING for the user to answer, "
                                          "decide or give a go-ahead before it can continue. Optional offers ('anything else?', 'let me know if you want changes') are NOT waiting. If it is waiting, give "
                                          "the answer the assistant itself recommended (or the sensible default if it recommended nothing), worded as the user would say it. Answer in JSON."},
            {"role": "user", "content": f"CONVERSATION (latest last):\n{convo}\n\nIs the assistant waiting on the user?"}],
            think=False, fmt=SCHEMA, options={"num_ctx": cfg.planner_ctx, "temperature": 0.0}, keep_alive=cfg.planner_keep_alive)
        j = json.loads(r["content"])
    except Exception:
        return None
    if not j.get("waiting") or not (j.get("reply") or "").strip():
        return None
    return j


def reply_text(kind: str, reply: str, secs: int) -> str:
    wait = f"{secs // 60} minute{'s' if secs // 60 != 1 else ''}" if secs % 60 == 0 else f"{secs} second{'s' if secs != 1 else ''}"
    if kind == "confirm":
        return f"(No reply in {wait}, so go ahead.) {reply.strip()}"
    return f"(No reply in {wait}, so go with your recommendation.) {reply.strip()}"


async def arm(app: "App", p: "Project") -> dict | None:
    """After a turn: if the assistant is waiting on the user, start the countdown. Returns the pending question (or None)."""
    secs = int(getattr(app.cfg, "auto_answer_s", 0) or 0)
    cancel(app, p, keep_chain=True)
    if secs <= 0:
        return None
    if int(p.data.get("auto_chain", 0)) >= int(getattr(app.cfg, "auto_answer_max", 3)):
        _emit(app, p.id, "warning", msg="The assistant has gone ahead on its own several times in a row; it will now wait for you.")
        return None
    j = await classify(app, p)
    if not j:
        return None
    pq = {"id": uuid.uuid4().hex[:8], "kind": j["kind"], "question": j["question"][:240], "reply": j["reply"].strip()[:400], "text": reply_text(j["kind"], j["reply"], secs),
          "secs": secs, "deadline": time.time() + secs, "chain": int(p.data.get("auto_chain", 0))}
    p.data["pending_question"] = pq
    p.save()
    _spawn(app, p, pq["id"])
    _emit(app, p.id, "question", deadline=pq["deadline"])
    return pq


def _spawn(app: "App", p: "Project", qid: str) -> None:
    t = app.tasks.get(f"auto:{p.id}")
    if t and not t.done():
        t.cancel()
    app.tasks[f"auto:{p.id}"] = asyncio.create_task(_wait_and_fire(app, p.id, qid))


async def _wait_and_fire(app: "App", pid: str, qid: str) -> None:
    try:
        while True:
            await app.pause.gate()                                  # nothing counts down while the app is paused
            p = app.store.get(pid)
            pq = pending(p)
            if not pq or pq["id"] != qid:
                return                                              # answered, held, cancelled or replaced
            left = pq["deadline"] - time.time()
            if left <= 0:
                break
            await asyncio.sleep(min(left, 3.0))                     # short sleeps: typing / go-now / hold change the deadline under us
        while app.busy or app.pause.paused:                         # never take the GPU from something else; ask again when it is free
            await asyncio.sleep(5)
            pq = pending(app.store.get(pid))
            if not pq or pq["id"] != qid:
                return
        p = app.store.get(pid)
        pq = pending(p)
        if not pq or pq["id"] != qid:
            return
        p.data["pending_question"] = None
        p.data["auto_chain"] = int(p.data.get("auto_chain", 0)) + 1
        p.save()
        _emit(app, pid, "project")
        await app.turn_runner(pid, pq["text"], True)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        app.log(f"auto-answer failed: {e}", "error")


def cancel(app: "App", p: "Project", keep_chain: bool = False) -> None:
    """Drop any countdown. A message from the user resets the chain of automatic replies (keep_chain=False)."""
    had = pending(p)
    if had:
        p.data["pending_question"] = None
    if not keep_chain:
        p.data["auto_chain"] = 0
    t = app.tasks.get(f"auto:{p.id}")
    try:
        me = asyncio.current_task()                              # (None / RuntimeError off the event loop: the server's sync endpoints run in worker threads)
    except RuntimeError:
        me = None
    if t and not t.done() and t is not me:
        t.get_loop().call_soon_threadsafe(t.cancel)              # the only thread-safe way to cancel a task from another thread
    if had or not keep_chain:
        p.save()
    if had:
        _emit(app, p.id, "project")


def touch(p: "Project") -> bool:
    """The user is typing an answer: give them at least TOUCH_S seconds more."""
    pq = pending(p)
    if not pq:
        return False
    pq["deadline"] = max(pq["deadline"], time.time() + TOUCH_S)
    p.save()
    return True


def go_now(p: "Project") -> bool:
    pq = pending(p)
    if not pq:
        return False
    pq["deadline"] = 0.0
    p.save()
    return True


def rearm_all(app: "App") -> int:
    """After a restart: countdowns saved with a project start again (at least 30 s from now, so a long outage does not fire a stale question instantly)."""
    n = 0
    for s in app.store.list():
        p = app.store.get(s["id"])
        pq = pending(p)
        if pq:
            pq["deadline"] = max(pq["deadline"], time.time() + 30)
            p.save()
            _spawn(app, p, pq["id"])
            n += 1
    return n
