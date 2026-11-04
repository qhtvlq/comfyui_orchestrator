"""Pasted lyrics must really reach the transcript: the app aligns them itself when a machine transcript already exists, Qwen has a real tool for it, and neither claims a change that was not made."""
import sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from orchestrator import transcripts as T, planner as PLN
from orchestrator.planner import Planner
from orchestrator.store import Store

LYRICS = "[Verse 1]\nAt midnight, hear that roll\nDown the graveyard road\n\n[Chorus]\nBone bus, bone bus\nRolling through the night"


def project(transcribed=True, approved=False, edited=False, known_hash=None):
    p = Store(tempfile.mkdtemp()).create("t")
    p.data["assets"].append({"id": "aud1", "kind": "audio", "role": "master", "path": "assets/song.wav", "name": "song.wav"})
    if transcribed:
        p.data["transcript"] = {"lines": [{"id": 1, "start": 0, "end": 2, "text": "And midnight, hear that roll", "edited_by_user": edited, "unwanted": False}], "approved": approved or None, "known_hash": known_hash}
    return p


class Jobs:
    def __init__(self): self.queued = []
    def enqueue(self, pid, kind, prm=None): self.queued.append((kind, prm)); return {"id": "j1"}


def app_with_jobs():
    jobs = Jobs()
    return type("A", (), {"jobq": jobs, "bus": lambda s, pid: type("B", (), {"emit": lambda *a, **k: None})()})(), jobs


def test_lyrics_are_found_in_a_message_from_their_first_header():
    assert T.lyrics_in("Make a video, here are the lyrics:\n" + LYRICS).startswith("[Verse 1]")
    assert T.lyrics_in("it does not match the transcript, please fix it") is None
    p = project()
    p.data["messages"] = [{"role": "user", "content": "hi"}, {"role": "user", "content": "x\n" + LYRICS}]
    assert T.find_known_text(p) == T.lyrics_in("x\n" + LYRICS)


def test_the_hash_ignores_case_spacing_and_line_breaks():
    assert T.lyrics_hash("[Verse]\nAt midnight  hear\nthat roll") == T.lyrics_hash("[verse] AT MIDNIGHT hear that roll")
    assert T.lyrics_hash("a b c") != T.lyrics_hash("a b d")


@pytest.mark.parametrize("kw,expect", [
    ({}, None),                                                                        # a plain machine transcript: go ahead
    ({"transcribed": False}, "no transcript yet"),                                   # not transcribed: the transcription itself will use the lyrics
    ({"approved": True}, "approved"),
    ({"edited": True}, "edited"),
    ({"known_hash": T.lyrics_hash(LYRICS)}, "already aligned"),
])
def test_when_the_lyrics_may_replace_the_transcript(kw, expect):
    p = project(**kw)
    why = T.realign_blocker(p, LYRICS)
    assert (why is None) if expect is None else (expect in why)


def test_a_job_is_queued_and_the_user_and_the_model_are_told_the_truth():
    p = project()
    app, jobs = app_with_jobs()
    assert T.on_user_message(app, p, "here:\n" + LYRICS) is True
    assert jobs.queued == [("transcribe", {"known_text": T.lyrics_in(LYRICS)})]
    visible = [m for m in p.data["messages"] if m["role"] == "note"]
    assert visible and "Aligning the lyrics" in visible[0]["content"] and visible[0]["for_model"] is False
    hidden = [m for m in p.data["messages"] if m.get("hidden")]
    assert hidden and "STILL the machine transcript" in hidden[0]["content"] and "Do not say the transcript is already fixed" in hidden[0]["content"]


def test_nothing_is_queued_without_lyrics_or_when_the_transcript_is_protected():
    for kw in ({"approved": True}, {"edited": True}, {"known_hash": T.lyrics_hash(LYRICS)}, {"transcribed": False}):
        p = project(**kw)
        app, jobs = app_with_jobs()
        assert T.on_user_message(app, p, LYRICS) is False and jobs.queued == []
    p = project(); app, jobs = app_with_jobs()
    assert T.on_user_message(app, p, "please fix the transcript") is False and jobs.queued == []
    # approved / edited: Qwen is told not to claim anything and to ask first
    p = project(approved=True); app, jobs = app_with_jobs()
    T.on_user_message(app, p, LYRICS)
    note = [m for m in p.data["messages"] if m.get("hidden")][0]["content"]
    assert "did NOT align them" in note and "confirm=true" in note and "cannot edit the transcript by writing it in a reply" in note


def planner(p, app):
    pl = Planner.__new__(Planner)
    pl.app = app
    return pl


def test_the_align_lyrics_tool_queues_the_job_and_says_it_is_not_done_yet():
    p = project(); p.data["messages"] = [{"role": "user", "content": "lyrics:\n" + LYRICS}]
    app, jobs = app_with_jobs()
    txt, _ = planner(p, app).run_tool(p, "align_lyrics", {})                             # no lyrics argument: the ones in the conversation
    assert txt.startswith("Queued") and "NOT changed yet" in txt and jobs.queued[0][1]["known_text"] == T.lyrics_in(LYRICS)
    # the lyrics Qwen passes itself work too
    app, jobs = app_with_jobs()
    assert planner(p, app).run_tool(p, "align_lyrics", {"lyrics": LYRICS})[0].startswith("Queued") and jobs.queued


def test_the_tool_refuses_to_replace_an_approved_or_edited_transcript_until_confirmed():
    for kw in ({"approved": True}, {"edited": True}):
        p = project(**kw); p.data["messages"] = [{"role": "user", "content": LYRICS}]
        app, jobs = app_with_jobs()
        txt, _ = planner(p, app).run_tool(p, "align_lyrics", {})
        assert txt.startswith("error: not done") and "confirm=true" in txt and jobs.queued == []
        txt, _ = planner(p, app).run_tool(p, "align_lyrics", {"confirm": True})
        assert txt.startswith("Queued") and jobs.queued
    p = project(); app, jobs = app_with_jobs()                                           # no lyrics anywhere
    assert planner(p, app).run_tool(p, "align_lyrics", {})[0].startswith("error: there are no lyrics")
    p = project(known_hash=T.lyrics_hash(LYRICS)); p.data["messages"] = [{"role": "user", "content": LYRICS}]
    assert "already aligned" in planner(p, app).run_tool(p, "align_lyrics", {})[0]


def test_qwen_can_use_the_tool_at_the_intake_and_script_steps_and_is_told_not_to_claim_edits():
    p = project(); p.data["workflow"] = "gated"
    for stage in ("intake", "script"):
        p.data["stage"] = stage
        assert "align_lyrics" in [t["function"]["name"] for t in Planner.tools_for(p)]
    p.data["stage"] = "clips"
    assert "align_lyrics" not in [t["function"]["name"] for t in Planner.tools_for(p)]
    assert "You change the project ONLY by calling a tool" in PLN.SYSTEM and "Writing the new text in your reply changes nothing" in PLN.SYSTEM


# ------------------------------------------------------------------ the real chat turn (everything before Qwen is called)
def first_event(pl, p, text):
    import asyncio
    async def go():
        gen = pl.turn(p, text, [])
        ev = await gen.__anext__()
        await gen.aclose()
        return ev
    return asyncio.new_event_loop().run_until_complete(go())


def turn_app():
    app, jobs = app_with_jobs()
    app.cfg = type("C", (), {"planner_model": "q"})()
    return app, jobs


def test_pasting_lyrics_in_a_chat_turn_aligns_them_before_qwen_answers():
    p = project()
    app, jobs = turn_app()
    first_event(planner(p, app), p, "Here are the lyrics:\n" + LYRICS)
    assert jobs.queued and jobs.queued[0][0] == "transcribe"
    assert p.data["messages"][0]["role"] == "user" and any(m.get("hidden") for m in p.data["messages"])      # the user's message first, then the notes


def test_an_ordinary_chat_turn_or_an_automatic_one_aligns_nothing():
    p = project(); app, jobs = turn_app()
    first_event(planner(p, app), p, "make it spooky")
    first_event(planner(p, app), p, LYRICS)                                                # lyrics typed by the user: yes (the control below uses an automatic turn)
    assert len(jobs.queued) == 1
    p2 = project(); app2, jobs2 = turn_app()
    import asyncio
    async def go():
        gen = planner(p2, app2).turn(p2, LYRICS, [], auto=True)
        await gen.__anext__(); await gen.aclose()
    asyncio.new_event_loop().run_until_complete(go())
    assert jobs2.queued == []                                                           # an automatic (auto-answer) turn is not the user pasting lyrics


def test_lyrics_left_while_the_gpu_was_busy_are_aligned_when_they_are_read():
    import time
    p = project(); app, jobs = turn_app()
    p.data["messages"].append({"role": "user", "content": LYRICS, "queued": False, "delivered_at": time.time()})
    first_event(planner(p, app), p, None)                                               # text=None: the turn that answers the queued messages
    assert len(jobs.queued) == 1 and p.data["messages"][0]["lyrics_checked"] is True
    first_event(planner(p, app), p, None)                                               # reading them again never queues a second job
    assert len(jobs.queued) == 1
    old = project(); old.data["messages"].append({"role": "user", "content": LYRICS, "delivered_at": time.time() - 3600})
    app2, jobs2 = turn_app()
    first_event(planner(old, app2), old, None)
    assert jobs2.queued == []                                                           # an old message is never re-processed
