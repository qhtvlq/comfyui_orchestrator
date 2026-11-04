"""Qwen reads the transcript of the supplied audio (so the brief follows what is said), uploads are transcribed automatically, and the Script step keeps what was already made."""
import asyncio, sys, tempfile, os
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
from fastapi.testclient import TestClient
from orchestrator import transcripts as T, audio_plan, brief, planner, server
from orchestrator.store import Store


def project_with_transcript(approved=None, unwanted=False):
    p = Store(tempfile.mkdtemp()).create("t")
    p.data["assets"].append({"id": "aud1", "kind": "audio", "name": "spot.wav", "path": "assets/spot.wav", "role": "master", "duration": 30.0})
    p.data["transcript"] = {"kind": "speech", "how": "transcribed with small", "approved": approved,
                            "lines": [{"id": 1, "start": 0.0, "end": 2.6, "text": "Good morning. What do you want for breakfast?", "words": []},
                                      {"id": 2, "start": 3.2, "end": 5.0, "text": "I want trash.", "speaker": "Kid", "words": []},
                                      {"id": 3, "start": 6.0, "end": 7.0, "text": "(cough)", "unwanted": unwanted, "words": []}]}
    return p


def test_the_transcript_text_is_what_qwen_reads():
    p = project_with_transcript()
    t = T.prompt_text(p)
    assert "transcript of this audio (speech; transcribed with small); it may contain mistakes and the user has not approved it yet" in t
    assert "[0:00.0–0:02.6] Good morning. What do you want for breakfast?" in t and "[0:03.2–0:05.0] Kid: I want trash." in t
    assert "approved" not in T.prompt_text(project_with_transcript(approved=123.0)).split(":")[0] or "has not approved" not in T.prompt_text(project_with_transcript(approved=123.0))
    assert "(cough)" not in T.prompt_text(project_with_transcript(unwanted=True))
    p.data["transcript"] = None
    assert T.prompt_text(p) is None


def test_long_transcripts_are_cut_with_a_note():
    p = project_with_transcript()
    p.data["transcript"]["lines"] = [{"id": i, "start": i, "end": i + 1, "text": "word " * 20, "words": []} for i in range(400)]
    t = T.prompt_text(p, limit=3000)
    assert len(t) < 3400 and "more lines not shown" in t


def test_the_planner_and_the_brief_writer_both_see_it():
    p = project_with_transcript()
    assert "I want trash." in planner.describe_assets(p)
    bt = brief.assets_text(p)
    assert "I want trash." in bt and "what is said in it is the story" in bt


def test_before_it_exists_they_are_told_it_is_coming():
    p = project_with_transcript()
    p.data["transcript"] = None
    from orchestrator import gates
    gates.JobLog(p.dir).add("transcribe", {})
    assert T.pending(p) and "being generated" in planner.describe_assets(p) and "still being made" in brief.assets_text(p)


def test_an_existing_transcript_settles_the_audio_plan_without_asking_again():
    p = project_with_transcript()
    got = asyncio.new_event_loop().run_until_complete(audio_plan.decide(None, p))
    assert got["mode"] == "transcribe" and got["reason"] == "it has already been transcribed"
    p.data["audio_plan"] = {"mode": "as_is", "by": "app", "reason": "only 2 words", "evidence": {"words": 2}}
    p.data["transcript"] = None
    assert asyncio.new_event_loop().run_until_complete(audio_plan.decide(None, p))["mode"] == "as_is"


def test_uploading_audio_to_a_workflow_project_queues_the_transcription_unless_the_user_said_instrumental(tmp_path):
    os.environ["ORCH_PROJECTS"] = str(tmp_path)
    api = server.create_app()
    api.state.orch.store.root = Path(tmp_path)
    c = TestClient(api)
    wav = tmp_path / "a.wav"
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=300:d=1", str(wav)], check=True)
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    c.post(f"/api/projects/{pid}/assets", files={"file": ("a.wav", wav.read_bytes(), "audio/wav")})
    jobs = c.get(f"/api/projects/{pid}/jobs").json()
    assert [j["kind"] for j in jobs] == ["transcribe"] and jobs[0]["params"]["asset_id"] == "aud1"
    pid2 = c.post("/api/projects", json={"title": "t2"}).json()["id"]
    api.state.orch.store.get(pid2).data["messages"].append({"role": "user", "content": "It's instrumental music, no lyrics."})
    c.post(f"/api/projects/{pid2}/assets", files={"file": ("a.wav", wav.read_bytes(), "audio/wav")})
    assert c.get(f"/api/projects/{pid2}/jobs").json() == []
