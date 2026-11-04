"""The writing pipeline end to end with a scripted fake Qwen and writer (no GPU, no models): routing, the capped review loop, fallback, skip, rewrite, hand edit, gate."""
import asyncio, json, re, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from orchestrator import gates, writing, textmodels
from orchestrator import scriptlib as sl
from orchestrator.store import Store


def run(c): return asyncio.new_event_loop().run_until_complete(c)


def scene(n, extra=""):
    return f"INT. KITCHEN - NIGHT\n\nMara waits by the stove.{extra}\n\nMARA\nThis is line {n}.\n\nTOM\n(quiet)\nI know."


class FakeLLM:
    """Plays Qwen (schema calls) and Cydonia (plain text). `kind` = what the router answers; `writer_fails` makes the writer raise."""
    def __init__(self, kind="short_narrative", needs_script=True, writer_fails=False, writer_installed=True, review2_status="not_fixed"):
        self.kind, self.needs_script, self.writer_fails, self.installed, self.review2_status = kind, needs_script, writer_fails, writer_installed, review2_status
        self.counts = {"review1": 0, "review2": 0, "writer_draft": 0, "writer_revise": 0, "final": 0, "route": 0}
        self.models_used = []
        outer = self
        self.cfg = type("C", (), {"planner_model": "qwen-test", "planner_ctx": 49152, "planner_keep_alive": "1m", "review_max_side": 128})()

        class V:
            async def to_planner(s, why=""): outer.models_used.append("qwen")
            async def to_llm(s, model, ctx, why=""): outer.models_used.append(model)
        class O:
            async def tags(s): return [{"name": "qwen-test"}] + ([{"name": "hf.co/TheDrummer/Cydonia-24B-v4.3-GGUF:Q5_K_M"}] if outer.installed else [])
            async def show(s, m): return {"model_info": {"llama.context_length": 131072}}
            async def chat(s, model, msgs, **kw): return {"content": outer.answer(model, msgs, kw)}
        self.ollama, self.vram = O(), V()
        self.logs = []

    def log(self, m, level="info"): self.logs.append((level, m))

    def answer(self, model, msgs, kw):
        sysm, user = msgs[0]["content"], msgs[-1]["content"]
        props = (kw.get("fmt") or {}).get("properties", {})
        if "kind" in props and "needs_script" in props:
            self.counts["route"] += 1
            return json.dumps({"kind": self.kind, "needs_script": self.needs_script, "reason": "test"})
        if "logline" in props:
            return json.dumps({"logline": "A keeper loses her key.", "tone_voice": "dry", "characters": [{"name": "Mara", "want": "leave", "flaw": "proud", "speech": "short", "appearance": "tall, grey coat"},
                                                                                                             {"name": "Tom", "want": "stay", "flaw": "slow", "speech": "gentle", "appearance": "bearded"}],
                               "locations": [{"name": "Kitchen", "look": "tiled", "mood": "tense"}], "structure": ["setup", "turn"], "target_length_s": 180, "must": ["a key"], "must_not": ["gore"]})
        if "entries" in props:
            kv = lambda **k: [{"key": a, "value": b} for a, b in k.items()]
            return json.dumps({"entries": [
                {"type": "character", "name": "Mara", "aliases": [], "keywords": [], "always": False, "fields": kv(appearance="tall, grey coat")},
                {"type": "character", "name": "Tom", "aliases": [], "keywords": [], "always": False, "fields": kv(appearance="bearded")},
                {"type": "location", "name": "Kitchen", "aliases": [], "keywords": ["stove"], "always": False, "fields": kv(look="tiled")},
                {"type": "tone", "name": "Tone", "aliases": [], "keywords": [], "always": True, "fields": kv(voice="dry")}]})
        if "scenes" in props and "heading" in json.dumps(props["scenes"]) and "purpose" in json.dumps(props["scenes"]) and "change" not in json.dumps(props["scenes"]):
            return json.dumps({"scenes": [{"scene_id": i, "heading": "INT. KITCHEN - NIGHT", "characters": ["Mara", "Tom"], "purpose": "p", "beats": ["b"], "est_duration_s": 60} for i in (1, 2, 3)]})
        if "scenes" in props and "change" in json.dumps(props["scenes"]):
            return json.dumps({"scenes": [{"scene_id": i, "sequence": 1 + (i - 1) // 2, "heading": "INT. KITCHEN - NIGHT", "characters": ["Mara"], "purpose": "p", "change": "c", "beats": ["b"], "est_duration_s": 60} for i in range(1, 5)]})
        if "sequences" in props:
            return json.dumps({"sequences": [{"id": 1, "title": "One", "goal": "g", "turn": "t", "characters": ["Mara"], "minutes": 10}, {"id": 2, "title": "Two", "goal": "g", "turn": "t", "characters": ["Tom"], "minutes": 10}]})
        if "statuses" in props:
            self.counts["review2"] += 1
            ids = re.findall(r'"id": "([A-Z]+\d+)"', user)
            return json.dumps({"round": 2, "statuses": [{"id": i, "status": self.review2_status, "note": "n"} for i in ids], "new_findings": [
                {"id": "N01", "scenes": [3], "category": "tone", "severity": "minor", "quote": "q", "problem": "nit", "fix": "f", "keep": "k"}], "overall": "ok"})
        if "findings" in props and "round" in props:
            if "feedback" in sysm.lower():
                return json.dumps({"round": 1, "findings": [{"id": "H01", "scenes": [1], "category": "tone", "severity": "major", "quote": "q", "problem": "make it warmer", "fix": "warmer", "keep": "the key"}], "overall": ""})
            self.counts["review1"] += 1
            return json.dumps({"round": 1, "findings": [
                {"id": "C01", "scenes": [2], "category": "continuity", "severity": "major", "quote": "q", "problem": "the key", "fix": "fix", "keep": "keep"},
                {"id": "C02", "scenes": [2], "category": "dialogue", "severity": "minor", "quote": "q", "problem": "stiff", "fix": "loosen", "keep": "k"},
                {"id": "C03", "scenes": [3], "category": "tone", "severity": "minor", "quote": "q", "problem": "nit", "fix": "f", "keep": "k"}], "overall": "good bones"})
        if "findings" in props and "overall" in props:             # text-level review (feature levels)
            return json.dumps({"findings": [{"id": "T01", "severity": "major", "problem": "p", "fix": "f", "keep": "k"}], "overall": "o"})
        if "remaining" in props:
            self.counts["final"] += 1
            return json.dumps({"remaining": [{"scenes": [3], "severity": "major", "note": "the ending is abrupt"}, {"scenes": [1], "severity": "minor", "note": "nit"}], "note": "done"})
        if "location_id" in json.dumps(props):
            ids = [int(x) for x in re.findall(r"=== SCENE (\d+) ===", user)]
            return json.dumps({"scenes": [{"scene_id": i, "location_id": "kitchen", "summary": f"Scene {i} happens.", "visual_beats": ["Mara at the stove"], "est_duration_s": 60} for i in ids]})
        if "open_threads" in props:
            return json.dumps({"summary": "Things happened. More happened.", "facts": ["f"], "state_changes": ["s"], "open_threads": ["the key"]})
        # ---- the writer (plain text)
        if model != "qwen-test" or "screenwriter" in sysm:
            if self.writer_fails and model != "qwen-test":
                raise RuntimeError("writer exploded")
            ids = [int(x) for x in re.findall(r"ids \[([\d, ]+)\]", user)[0].split(",")] if re.findall(r"ids \[([\d, ]+)\]", user) else [int(x) for x in re.findall(r"=== SCENE (\d+) ===", user)]
            revising = "FINDINGS:" in user
            self.counts["writer_revise" if revising else "writer_draft"] += 1
            if "treatment" in sysm.lower():
                return "Mara keeps a lighthouse. She loses a key."
            return "\n\n".join(f"=== SCENE {i} ===\n" + scene(i, " (revised)" if revising else "") for i in ids)
        return "plain"


@pytest.fixture
def env():
    st = Store(tempfile.mkdtemp())
    p = st.create("film")
    gates.init_workflow(p)
    p.data["brief"].update(premise="A keeper loses a key.", target_length_s=180)
    gates.approve_gate(p, "brief")
    return p


def test_short_narrative_runs_the_capped_loop_once_each(env):
    A = FakeLLM()
    out = run(writing.start(A, env))
    w = writing.state(env)
    assert out == "ready" and w["route"]["writer"] == "cydonia" and w["route"]["bible"] == "light" and w["route"]["review_rounds"] == 2
    assert A.counts["review1"] == 1 and A.counts["review2"] == 1 and A.counts["writer_draft"] >= 1 and A.counts["writer_revise"] == 2   # two reviews, two revisions
    assert A.counts["final"] == 1                                                                                                         # then a single final check, no loop
    assert writing.lv(env, "script") == {"reviews": 2, "revisions": 2}                                                                    # the cap lives in project state
    sc = writing.script(env)
    assert [s["scene_id"] for s in sc["scenes"]] == [1, 2, 3] and "(revised)" in sc["scenes"][1]["text"] and "(revised)" not in sc["scenes"][2]["text"]  # only the touched scene was rewritten
    assert any(f["kind"] == "final_check" and f["scenes"] == [3] for f in sc["flags"]) and not any("nit" in f["note"] for f in sc["flags"])      # minors are not flagged
    assert (env.dir / "script/script.fountain").exists() and (env.dir / "script/scenes.json").exists() and (env.dir / "bible/bible.json").exists()
    meta = json.loads((env.dir / "script/scenes.json").read_text())
    assert meta[0]["location_id"] == "kitchen" and meta[0]["characters"] == ["character_mara", "character_tom"] and meta[0]["dialogue_lines"] == 2 and meta[0]["dialogue"][0]["speaker"] == "mara"


def test_one_model_at_a_time_batched_by_model(env):
    A = FakeLLM()
    run(writing.start(A, env))
    order = [m for i, m in enumerate(A.models_used) if i == 0 or m != A.models_used[i - 1]]
    assert order[0] == "qwen" and order.count("hf.co/TheDrummer/Cydonia-24B-v4.3-GGUF:Q5_K_M") <= 3                      # not swapped on every call


def test_closed_findings_end_the_loop_early(env):
    A = FakeLLM(review2_status="fixed")
    run(writing.start(A, env))
    assert A.counts["writer_revise"] == 1 and writing.lv(env, "script")["revisions"] == 1                                # nothing open after review 2: no pointless 2nd revision


def test_structure_only_uses_qwen_alone_and_one_round(env):
    A = FakeLLM(kind="structure_only")
    run(writing.start(A, env))
    r = writing.state(env)["route"]
    assert r["writer"] == "qwen" and r["bible"] == "none" and r["review_rounds"] == 1 and not (env.dir / "bible/bible.json").exists()
    assert "hf.co/TheDrummer/Cydonia-24B-v4.3-GGUF:Q5_K_M" not in A.models_used and A.counts["review2"] == 0


def test_user_override_wins_and_missing_writer_falls_back_with_a_notice(env):
    writing.state(env)["override"] = {"writer": "qwen"}
    A = FakeLLM()
    run(writing.start(A, env))
    assert writing.state(env)["route"]["writer"] == "qwen" and writing.state(env)["route"]["overridden"]
    p2 = Store(tempfile.mkdtemp()).create("f2"); gates.init_workflow(p2); p2.data["brief"].update(premise="x"); gates.approve_gate(p2, "brief")
    run(writing.start(FakeLLM(writer_installed=False), p2))
    assert writing.state(p2)["route"]["writer"] == "qwen" and "not installed" in writing.state(p2)["route"]["note"]


def test_writer_failure_retries_then_qwen_takes_over_and_flags_it(env):
    A = FakeLLM(writer_fails=True)
    run(writing.start(A, env))
    w = writing.state(env)
    assert w["written_by_fallback"] and writing.script(env)["written_by_fallback"] and any("Qwen is writing instead" in n["msg"] for n in w["notices"])
    assert len(writing.script(env)["scenes"]) == 3


def test_no_script_needed_skips_the_stage(env):
    out = run(writing.start(FakeLLM(kind="structure_only", needs_script=False), env))
    assert out == "skipped" and env.data["stage"] == "style" and env.data["gates"]["script"] == "skipped"


def test_rewrite_with_feedback_gets_a_fresh_two_round_cap_and_hand_edits_resolve_flags(env):
    A = FakeLLM()
    run(writing.start(A, env))
    before = writing.scene_dict(env)[1]["text"]
    run(writing.rewrite(A, env, "make it warmer", [1]))
    assert "(revised)" in writing.scene_dict(env)[1]["text"] and writing.scene_dict(env)[1]["versions"][-1]["text"] != writing.scene_dict(env)[1]["text"]
    assert writing.lv(env, "script")["revisions"] <= 2 and writing.lv(env, "script")["reviews"] <= 2
    with pytest.raises(ValueError):
        writing.edit_scene(env, 3, "no heading here but long enough to pass the length check")
    writing.edit_scene(env, 3, "INT. KITCHEN - DAWN\n\nMara finally leaves.\n\nMARA\nGoodbye.")
    assert not any(3 in f["scenes"] for f in writing.script(env)["flags"]) and writing.scene_dict(env)[3]["edited_by_user"]


def test_approve_script_moves_to_style_and_marks_scenes_approved(env):
    run(writing.start(FakeLLM(), env))
    assert writing.approve_script(env) == "voices" and env.data["gates"]["script"] and env.data["gates"]["voices"] is None     # the script has dialogue: voices are chosen next
    assert all(m["status"] == "approved" for m in json.loads((env.dir / "script/scenes.json").read_text()))


def test_feature_pauses_at_the_treatment_then_writes_by_sequence_with_a_ledger(env):
    A = FakeLLM(kind="feature")
    assert run(writing.start(A, env)) == "treatment"
    w = writing.state(env)
    assert w["status"] == "awaiting_treatment" and "lighthouse" in w["feature"]["treatment"] and not writing.script(env)["scenes"]
    assert w["route"]["bible"] == "full" and w["estimate"]["seconds"] > 0
    assert run(writing.continue_feature(A, env, lambda *a, **k: None)) == "ready"
    assert len(writing.script(env)["scenes"]) == 4 and len(env.data["ledger"]) == 4 and (env.dir / "bible/ledger.json").exists()
    assert {"outline", "scene_list", "sequence_1", "sequence_2"} <= set(w["levels"]) and all(v["reviews"] <= 2 and v["revisions"] <= 2 for v in w["levels"].values())


def test_link_shots_fills_missing_scene_ids_and_never_goes_backwards(env):
    from orchestrator.store import new_shot
    run(writing.start(FakeLLM(), env))
    sc = writing.script(env)
    shots = []
    for i, sid in enumerate([1, 1, None, None, 2, None], 1):
        s = new_shot(i, keyframe_prompt=f"shot {i}")
        if sid: s["scene_id"] = sid
        shots.append(s)
    env.data["shots"] = shots

    class L(FakeLLM):
        def answer(self, model, msgs, kw):
            if "assignments" in (kw.get("fmt") or {}).get("properties", {}):
                return json.dumps({"assignments": [{"shot_id": "s03", "scene_id": 1}, {"shot_id": "s04", "scene_id": 1}, {"shot_id": "s06", "scene_id": 99}]})   # 99 is not a scene: ignored
            return super().answer(model, msgs, kw)
    n = run(writing.link_shots(L(), env))
    assert n == 3 and [s["scene_id"] for s in env.data["shots"]] == [1, 1, 1, 1, 2, 2]           # s06 inherits from the shot before it
    assert run(writing.link_shots(L(), env)) == 0                                                  # nothing missing: no model call needed
