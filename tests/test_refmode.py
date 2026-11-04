"""'I will upload every reference': no style, nothing generated, clips straight from the user's pictures."""
import os, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from fastapi.testclient import TestClient
from orchestrator import server, gates, refmode, autogate
from orchestrator.store import new_shot, new_entity


def make(tmp_path):
    os.environ["ORCH_PROJECTS"] = str(tmp_path)
    api = server.create_app(); A = api.state.orch
    A.store.root = Path(tmp_path)
    c = TestClient(api)
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    p = A.store.get(pid)
    gates.init_workflow(p)
    return A, c, p


def add_picture(p, aid, name):
    f = p.dir / "assets" / name
    f.parent.mkdir(exist_ok=True, parents=True)
    f.write_bytes(b"x")
    p.data["assets"].append({"id": aid, "kind": "image", "name": name, "path": f"assets/{name}", "role": "reference"})


def jobs(p):
    return [j["kind"] for j in gates.JobLog(p.dir).load()]


def test_the_style_step_is_skipped_and_the_storyboard_drafted_instead(tmp_path):
    A, c, p = make(tmp_path)
    p.data["stage"] = "voices"
    p.data["gates"].update(brief=1.0, script="skipped")
    refmode.set_mode(A, p, "uploaded")
    assert refmode.is_uploaded(p) and p.data["stage"] == "voices"          # not reached yet: only the setting changes
    refmode.proceed_to_style(A, p)
    assert p.data["stage"] == "references" and p.data["gates"]["style"] == "skipped" and jobs(p) == ["storyboard_draft"]


def test_switching_at_the_style_step_skips_it_and_switching_back_reopens_it(tmp_path):
    A, c, p = make(tmp_path)
    p.data["stage"] = "style"
    p.data["gates"].update(brief=1.0, script="skipped", voices="skipped")
    refmode.set_mode(A, p, "uploaded")
    assert p.data["stage"] == "references" and p.data["gates"]["style"] == "skipped"
    refmode.set_mode(A, p, "generate")
    assert p.data["stage"] == "style" and p.data["gates"]["style"] is None and "styles_initial" in jobs(p)


def test_it_cannot_be_switched_once_pictures_were_drawn(tmp_path):
    A, c, p = make(tmp_path)
    p.data["stage"] = "keyframes"
    with pytest.raises(ValueError, match="already past"):
        refmode.set_mode(A, p, "uploaded")
    p.data["stage"] = "references"
    e = new_entity("e1", "character", "Mom", "a mom")
    e["stages"]["keyframe"]["attempts"] = [{"file": "entities/e1/a.png"}]
    p.data["entities"] = [e]
    with pytest.raises(ValueError, match="already been generated"):
        refmode.set_mode(A, p, "uploaded")


def test_pictures_are_matched_by_file_name_without_guessing(tmp_path):
    A, c, p = make(tmp_path)
    p.data["entities"] = [new_entity("e1", "character", "Young Boy", "a boy"), new_entity("e2", "prop", "Cereal Box", "a box"), new_entity("e3", "location", "Kitchen", "a kitchen")]
    add_picture(p, "img1", "young_boy_face.png"); add_picture(p, "img2", "cereal-box.jpg"); add_picture(p, "img3", "IMG_2231.png")
    assert refmode.suggest(p) == {"e1": "img1", "e2": "img2"}                 # the kitchen has no clear match: left for the user
    p.data["assets"][2]["role"] = "style"
    assert refmode.pictures(p) and all(a["role"] != "style" for a in refmode.pictures(p))


def test_approving_checks_everything_first_then_makes_every_shot_an_ingredients_shot_and_goes_to_clips(tmp_path):
    A, c, p = make(tmp_path)
    p.data["stage"] = "references"
    p.data["gates"].update(brief=1.0, script="skipped", voices="skipped", style="skipped")
    p.data["references_mode"] = "uploaded"
    p.data["entities"] = [new_entity("e1", "character", "Mom", "a mom"), new_entity("e2", "location", "Kitchen", "a kitchen")]
    p.data["shots"] = [new_shot(1, entities=["e1", "e2"], kind="image", duration=4), new_shot(2, entities=["e1"], duration=5)]
    add_picture(p, "img1", "mom.png"); add_picture(p, "img2", "kitchen.png")
    p.save()
    r = c.post(f"/api/projects/{p.id}/gate/references/approve")
    assert r.status_code == 400 and "Mom, Kitchen" in r.json()["detail"] and A.store.get(p.id).data["stage"] == "references"      # nothing happened
    assert c.put(f"/api/projects/{p.id}/entities/e1/asset", json={"asset_id": "img1"}).status_code == 200
    assert c.put(f"/api/projects/{p.id}/entities/e2/asset", json={"asset_id": "img2"}).status_code == 200
    A.store.get(p.id).data["shots"][1]["duration"] = 9
    assert c.post(f"/api/projects/{p.id}/gate/references/approve").status_code == 400 and "split" in c.post(f"/api/projects/{p.id}/gate/references/approve").json()["detail"]
    q = A.store.get(p.id); q.data["shots"][1]["duration"] = 5; q.save()
    assert c.post(f"/api/projects/{p.id}/gate/references/approve").status_code == 200
    q = A.store.get(p.id)
    assert q.data["stage"] == "clips" and [s["continuity"] for s in q.data["shots"]] == ["ingredients", "ingredients"] and q.data["shots"][0]["kind"] == "video"
    assert all(s["stages"]["keyframe"]["status"] == "done" for s in q.data["shots"])
    assert jobs(q) == ["clips"]                                                # no reconcile, no keyframes


def test_the_timer_waits_for_your_pictures_and_then_offers_to_approve(tmp_path):
    A, c, p = make(tmp_path)
    p.data["stage"] = "references"
    p.data["gates"].update(brief=1.0, script="skipped", voices="skipped", style="skipped")
    p.data["references_mode"] = "uploaded"
    p.data["entities"] = [new_entity("e1", "character", "Mom", "a mom")]
    p.data["shots"] = [new_shot(1, entities=["e1"])]
    p.data["messages"] = [{"role": "user", "content": "hi"}]
    assert autogate.waiting_on(A, p) is None
    add_picture(p, "img1", "mom.png")
    refmode.assign(A, p, "e1", "img1")
    assert autogate.waiting_on(A, p)["action"] == "gate:references"


def test_the_assistant_tool_and_the_mode_in_the_workflow_state(tmp_path):
    A, c, p = make(tmp_path)
    txt, ev = A.planner.run_tool(p, "set_reference_mode", {"mode": "uploaded"})
    assert ev == {"references_mode": "uploaded"} and c.get(f"/api/projects/{p.id}/workflow").json()["references_mode"] == "uploaded"
    assert "set_reference_mode" in [t["function"]["name"] for t in A.planner.tools_for(A.store.get(p.id))]
    assert A.planner.run_tool(p, "set_reference_mode", {"mode": "nope"})[0].startswith("error")


def test_lipsync_shots_become_ordinary_clips_instead_of_blocking_the_approval(tmp_path):
    A, c, p = make(tmp_path)
    p.data["references_mode"] = "uploaded"
    p.data["entities"] = [new_entity("e1", "character", "Mom", "a mom")]
    add_picture(p, "img1", "mom.png")
    p.data["entities"][0]["user_asset"] = "img1"
    p.data["shots"] = [new_shot(1, entities=["e1"], kind="lipsync", duration=3.4, audio_start=16.5, audio_end=19.9), new_shot(2, entities=["e1"], duration=3)]
    notes = refmode.prepare_for_clips(p)
    s1 = p.data["shots"][0]
    assert s1["kind"] == "video" and s1["continuity"] == "ingredients" and (s1["audio_start"], s1["audio_end"]) == (16.5, 19.9)      # still cut to the same place in the song
    assert any("lip-sync" in n and "s01" in n for n in notes)


def test_the_storyboard_shows_a_reference_sheet_built_from_the_items_of_the_shot(tmp_path):
    from PIL import Image
    A, c, p = make(tmp_path)
    p.data["references_mode"] = "uploaded"
    p.data["entities"] = [new_entity("e1", "character", "Mom", "a mom"), new_entity("e2", "prop", "Cereal Box", "a box"), new_entity("e3", "location", "Kitchen", "a kitchen")]
    for i, (name, aid) in enumerate([("mom.png", "img1"), ("box.png", "img2")], 1):
        f = p.dir / "assets" / name
        f.parent.mkdir(exist_ok=True, parents=True)
        Image.new("RGB", (300, 400), (30 * i, 80, 140)).save(f)
        p.data["assets"].append({"id": aid, "kind": "image", "name": name, "path": f"assets/{name}", "role": "reference"})
        p.data["entities"][i - 1]["user_asset"] = aid
    p.data["shots"] = [new_shot(1, entities=["e1", "e2", "e3"], motion_prompt="Mom pours cereal", continuity="ingredients")]
    p.save()
    r = c.post(f"/api/projects/{p.id}/shots/s01/sheet")
    d = r.json()
    assert r.status_code == 200 and d["file"] == "shots/s01/sheet_preview.png" and [x["name"] for x in d["panels"]] == ["Mom", "Cereal Box"] and d["missing"] == ["Kitchen"]
    assert d["prompt"].startswith("Reference sheet: ") and "Generated video: Mom pours cereal" in d["prompt"]
    assert Image.open(p.dir / d["file"]).size == tuple(d["size"]) and c.post(f"/api/projects/{p.id}/shots/s99/sheet").status_code == 404


def test_a_picture_chosen_as_a_keyframe_takes_the_shot_out_of_ingredients_mode_and_survives_the_approval(tmp_path):
    from PIL import Image
    A, c, p = make(tmp_path)
    p.data["stage"] = "references"
    p.data["gates"].update(brief=1.0, script="skipped", voices="skipped", style="skipped")
    p.data["references_mode"] = "uploaded"
    for aid, name in (("img1", "mom.png"), ("img2", "diner.png")):
        f = p.dir / "assets" / name
        f.parent.mkdir(exist_ok=True, parents=True)
        Image.new("RGB", (640, 360), (90, 60, 30)).save(f)
        p.data["assets"].append({"id": aid, "kind": "image", "name": name, "path": f"assets/{name}", "role": "reference"})
    p.data["entities"] = [new_entity("e1", "character", "Mom", "a mom", user_asset="img1")]
    p.data["shots"] = [new_shot(1, entities=["e1"], continuity="ingredients"), new_shot(2, entities=["e1"], continuity="ingredients")]
    p.save()
    # through the assistant's tool
    txt, ev = A.planner.run_tool(p, "use_asset_as_keyframe", {"shot_id": "s01", "asset_id": "img2"})
    s1 = p.data["shots"][0]
    assert ev["shot"] == "s01" and s1["continuity"] == "single" and s1["stages"]["keyframe"]["status"] == "done" and s1["stages"]["keyframe"]["attempts"][0]["file"].endswith(".png")
    assert (p.dir / s1["stages"]["keyframe"]["attempts"][0]["file"]).exists() and "skipped" not in s1["stages"]["keyframe"]
    assert A.planner.run_tool(p, "use_asset_as_keyframe", {"shot_id": "s01", "asset_id": "nope"})[0].startswith("error")
    # the approval keeps it: only the other shot becomes an ingredients shot
    assert c.post(f"/api/projects/{p.id}/gate/references/approve").status_code == 200
    q = A.store.get(p.id)
    assert [s["continuity"] for s in q.data["shots"]] == ["single", "ingredients"] and q.data["shots"][0]["stages"]["keyframe"]["attempts"]
    # the endpoint, and the upload path, do the same for another shot
    r = c.post(f"/api/projects/{p.id}/shots/s02/keyframe/from_asset", json={"asset_id": "img2", "confirm": True})
    assert r.status_code == 200 and A.store.get(p.id).data["shots"][1]["continuity"] == "single"


def test_a_project_whose_every_reference_is_the_users_own_picture_is_not_left_waiting(tmp_path):
    """Seen live: all 11 references were uploaded pictures, nothing was drawn, so the timer found nothing to do and 'Generate' did nothing for hours."""
    A, c, p = make(tmp_path)
    p.data["stage"] = "references"
    p.data["gates"].update(brief=1.0, script="skipped", voices="skipped", style=2.0)
    p.data["messages"] = [{"role": "user", "content": "go"}]
    for i, aid in enumerate(("img1", "img2"), 1):
        add_picture(p, aid, f"p{i}.png")
    p.data["entities"] = [new_entity("e1", "character", "Mom", "a mom", user_asset="img1"), new_entity("e2", "location", "Hall", "a hall", user_asset="img2")]
    p.data["shots"] = [new_shot(1, entities=["e1", "e2"], continuity="h3_refs", duration=5), new_shot(2, entities=["e1"], continuity="h3_refs", duration=5)]
    p.data["shots"][1]["stages"]["keyframe"]["status"] = "pending"          # a shot edited since: its (unused) keyframe slot was reset
    p.save()
    sit = autogate.waiting_on(A, p)
    assert sit and sit["action"] == "refs_choose_all" and "approve the references" in sit["summary"]
    assert refmode.straight_to_clips(p) and not refmode.is_uploaded(p)
    assert c.post(f"/api/projects/{p.id}/gate/references/approve").status_code == 200
    q = A.store.get(p.id)
    assert q.data["stage"] == "clips" and jobs(q) == ["clips"] and all(s["stages"]["keyframe"]["status"] == "done" for s in q.data["shots"])
