"""Replace a generated image with the user's own."""
import io, os, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from orchestrator import server, uploads as U, refboard
from orchestrator.store import Store, new_shot, new_entity


def png(size=(300, 200), color=(10, 120, 200), mode="RGB", fmt="PNG"):
    b = io.BytesIO()
    Image.new(mode, size, color).save(b, fmt)
    return b.getvalue()


def project():
    p = Store(tempfile.mkdtemp()).create("t")
    p.set_aspect("16:9")
    e = new_entity("e1", "character", "Mom", "a mom")
    p.data["entities"] = [e]
    s1, s2 = new_shot(1, entities=["e1"], keyframe_prompt="Mom"), new_shot(2, kind="image")
    p.data["shots"] = [s1, s2]
    return p, e, s1, s2


def test_normalise_makes_a_clean_rgb_png_and_a_thumbnail_and_refuses_what_is_not_a_picture(tmp_path):
    d = tmp_path / "x" / "a.png"
    assert U.normalise(png((400, 100), (1, 2, 3), "RGBA"), d) == (400, 100) and Image.open(d).mode == "RGB" and (tmp_path / "x" / "a_thumb.jpg").exists()
    rgba = Image.new("RGBA", (8, 8), (255, 0, 0, 0))                       # fully transparent: becomes white, not black
    b = io.BytesIO(); rgba.save(b, "PNG")
    U.normalise(b.getvalue(), d)
    assert Image.open(d).getpixel((1, 1)) == (255, 255, 255)
    assert U.normalise(png((1000, 500)), d, (320, 180)) == (320, 180) and Image.open(d).size == (320, 180)            # centre-cropped to the frame
    assert U.normalise(png((4000, 1000)), d) == (2560, 640)                                                         # very large ones are reduced
    assert U.normalise(png(fmt="JPEG"), d) == (300, 200)
    with pytest.raises(ValueError, match="could not be read as a picture"):
        U.normalise(b"not a picture at all", d)
    with pytest.raises(ValueError, match="limit"):
        U.normalise(b"x" * (U.MAX_BYTES + 1), d)


def test_a_replaced_reference_is_one_more_option_chosen_at_once_and_the_old_ones_stay():
    p, e, s1, s2 = project()
    refboard.candidates(e).append({"id": "e1_c1", "n": 1, "file": "entities/e1/c1.png", "thumb": None, "prompt": "p", "seed": 1, "model": "m", "loras": [], "review": None, "flagged": False})
    refboard.choose(p, "e1", "e1_c1")
    res = U.replace_reference(p, "e1", png(), "mom.jpg", confirm=False)
    assert res["ok"] and res["candidate"] == "e1_c2" and res["file"] == "entities/e1/upload_2.png"
    cs = refboard.candidates(e)
    assert [c["id"] for c in cs] == ["e1_c1", "e1_c2"] and cs[1]["uploaded"] and cs[1]["kind"] == "upload" and cs[0]["file"] == "entities/e1/c1.png"
    assert e["chosen"] == "e1_c2" and p.final_file(e, "keyframe") == "entities/e1/upload_2.png" and e["stages"]["keyframe"]["status"] == "done"
    assert (p.dir / "entities/e1/upload_2.png").exists() and (p.dir / "entities/e1/upload_2_thumb.jpg").exists()
    refboard.choose(p, "e1", "e1_c1")                                                                               # the old option can be chosen back
    assert p.final_file(e, "keyframe") == "entities/e1/c1.png"


def test_replacing_a_reference_that_finished_shots_use_asks_first_and_then_redoes_only_those():
    p, e, s1, s2 = project()
    for s in (s1,):
        s["stages"]["keyframe"].update(status="done", attempts=[{"n": 1, "file": "shots/s01/keyframe_a1.png"}], selected=0)
        s["stages"]["video"].update(status="done", attempts=[{"n": 1, "file": "shots/s01/video_a1.mp4"}], selected=0)
    first = U.replace_reference(p, "e1", png(), "mom.png", confirm=False)
    assert first["requires_confirmation"] and {a["shot"] for a in first["plan"]["stale"]} == {"s01"} and not refboard.candidates(e)          # nothing changed yet
    done = U.replace_reference(p, "e1", png(), "mom.png", confirm=True)
    assert done["ok"] and "kf_s01" in done["stale"] and s1["stages"]["keyframe"]["status"] == "pending" and s1["stages"]["video"]["status"] == "pending"
    assert len(s1["stages"]["keyframe"]["attempts"]) == 1                                                                                          # the old versions are kept
    q, e2, t1, t2 = project()                                                                                                                      # nothing drawn yet: nothing to ask
    assert U.replace_reference(q, "e1", png(), "m.png", confirm=False)["ok"]


def test_a_reference_that_is_already_your_own_uploaded_picture_cannot_be_replaced_this_way():
    p, e, *_ = project()
    e["user_asset"] = "img2"
    with pytest.raises(ValueError, match="already IS a picture you uploaded"):
        U.replace_reference(p, "e1", png(), "x.png", True)
    with pytest.raises(KeyError):
        U.replace_reference(p, "nope", png(), "x.png", True)


def test_a_replaced_keyframe_is_cropped_to_the_frame_selected_and_not_sent_to_the_critic():
    p, e, s1, s2 = project()
    res = U.replace_keyframe(p, "s01", png((1000, 1000)), "mine.png", confirm=False)
    st = s1["stages"]["keyframe"]
    assert res["ok"] and res["attempt"] == 1 and st["selected"] == 0 and st["status"] == "done" and not st["unresolved"]
    assert Image.open(p.dir / res["file"]).size == p.canvas()
    a = st["attempts"][0]
    assert a["uploaded"] and a["workflow"] == "upload" and a["review"]["skipped"] and "not checked by the critic" in a["review"]["issues"][0] and a["prompt"].startswith("(your own picture: mine.png")
    res = U.replace_keyframe(p, "s01", png((640, 360)), "b.png", True, crop=False)                                 # crop=False keeps the picture's own size
    assert Image.open(p.dir / res["file"]).size == (640, 360) and st["selected"] == 1 and len(st["attempts"]) == 2


def test_a_replaced_keyframe_with_a_finished_clip_asks_then_redoes_only_the_clip():
    p, e, s1, s2 = project()
    s1["stages"]["keyframe"].update(status="done", attempts=[{"n": 1, "file": "shots/s01/keyframe_a1.png"}], selected=0)
    s1["stages"]["video"].update(status="done", attempts=[{"n": 1, "file": "shots/s01/video_a1.mp4"}], selected=0)
    first = U.replace_keyframe(p, "s01", png(), "x.png", False)
    assert first["requires_confirmation"] and [a["id"] for a in first["plan"]["stale"]] == ["clip_s01"] and len(s1["stages"]["keyframe"]["attempts"]) == 1
    done = U.replace_keyframe(p, "s01", png(), "x.png", True)
    assert done["ok"] and s1["stages"]["keyframe"]["status"] == "done" and s1["stages"]["keyframe"]["selected"] == 1                  # the keyframe is final
    assert s1["stages"]["video"]["status"] == "pending" and len(s1["stages"]["video"]["attempts"]) == 1                                # the clip is redone; the old one is kept
    # a still-image shot has no clip: nothing to ask
    assert U.replace_keyframe(p, "s02", png(), "y.png", False)["ok"]


def test_the_endpoints_take_a_file_and_return_the_confirmation_plan_as_409(tmp_path):
    os.environ["ORCH_PROJECTS"] = str(tmp_path)
    api = server.create_app(); A = api.state.orch
    A.store.root = Path(tmp_path)
    c = TestClient(api)
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    p = A.store.get(pid)
    p.data["entities"] = [new_entity("e1", "character", "Mom", "a mom")]
    p.data["shots"] = [new_shot(1, entities=["e1"])]
    p.save()
    r = c.post(f"/api/projects/{pid}/shots/s01/keyframe/upload", files={"file": ("k.png", png((900, 900)), "image/png")})
    assert r.status_code == 200 and r.json()["ok"] and A.store.get(pid).shot("s01")["stages"]["keyframe"]["selected"] == 0
    r = c.post(f"/api/projects/{pid}/references/e1/upload", files={"file": ("m.png", png(), "image/png")})
    assert r.status_code == 409 and r.json()["detail"]["plan"]["images"] == 1                                       # s01 was drawn (with the old reference): ask first
    r = c.post(f"/api/projects/{pid}/references/e1/upload", files={"file": ("m.png", png(), "image/png")}, data={"confirm": "true"})
    assert r.status_code == 200 and r.json()["candidate"] == "e1_c1"
    s = A.store.get(pid).shot("s01")
    s["stages"]["video"].update(status="done", attempts=[{"n": 1, "file": "v.mp4"}], selected=0)
    r = c.post(f"/api/projects/{pid}/shots/s01/keyframe/upload", files={"file": ("k2.png", png(), "image/png")})
    assert r.status_code == 409 and r.json()["detail"]["requires_confirmation"] and r.json()["detail"]["plan"]["clips"] == 1
    r = c.post(f"/api/projects/{pid}/shots/s01/keyframe/upload", files={"file": ("k2.png", png(), "image/png")}, data={"confirm": "true"})
    assert r.status_code == 200 and r.json()["attempt"] == 2
    assert c.post(f"/api/projects/{pid}/shots/s01/keyframe/upload", files={"file": ("bad.png", b"nope", "image/png")}, data={"confirm": "true"}).status_code == 400
    assert c.post(f"/api/projects/{pid}/shots/s99/keyframe/upload", files={"file": ("k.png", png(), "image/png")}).status_code == 404
    assert c.post(f"/api/projects/{pid}/references/zz/upload", files={"file": ("k.png", png(), "image/png")}).status_code == 404
