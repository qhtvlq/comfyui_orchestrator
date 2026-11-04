"""MiniMax H3 straight from reference pictures (ref2va): numbered <Picture N> references, no keyframe."""
import asyncio, json, os, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
from PIL import Image
from fastapi.testclient import TestClient
from orchestrator import server, h3refs as H, continuity, refmode
from orchestrator.store import Store, new_shot, new_entity
from orchestrator.workflows import Workflow

ROOT = Path(__file__).resolve().parent.parent


def wf():
    return Workflow("h3_ref2va", json.load(open(ROOT / "workflows/h3_ref2va.json")), json.load(open(ROOT / "workflows/h3_ref2va.meta.json")))


def project(n_props=1, n_chars=1):
    p = Store(tempfile.mkdtemp()).create("t")
    p.set_aspect("16:9")
    ents = [("character", f"Mom{i}") for i in range(n_chars)] + [("location", "Kitchen")] + [("prop", f"Box{i}") for i in range(n_props)]
    p.data["entities"] = []
    for i, (t, name) in enumerate(ents, 1):
        e = new_entity(f"e{i}", t, name, f"a {name}. detail")
        rel = f"entities/e{i}/r.png"
        (p.dir / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (400, 300), (30 * i, 90, 160)).save(p.dir / rel)
        e["stages"]["keyframe"].update(status="done", selected=0, attempts=[{"file": rel}])
        p.data["entities"].append(e)
    s = new_shot(1, entities=[e["id"] for e in p.data["entities"]], motion_prompt="Mom0 pours cereal", continuity="h3_refs", duration=6)
    p.data["shots"] = [s]
    return p, s


def test_the_workflow_is_structurally_valid_and_only_the_model_files_are_missing_here():
    api = json.load(open(ROOT / "workflows/h3_ref2va.json"))
    for k, n in api.items():
        for v in n["inputs"].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                assert v[0] in api, (k, v)
    assert api["10"]["class_type"] == "MiniMaxH3ReferenceToVideo" and "ref2va" in api["2"]["inputs"]["unet_name"]


def test_frames_are_on_the_17k_plus_5_grid_and_the_size_is_about_point_six_megapixels():
    assert H.frames_for(5) == 124 and H.frames_for(15) == 362 and H.frames_for(2) == 124            # below the trained range: made at 5 s
    assert all((H.frames_for(s) - 5) % 17 == 0 for s in (5, 6.3, 9, 12.5, 15))
    w, h = H.size_for((1280, 704))
    assert w % 32 == 0 and h % 32 == 0 and 0.5e6 < w * h < 0.7e6


def test_the_prompt_tags_every_picture_in_order_with_one_job_and_an_exclusion():
    p, s = project(n_props=2)
    items = H.panels(p, s)
    assert [i["type"] for i in items] == ["character", "location", "prop", "prop"]
    t = H.prompt_for(items, "Mom0 pours cereal into a bowl.")
    assert t.startswith("[REFERENCE USE]\n<Picture 1> defines Mom0's face, hair, body and wardrobe only. Ignore its background and pose.")
    assert "<Picture 2> defines the setting of Kitchen" in t and "<Picture 4> defines the Box1" in t and "[SCENE]\nMom0 pours cereal into a bowl." in t and "[NEGATIVES]" in t


def test_one_load_image_per_reference_is_wired_into_ref_images_from_zero():
    g = H.build_graph(wf(), ["a.png", "b.png", "c.png"], {"prompt": "P", "width": 960, "height": 544, "duration": 6.0, "seed": 3})
    node = g["10"]["inputs"]
    assert [k for k in node if k.startswith("ref_images.")] == ["ref_images.ref_image_0", "ref_images.ref_image_1", "ref_images.ref_image_2"]
    assert g[node["ref_images.ref_image_2"][0]]["inputs"]["image"] == "c.png" and "20" not in g and node["prompt"] == "P"
    assert g["8"]["inputs"]["value"] == 6.0


def test_problems_and_the_route_choice():
    class A:
        workflows = type("W", (), {"items": {"h3_ref2va": type("F", (), {"problems": []})()}})()
    p, s = project()
    assert H.problems(A, p, s) == []
    s["duration"] = 20
    assert "longer than a MiniMax H3 clip" in H.problems(A, p, s)[0]
    p2, s2 = project(n_props=9)
    assert any("more than 9" in x for x in H.problems(A, p2, s2)) and len(H.panels(p2, s2)) == 9
    p.data["settings"]["video_family"] = None
    assert refmode.route_for(p, s, "ltx25") == "ingredients" and refmode.route_for(p, s, "minimax_h3") == "h3_refs"
    p.data["settings"]["video_family"] = "minimax_h3"
    assert refmode.route_for(p, s, "ltx25") == "h3_refs"
    p.data["settings"]["video_family"] = "ltx25"
    s["video_family"] = "minimax_h3"
    assert refmode.route_for(p, s, "ltx25") == "h3_refs"


def test_an_h3_references_shot_has_no_keyframe_and_the_preview_lists_numbered_pictures(tmp_path):
    p, s = project()
    continuity.sync_keyframe(p, s)
    assert continuity.keyless(s) and s["stages"]["keyframe"]["skipped"] == "h3_refs"
    os.environ["ORCH_PROJECTS"] = str(tmp_path)
    api = server.create_app(); A = api.state.orch
    A.store.root = Path(tmp_path)
    c = TestClient(api)
    pid = c.post("/api/projects", json={"title": "t"}).json()["id"]
    q = A.store.get(pid)
    for e in p.data["entities"]:
        (q.dir / e["stages"]["keyframe"]["attempts"][0]["file"]).parent.mkdir(parents=True, exist_ok=True)
        (q.dir / e["stages"]["keyframe"]["attempts"][0]["file"]).write_bytes((p.dir / e["stages"]["keyframe"]["attempts"][0]["file"]).read_bytes())
    q.data["entities"], q.data["shots"] = p.data["entities"], p.data["shots"]
    q.save()
    d = c.post(f"/api/projects/{pid}/shots/s01/sheet").json()
    assert d["kind"] == "pictures" and [x["n"] for x in d["panels"]] == [1, 2, 3] and d["prompt"].startswith("[REFERENCE USE]")


def test_generate_uploads_each_picture_queues_one_job_and_records_the_numbered_references(monkeypatch):
    p, s = project()
    sent = []

    class Comfy:
        async def queue(self, g):
            sent.append(g); return "pid"
        async def wait(self, pid, prog):
            return {"outputs": {"19": {"videos": [{"filename": "o.mp4"}]}}}
        async def download(self, item, dest):
            Path(dest).parent.mkdir(parents=True, exist_ok=True); Path(dest).write_bytes(b"v")
        async def free(self, *a): pass

    class App:
        workflows = type("W", (), {"items": {"h3_ref2va": wf()}})()
        comfy = Comfy()
        runner = type("R", (), {"triage": staticmethod(lambda *a: None)})()
    App.workflows.items["h3_ref2va"].problems = []

    class PL:
        app = App()
        def __init__(self): self.p = p
        def set_status(self, shot, stage, status): shot["stages"][stage]["status"] = status
        def emit(self, *a, **k): pass
        def log(self, *a, **k): pass
        async def _upload(self, path): return "up/" + Path(path).parent.name + ".png"
    from orchestrator import media
    async def thumb(*a, **k): return None
    async def probe(*a, **k): return {"duration": 6.0}
    monkeypatch.setattr(media, "make_thumb", thumb)
    monkeypatch.setattr(media, "probe", probe)
    asyncio.run(H.generate(PL(), s))
    st = s["stages"]["video"]
    node = sent[0]["10"]["inputs"]
    assert st["status"] == "generated" and len(sent) == 1 and st["attempts"][0]["continuity"] == "h3_refs"
    assert len([k for k in node if k.startswith("ref_images.")]) == 3 and node["prompt"].startswith("[REFERENCE USE]")
    assert st["attempts"][0]["ref_labels"][0].startswith("<Picture 1> Mom0")
