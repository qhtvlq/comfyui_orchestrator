"""Video straight from the reference images (Ingredients IC-LoRA): sheet, prompt, no keyframe."""
import asyncio, json, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
from PIL import Image
from orchestrator import continuity, ingredients as ING
from orchestrator.store import Store, new_shot, new_entity
from orchestrator.workflows import Workflow

ROOT = Path(__file__).resolve().parent.parent


def project(n_chars=1, with_loc=True, with_prop=True):
    p = Store(tempfile.mkdtemp()).create("t")
    p.set_aspect("16:9")
    ents = []
    for i in range(n_chars):
        ents.append(("character", f"Mom{i}", (832, 1216)))
    if with_loc:
        ents.append(("location", "Kitchen", (1280, 704)))
    if with_prop:
        ents.append(("prop", "Cereal Box", (1024, 1024)))
    p.data["entities"] = []
    for i, (t, name, sz) in enumerate(ents, 1):
        e = new_entity(f"e{i}", t, name, f"a {name}. extra detail")
        rel = f"entities/e{i}/ref.png"
        (p.dir / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", sz, (40 * i, 90, 160)).save(p.dir / rel)
        e["stages"]["keyframe"].update(status="done", selected=0, attempts=[{"file": rel}])
        p.data["entities"].append(e)
    s = new_shot(1, entities=[e["id"] for e in p.data["entities"]], motion_prompt="Mom pours cereal", continuity="ingredients")
    p.data["shots"] = [s]
    return p, s


def test_frames_are_8n_plus_1_and_capped_and_the_size_is_near_the_trained_one():
    assert ING.frames_for(5) == 121 and ING.frames_for(2) == 49 and ING.frames_for(30) == ING.frames_for(6) == 145
    assert all((ING.frames_for(s) - 1) % 8 == 0 for s in (2.3, 3.7, 5.5))
    w, h = ING.size_for((1280, 704))
    assert (w % 64, h % 64) == (0, 0) and abs(w * h - 768 * 448) < 0.15 * 768 * 448 and w > h
    w, h = ING.size_for((704, 1280))
    assert h > w


def test_the_sheet_holds_every_picture_whole_on_black_with_important_ones_larger(tmp_path):
    p, s = project(2)
    items = ING.panels(p, s)
    assert [i["type"] for i in items] == ["character", "character", "location", "prop"]
    size = (768, 448)
    placed = ING.compose(p, items, size, tmp_path / "sheet.png")
    im = Image.open(tmp_path / "sheet.png")
    assert im.size == size and im.getpixel((0, 0)) == (0, 0, 0)
    area = {i["type"] + i["name"]: i["rect"][2] * i["rect"][3] for i in placed}
    assert area["characterMom0"] > area["propCereal Box"] and len(placed) == 4
    rects = [i["rect"] for i in placed]
    for a in range(len(rects)):                         # no two panels overlap
        for b in range(a + 1, len(rects)):
            ax, ay, aw, ah = rects[a]; bx, by, bw, bh = rects[b]
            assert ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay
    assert all(r[0] + r[2] <= size[0] and r[1] + r[3] <= size[1] for r in rects)


def test_the_prompt_uses_the_models_two_part_form_and_names_every_panel():
    p, s = project()
    placed = ING.compose(p, ING.panels(p, s), (768, 448), Path(tempfile.mkdtemp()) / "s.png")
    t = ING.prompt_for(placed, (768, 448), "Mom pours cereal into a bowl.")
    assert t.startswith("Reference sheet: ") and "Generated video: Mom pours cereal into a bowl." in t
    assert "Mom0 (character)" in t and "Kitchen (location)" in t and "Cereal Box (prop)" in t


def test_a_shot_with_no_reference_pictures_or_too_long_is_a_problem():
    class A:
        workflows = type("W", (), {"items": {ING.WORKFLOW: type("F", (), {"problems": []})()}})()
    p, s = project()
    assert ING.problems(A, p, s) == []
    s["duration"] = 9
    assert "longer than an Ingredients clip" in ING.problems(A, p, s)[0]
    s["duration"], s["entities"] = 4, []
    assert "at least one" in ING.problems(A, p, s)[0]


def test_the_workflow_loads_and_fills_the_frame_count_everywhere_it_is_used():
    api = json.load(open(ROOT / "workflows/ltx25_ingredients.json"))
    meta = json.load(open(ROOT / "workflows/ltx25_ingredients.meta.json"))
    for k, n in api.items():                           # every link points at a node that exists
        for v in n["inputs"].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                assert v[0] in api, (k, v)
    g = Workflow("ltx25_ingredients", api, meta).fill({"sheet": "x.png", "prompt": "P", "width": 768, "height": 448, "frames": 97, "seed": 5})
    assert g["latent"]["inputs"]["length"] == g["aud"]["inputs"]["frames_number"] == g["repeat"]["inputs"]["amount"] == 97
    assert g["sheet"]["inputs"]["image"] == "x.png" and g["pos"]["inputs"]["text"] == "P" and g["noise"]["inputs"]["noise_seed"] == 5
    assert "ingredients" in g["lora"]["inputs"]["lora_name"] and g["guide"]["inputs"]["image"] == ["repeat", 0]


def test_an_ingredients_shot_has_no_keyframe_to_draw_and_switching_back_restores_it():
    p, s = project()
    assert continuity.mode(s) == "ingredients"
    continuity.sync_keyframe(p, s)
    assert s["stages"]["keyframe"]["status"] == "done" and s["stages"]["keyframe"]["skipped"] == "ingredients"
    s["continuity"] = "single"
    continuity.sync_keyframe(p, s)
    assert s["stages"]["keyframe"]["status"] == "pending" and "skipped" not in s["stages"]["keyframe"]


def test_generate_makes_the_sheet_calls_comfyui_once_and_records_the_attempt(monkeypatch):
    p, s = project()
    api = json.load(open(ROOT / "workflows/ltx25_ingredients.json"))
    meta = json.load(open(ROOT / "workflows/ltx25_ingredients.meta.json"))
    wf = Workflow("ltx25_ingredients", api, meta)
    sent = []

    class Comfy:
        async def queue(self, g):
            sent.append(g); return "pid"
        async def wait(self, pid, prog):
            return {"outputs": {"out": {"videos": [{"filename": "o.mp4"}]}}}
        async def download(self, item, dest):
            Path(dest).parent.mkdir(parents=True, exist_ok=True); Path(dest).write_bytes(b"v")
        async def free(self, *a): pass

    class App:
        workflows = type("W", (), {"items": {"ltx25_ingredients": wf}})()
        comfy = Comfy()
        runner = type("R", (), {"triage": staticmethod(lambda *a: None)})()

    class PL:
        app, uploads = App(), {}
        def __init__(self): self.p = p; self.events = []
        def set_status(self, shot, stage, status): shot["stages"][stage]["status"] = status
        def emit(self, *a, **k): self.events.append(a)
        def log(self, *a, **k): pass
        async def _upload(self, path): return "up/" + Path(path).name
    from orchestrator import media
    async def thumb(*a, **k): return None
    async def probe(*a, **k): return {"duration": 5.0}
    monkeypatch.setattr(media, "make_thumb", thumb)
    monkeypatch.setattr(media, "probe", probe)
    pl = PL()
    asyncio.run(ING.generate(pl, s))
    st = s["stages"]["video"]
    assert st["status"] == "generated" and len(sent) == 1 and st["attempts"][0]["file"] == "shots/s01/video_a1.mp4"
    assert (p.dir / "shots/s01/sheet_a1.png").exists() and st["attempts"][0]["continuity"] == "ingredients" and len(st["attempts"][0]["panels"]) == 3
    assert sent[0]["sheet"]["inputs"]["image"] == "up/sheet_a1.png" and sent[0]["pos"]["inputs"]["text"].startswith("Reference sheet: ")


def test_descriptions_are_cut_at_a_word_and_the_default_strength_is_the_one_that_works():
    long = "Adult woman with disheveled shoulder-length pink hair and straight bangs, fair freckled skin, pale blue eyes with flecks of blue glitter beneath them, a black bee tattoo. More."
    t = ING._short(long)
    assert t.startswith("Adult woman") and len(t) <= 110 and not t.endswith((" a", " and", " with", " pale", ",")) and "More" not in t
    assert ING._short("A folded teal blanket.") == "A folded teal blanket"
    meta = json.load(open(ROOT / "workflows/ltx25_ingredients.meta.json"))
    assert meta["defaults"]["lora_strength"] == 1.4          # 1.0 often reproduced the sheet itself (tested on this machine)
    api = json.load(open(ROOT / "workflows/ltx25_ingredients.json"))
    assert Workflow("x", api, meta).fill({"sheet": "a.png", "prompt": "p", "frames": 97})["lora"]["inputs"]["strength_model"] == 1.4


def test_the_planner_is_given_the_ltx_prompting_and_camera_guide():
    from orchestrator import videoprompting as VP, planner
    g = VP.guide()
    for must in ("ONE flowing paragraph", "push-in", "endpoint", "low angle", "over-the-shoulder", "rack focus", "Ingredients", "jump cut", "screen direction"):
        assert must in g, must
    assert "{video_guide}" in planner.SYSTEM
    out = planner.SYSTEM.format(stage_note="", catalog="", loras="", min_s=2, max_s=10, aspect="16:9", width=1280, height=704, assets="", plan_state="", video_guide=g)
    assert "# Directing and prompting the video model" in out and "ONE flowing paragraph" in out


def test_the_minimax_h3_skill_sheet_is_part_of_what_the_planner_reads():
    from orchestrator import videoprompting as VP
    g = VP.guide()
    assert "When the shot's video model is MiniMax H3" in g and "consecutive, non-overlapping time ranges" in g and "Stable truth BEFORE action" in g
    assert "not wired into the app" in g and "continuity=h3_refs" in g and "single takes without them" in g          # what the app cannot do is stated, so Qwen does not write Image1 / Video1 tokens
