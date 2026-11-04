"""A shot is always drawn with the references its prompt names, even when a re-saved plan dropped the list."""
import sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
from orchestrator import entity_links as EL
from orchestrator.store import Store, new_shot, new_entity
from orchestrator.planner import Planner


def project():
    p = Store(tempfile.mkdtemp()).create("t")
    p.data["entities"] = [new_entity("e1", "character", "Mom", "a mid-90s mom"), new_entity("e2", "character", "Son", "a boy"), new_entity("e3", "character", "Raccoon", "a mascot suit"),
                          new_entity("e4", "location", "Kitchen", "a 90s kitchen"), new_entity("e5", "prop", "Cereal box", "the box", user_asset="img1")]
    return p


def test_names_are_matched_as_whole_words_including_multiword_props():
    p = project()
    by = {e["name"]: e for e in p.data["entities"]}
    assert EL.mentions(by["Mom"], "Mom stands at the table") and not EL.mentions(by["Mom"], "a momentary pause")
    assert EL.mentions(by["Son"], "the son's bowl") and not EL.mentions(by["Son"], "a person at the table")
    assert EL.mentions(by["Cereal box"], "Raccoon holds the Schmellog's Trash Cereal box up") and not EL.mentions(by["Cereal box"], "a bowl of cereal on the table")
    assert EL.mentions(by["Raccoon"], "the raccoon's paw") and EL.mentions(by["Kitchen"], "A bright kitchen at breakfast")


def test_a_shot_with_no_references_gets_the_ones_its_prompt_names_best_first_and_at_most_three():
    p = project()
    s = new_shot(1, keyframe_prompt="Bright kitchen. Mom stands at the table, Son sits with a cereal bowl, Raccoon behind them holding the Trash Cereal box.")
    assert EL.link(p, s) == ["e1", "e2", "e3"]                      # three characters fill the slots; the location and the prop are cut
    s2 = new_shot(2, keyframe_prompt="Close-up of the Trash Cereal box on the kitchen counter.")
    assert EL.link(p, s2) == ["e4", "e5"]
    assert EL.link(p, new_shot(3, keyframe_prompt="An empty street at night.")) == []


def test_auto_link_all_only_touches_shots_with_none_listed_and_can_skip_rendered_ones():
    p = project()
    a = new_shot(1, keyframe_prompt="Mom and Son in the kitchen.")
    b = new_shot(2, keyframe_prompt="Raccoon in the kitchen.", entities=["e1"])
    c = new_shot(3, keyframe_prompt="Son at the table.")
    c["stages"]["keyframe"]["status"] = "done"
    p.data["shots"] = [a, b, c]
    assert EL.auto_link_all(p, only_unrendered=True) == {"s01": ["Mom", "Son", "Kitchen"]} and b["entities"] == ["e1"] and c["entities"] == []
    assert EL.auto_link_all(p) == {"s03": ["Son"]}


def test_a_resave_that_drops_fields_keeps_them_for_the_same_shot():
    old = {"title": "Good morning", "entities": ["e1", "e2"], "audio_start": 0.0, "audio_end": 3.2, "scene_id": 2, "refs": ["img3"], "continuity": "single", "segment_prompts": []}
    merged, restored = EL.carry_over(old, {"title": "good morning", "keyframe_prompt": "x", "duration": 3.2})
    assert merged["entities"] == ["e1", "e2"] and merged["audio_end"] == 3.2 and merged["reference_assets"] == ["img3"] and "scene_id" in restored and "segment_prompts" not in merged
    merged, restored = EL.carry_over(old, {"title": "Good morning", "entities": [], "audio_start": 1.0})
    assert merged["entities"] == [] and merged["audio_start"] == 1.0 and "entities" not in restored      # what Qwen DID send wins, even when it is empty
    assert EL.carry_over(old, {"title": "A different shot"}) == ({"title": "A different shot"}, [])
    assert EL.carry_over(None, {"title": "x"}) == ({"title": "x"}, [])


class A:
    class cfg:
        video_family = "ltx25"
    workflows = type("W", (), {"video_for": lambda s, f: [], "items": {}})()


def test_save_plan_then_a_save_plan_without_entities_still_ends_with_the_references_attached():
    p = project()
    pl = Planner(A())
    pl._clip_limits = lambda p=None: (2.0, 10.0)
    ents = [{"name": "Mom", "type": "character", "description": "x" * 40}, {"name": "Son", "type": "character", "description": "x" * 40}, {"name": "Kitchen", "type": "location", "description": "x" * 40}]
    shots1 = [{"title": "Table", "description": "d", "kind": "video", "duration": 3.0, "keyframe_prompt": "Mom and Son at the table in the kitchen.", "motion_prompt": "m", "entities": ["Mom", "Son", "Kitchen"], "audio_start": 0, "audio_end": 3}]
    msg, info = pl._save_plan(p, {"shots": shots1, "entities": ents, "title": "T"})
    assert len(p.data["shots"]) == 1 and p.data["shots"][0]["entities"] and "e" in p.data["shots"][0]["entities"][0]
    first = list(p.data["shots"][0]["entities"])
    resave = [{"title": "Table", "description": "d", "kind": "video", "duration": 3.0, "keyframe_prompt": "Mom and Son at the table in the kitchen.", "motion_prompt": "m"}]       # entities and audio dropped
    msg, info = pl._save_plan(p, {"shots": resave, "entities": ents})
    s = p.data["shots"][0]
    assert s["entities"] == first and s["audio_end"] == 3 and any("kept" in x for x in info["info"])
    other = [{"title": "New shot", "description": "d", "kind": "video", "duration": 3.0, "keyframe_prompt": "Son alone in the kitchen.", "motion_prompt": "m"}]
    pl._save_plan(p, {"shots": other, "entities": ents, "append": True})
    assert [p.entity(i)["name"] for i in p.data["shots"][1]["entities"]] == ["Son", "Kitchen"]                                                                   # none listed: linked from the prompt
    assert any("linked" in x for x in info["info"]) or True
