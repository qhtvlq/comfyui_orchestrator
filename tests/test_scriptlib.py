"""The writing pipeline's small orchestrator: parsing, format check, chunking, splicing, round selection, bible triggers (no models)."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
from orchestrator import scriptlib as sl

SCENE = "INT. LIGHTHOUSE KITCHEN - NIGHT\n\nMara drips on the tile.\n\nMARA\nThe car is gone.\n\nTOM\n(not looking up)\nYou said that last time."


def fin(i, scenes, sev="major", **kw):
    return {"id": i, "scenes": scenes, "category": "continuity", "severity": sev, "problem": "p", "fix": "f", "keep": "k", "quote": "q", **kw}


def test_parse_scenes_and_format_check():
    out = sl.parse_scenes("=== SCENE 1 ===\n" + SCENE + "\n=== SCENE 2 ===\nEXT. BEACH - DAY\nWaves.")
    assert sorted(out) == [1, 2] and out[2].startswith("EXT. BEACH")
    names = {"MARA", "TOM"}
    assert sl.format_check(out[1], names) == []
    assert any("heading" in p for p in sl.format_check("Mara walks in.\nSomething long enough to count.", names))
    bad = SCENE + "\n\nSTRANGER\nHello."
    assert any("STRANGER" in p for p in sl.format_check(bad, names))
    assert sl.cues(SCENE) == ["MARA", "TOM"] and sl.missing_scenes([1, 2, 4]) == [3]
    assert sl.dialogue_lines(SCENE) == [{"speaker": "mara", "text": "The car is gone."}, {"speaker": "tom", "text": "You said that last time."}]


def test_findings_on_adjacent_scenes_share_a_chunk_and_distant_ones_do_not():
    text = {i: "x" * 300 for i in range(1, 21)}
    ch = sl.make_chunks([fin("C1", [3]), fin("C2", [4, 5]), fin("C3", [15])], text, max_tokens=500)
    assert [c["scenes"] for c in ch] == [[3, 4, 5], [15]]
    assert {f["id"] for f in ch[0]["findings"]} == {"C1", "C2"}


def test_chunks_respect_the_size_limit_and_split_at_scene_boundaries():
    text = {i: "x" * 900 for i in range(1, 9)}                          # ~300 tokens per scene
    f = fin("C9", list(range(1, 9)))
    ch = sl.make_chunks([f], text, max_tokens=1000)
    assert len(ch) > 1 and sorted(i for c in ch for i in c["scenes"]) == list(range(1, 9))
    assert all(sum(sl.est_tokens(text[i]) for i in c["scenes"]) <= 1000 for c in ch)
    assert all("other scenes it covers" in c["findings"][0]["problem"] for c in ch)         # each piece is told what the others cover
    assert len({tuple(c["scenes"]) for c in ch}) == len(ch)


def test_overhead_counts_against_the_budget():
    text = {1: "x" * 300, 2: "x" * 300}
    f = [fin("A", [1]), fin("B", [2])]
    assert len(sl.make_chunks(f, text, 2000)) == 1
    assert len(sl.make_chunks(f, text, 2000, overhead=lambda ids: 900 * len(ids))) == 2      # bible excerpts per scene push them apart


def test_round1_adds_minors_only_in_scenes_that_already_have_a_major():
    fs = [fin("A", [2], "blocker"), fin("B", [2], "minor"), fin("C", [9], "minor"), fin("D", [4], "major")]
    got = [f["id"] for f in sl.select_round1(fs)]
    assert got == ["A", "D", "B"] and "C" not in got


def test_round2_only_open_blockers_and_majors_never_reraises_closed_ones():
    prior = [fin("A", [2], "blocker"), fin("B", [3], "major"), fin("C", [4], "major"), fin("D", [5], "minor")]
    st = {"A": "fixed", "B": "regressed", "C": "partly", "D": "not_fixed"}
    new = [fin("N1", [7], "major"), fin("N2", [8], "minor"), fin("A", [2], "blocker")]       # A restated as "new": must be dropped
    got = sl.select_round2(prior, st, new)
    assert [f["id"] for f in got] == ["B", "C", "N1"]                                         # regression first; minors and closed ones gone


def test_splice_replaces_by_id_and_rejects_malformed_scenes():
    scenes = [{"scene_id": 1, "text": SCENE}, {"scene_id": 2, "text": "EXT. BEACH - DAY\nWaves crash on the sand."}]
    new = {1: "INT. LIGHTHOUSE KITCHEN - NIGHT\nMara dries off by the stove.", 2: "no heading but long enough text here"}
    done, bad = sl.splice(scenes, new, {"MARA", "TOM"})
    assert done == [1] and 2 in bad and scenes[0]["text"].startswith("INT. LIGHTHOUSE") and scenes[0]["versions"][0]["text"] == SCENE
    assert scenes[1]["text"].startswith("EXT. BEACH")                                            # the old scene is kept


def test_bible_triggers_names_aliases_keywords_and_always():
    bible = {"entries": [
        {"id": "mara", "type": "character", "name": "Mara", "aliases": ["the keeper"], "fields": {"want": "to leave"}},
        {"id": "key", "type": "object", "name": "Spare key", "keywords": ["lighthouse"], "fields": {"owner": "Tom"}},
        {"id": "tone", "type": "tone", "name": "Tone", "always": True, "fields": {"voice": "dry"}}]}
    names = lambda t: [e["id"] for e in sl.triggered(bible, t)]
    assert names("The keeper waits.") == ["mara", "tone"] and names("A light in the lighthouse") == ["key", "tone"] and names("nothing") == ["tone"]
    assert sl.known_names(bible) == {"MARA", "THE KEEPER"}


def test_lorebook_roundtrip_human_edits_win():
    bible = {"entries": [{"id": "mara", "type": "character", "name": "Mara", "aliases": [], "fields": {"want": "to leave"}}]}
    lore = sl.to_lorebook(bible, "film")
    assert lore["entries"]["0"]["key"] == ["Mara"] and "to leave" in lore["entries"]["0"]["content"]
    lore["entries"]["0"]["content"] = "Mara, 40, never leaves."
    assert sl.from_lorebook(lore, bible) == ["Mara"] and bible["entries"][0]["human_edited"] and bible["entries"][0]["st_text"].startswith("Mara, 40")
    assert sl.to_lorebook(bible, "film")["entries"]["0"]["content"].startswith("Mara, 40")  # the edit is what gets exported next time
