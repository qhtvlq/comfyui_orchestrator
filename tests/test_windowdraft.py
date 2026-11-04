"""Long spoken films are cut into slots by code: contiguous from 0, none longer than a clip, every transcript line covered."""
import json
from pathlib import Path

from orchestrator import windowdraft


def _lines(n, step=5.4):
    return [{"start": i * step + 0.1, "end": (i + 1) * step, "text": f"sentence number {i} " + "word " * 12} for i in range(n)]


def test_slots_tile_the_audio_without_gaps():
    lines = _lines(194)
    slots = windowdraft.make_slots(lines, 2, 10)
    assert slots[0]["start"] == 0
    assert all(abs(a["end"] - b["start"]) < 0.02 for a, b in zip(slots, slots[1:]))
    assert abs(slots[-1]["end"] - lines[-1]["end"]) < 0.02
    assert all(2 <= s["length"] <= 10.01 for s in slots[:-1])
    assert "sentence number 193" in slots[-1]["text"]


def test_a_very_long_line_is_split_into_clip_sized_parts():
    slots = windowdraft.make_slots([{"start": 0, "end": 35, "text": "one very long sentence"}], 2, 10)
    assert len(slots) == 4 and all(s["length"] <= 10 for s in slots)
    assert abs(slots[-1]["end"] - 35) < 0.02


def test_real_project_is_routed_to_the_windowed_draft():
    f = Path(__file__).resolve().parent.parent / "projects/20261026-083936-ac4a/project.json"
    if not f.exists():
        return
    class P:
        data = json.load(open(f))
    p = P()
    p.data["transcript"]["approved"] = True
    assert windowdraft.wanted(p)
