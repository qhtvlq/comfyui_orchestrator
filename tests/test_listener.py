"""The listener's pure logic: alignment of known text, editing helpers, parsing, word error rate (no models, no audio)."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from orchestrator import listener as L


def heard(words, t0=0.0, step=0.5, conf=0.9):
    return [{"w": w, "start": round(t0 + i * step, 2), "end": round(t0 + (i + 1) * step - 0.05, 2), "conf": conf} for i, w in enumerate(words)]


def test_wer_ignores_case_and_punctuation_and_counts_errors():
    assert L.wer("At midnight, hear that roll", "at midnight hear that roll") == 0.0
    assert L.wer("one two three four", "one too three") == pytest.approx(0.5)      # 1 substitution + 1 deletion of 4 words
    assert L.tokens("Don't STOP — now!") == ["don't", "stop", "now"]


def test_parse_known_lyrics_keeps_sections_and_drops_headers():
    out = L.parse_known_text("[Verse 1]\nAt midnight, hear that roll\nDown the graveyard road\n\n[Chorus]\nMidnight bone bus")
    assert out == [{"text": "At midnight, hear that roll", "section": "Verse 1"}, {"text": "Down the graveyard road", "section": "Verse 1"}, {"text": "Midnight bone bus", "section": "Chorus"}]


def test_align_known_uses_the_heard_times_and_interpolates_missing_words():
    known = [{"text": "At midnight hear that roll", "section": "Verse"}, {"text": "Down the graveyard road", "section": "Verse"}]
    asr = heard("at midnight here that roll down the graveyard road".split())          # 'hear' heard as 'here'
    out = L.align_known(asr, known)
    assert [l["text"] for l in out] == ["At midnight hear that roll", "Down the graveyard road"]          # the KNOWN text wins
    w = out[0]["words"]
    assert w[0]["start"] == 0.0 and w[1]["matched"] and not w[2]["matched"] and 0.5 <= w[2]["start"] < w[3]["start"]   # 'hear' is interpolated between its neighbours
    assert out[0]["unmatched"] == ["hear"] and not out[0]["diverges"] and out[1]["start"] == pytest.approx(2.5)
    assert all(a["end"] <= b["start"] + 0.06 for a, b in zip(w, w[1:]))                                    # times never go backwards


def test_align_flags_lines_the_audio_does_not_say_and_reports_extra_heard_words():
    known = [{"text": "Rattle and roar shake that hearse"}]
    asr = heard("rattle and roar shake that".split()) + heard(["yeah", "baby"], t0=2.5)
    out = L.align_known(asr, known)
    assert out[0]["unmatched"] == ["hearse"] and out[0].get("audio_says") in (None, ["yeah", "baby"], ["yeah"])
    other = L.align_known(heard("completely different words here now".split()), [{"text": "Midnight bone bus rolls right through"}])
    assert other[0]["diverges"] and len(other[0]["unmatched"]) >= 4                                          # the audio and the text disagree: flagged
    assert len(other[0]["words"]) == 6 and other[0]["words"][-1]["end"] > other[0]["words"][0]["start"]      # every known word still gets a time


def test_transcript_marks_unsure_words_and_editing_helpers_keep_timing():
    lines = [{"start": 0.0, "end": 2.0, "text": "a b c d", "words": heard(["a", "b", "c", "d"], conf=0.9)}]
    lines[0]["words"][1]["conf"] = 0.3
    t = L.to_transcript("audio/in.wav", "speech", lines, {"model": "large-v3"})
    assert t["lines"][0]["words"][1]["unsure"] and not t["lines"][0]["words"][0]["unsure"] and t["lines"][0]["id"] == 1 and t["model"] == "large-v3"
    a, b = L.split_line(t["lines"][0], 2)
    assert a["text"] == "a b" and b["text"] == "c d" and b["start"] == lines[0]["words"][2]["start"] and a["edited_by_user"]
    m = L.merge_lines(a, b)
    assert m["text"] == "a b c d" and m["start"] == a["start"] and m["end"] == b["end"]
    with pytest.raises(ValueError):
        L.split_line(t["lines"][0], 0)
    rt = L.retime_words("hello brave new world", 10.0, 12.0)
    assert rt[0]["start"] == 10.0 and rt[-1]["end"] == pytest.approx(12.0, abs=0.02) and all(w["conf"] == 1.0 for w in rt)


def test_model_choice_is_large_v3_unless_asked_and_warns_about_small_models(monkeypatch):
    monkeypatch.setattr(L, "available_models", lambda: {"large-v3": True, "large-v2": True, "small": True, "base": True})
    assert L.pick_model("speech") == ("large-v3", None) and L.pick_model("singing") == ("large-v3", None)       # measured on the user's own song: v3 beat v2
    assert L.pick_model("singing", "large-v2") == ("large-v2", None) and L.pick_model("speech", "small") == ("small", None)
    monkeypatch.setattr(L, "available_models", lambda: {"large-v3": False, "large-v2": True, "small": True, "base": True})
    assert L.pick_model("singing") == ("large-v2", None)
    monkeypatch.setattr(L, "available_models", lambda: {"large-v3": False, "large-v2": False, "small": True, "base": True})
    m, note = L.pick_model("speech")
    assert m == "small" and "accuracy will be lower" in note
