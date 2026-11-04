"""The chat model must be given the WHOLE transcript the user sees in the UI, not the first half of a long one."""
from orchestrator import transcripts


class P:
    def __init__(self, n): self.data = {"transcript": {"kind": "singing", "lines": [{"start": i, "end": i + 1, "text": f"line number {i} " + "la " * 20} for i in range(n)]}}


def test_a_long_song_is_not_cut():
    t = transcripts.prompt_text(P(194))          # the 194-line song that used to be cut at about line 100
    assert "line number 193" in t and "not shown" not in t


def test_only_a_huge_transcript_is_cut_and_says_so():
    t = transcripts.prompt_text(P(5000))
    assert "more lines not shown" in t
