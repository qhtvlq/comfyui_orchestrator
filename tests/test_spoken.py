"""Spoken-form script: the spec's table, plus the cases that need a model's judgement being surfaced (no models)."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import pytest
from orchestrator import spoken as S


@pytest.mark.parametrize("written,spoken", [
    ("In 1998 the market changed.", "In nineteen ninety-eight the market changed."),                       # a year
    ("We sold 1,998 units.", "We sold one thousand nine hundred ninety-eight units."),                      # a quantity (the comma says so)
    ("It cost $4.50.", "It cost four dollars and fifty cents."),
    ("It cost $1.", "It cost one dollar."),
    ("Meet at 3:15 pm.", "Meet at three fifteen p.m."),
    ("Call at 9 am.", "Call at nine a.m."),
    ("Dr. Evans lives on Elm Dr.", "Doctor Evans lives on Elm Drive."),                                      # Dr. by context
    ("St. James is on Main St.", "Saint James is on Main Street."),                                         # St. by context
    ("Cats, dogs, etc.", "Cats, dogs, et cetera."),
    ("the 21st century", "the twenty-first century"),
    ("born in 2005", "born in two thousand five"),
    ("in 1900", "in nineteen hundred"),
    ("a 12.5% rise", "a twelve point five percent rise"),
    ("the 90s", "the nineties"),
    ("The 1990s", "The nineteen nineties"),
])
def test_deterministic_spoken_form(written, spoken):
    assert S.spoken_form(written) == spoken


def test_ambiguous_numbers_are_surfaced_for_a_model_to_decide_and_the_decision_is_honoured():
    t = "I want 1998 apples, but in 2001 it ended."
    amb = S.ambiguous(t)
    assert [a["text"] for a in amb] == ["1998"]                                                             # 'in 2001' is clearly a year: no question to ask
    assert S.spoken_form(t, {"1998": False}).startswith("I want one thousand nine hundred ninety-eight apples")
    assert S.spoken_form("The 1998 file.", {"1998": True}) == "The nineteen ninety-eight file."
    assert S.ambiguous("It cost $1500 and 2,500 more, plus 15%.") == []


def test_respellings_apply_to_whole_words_only_and_keep_the_original_untouched():
    text = "Schmellogs makes Schmellogsy things."
    assert S.spoken_form(text, respell={"Schmellogs": "Shmell-logs"}) == "Shmell-logs makes Schmellogsy things."
    assert text == "Schmellogs makes Schmellogsy things."


def test_number_words():
    assert [S.cardinal(n) for n in (0, 13, 21, 100, 101, 1000, 1234567)] == ["zero", "thirteen", "twenty-one", "one hundred", "one hundred one", "one thousand", "one million two hundred thirty-four thousand five hundred sixty-seven"]
    assert [S.ordinal(n) for n in (1, 2, 3, 12, 20, 21, 100)] == ["first", "second", "third", "twelfth", "twentieth", "twenty-first", "one hundredth"]
    assert S.year(1905) == "nineteen oh five" and S.year(2024) == "twenty twenty-four"
