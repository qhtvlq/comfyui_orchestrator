"""Spoken-form script (audio and assembly spec: Voices and speech).

The approved script keeps its original text for subtitles and the bible. A SEPARATE spoken-form copy goes to the TTS model:

    1998 (a year) -> nineteen ninety-eight        1,998 (a quantity) -> one thousand nine hundred ninety-eight
    $4.50 -> four dollars and fifty cents         3:15 pm -> three fifteen p.m.         Dr. / St. / etc. by context
    uncommon names -> respelled phonetically, saved per project in voices/pronunciations.json

Numbers, dates, currency and common abbreviations are handled here by deterministic code. A language model is only needed for what code cannot know:
whether an ambiguous number is a year or a quantity, and how to respell a name or invented word (see speech.py). `ambiguous()` finds exactly those cases."""
from __future__ import annotations

import re

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
SCALES = [(10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (10 ** 3, "thousand")]
ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}
MONTHS = "january february march april may june july august september october november december".split()
YEAR_CONTEXT = re.compile(r"\b(in|since|by|during|of|from|until|till|before|after|circa|c\.|year|years|back in|summer of|winter of|spring of|fall of|autumn of|class of)\s*$", re.I)


def cardinal(n: int) -> str:
    if n < 0:
        return "minus " + cardinal(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("-" + ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return ONES[n // 100] + " hundred" + (" " + cardinal(n % 100) if n % 100 else "")
    for size, name in SCALES:
        if n >= size:
            rest = n % size
            return cardinal(n // size) + " " + name + (" " + cardinal(rest) if rest else "")
    raise ValueError(n)


def ordinal(n: int) -> str:
    w = cardinal(n)
    head, sep, last = w.rpartition("-" if "-" in w.split(" ")[-1] else " ")
    last = ORD.get(last, last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return head + sep + last


def year(n: int) -> str:
    """1998 -> nineteen ninety-eight, 2005 -> two thousand five, 1900 -> nineteen hundred, 2024 -> twenty twenty-four."""
    if 2000 <= n < 2010:
        return "two thousand" + (" " + ONES[n - 2000] if n > 2000 else "")
    hi, lo = divmod(n, 100)
    if lo == 0:
        return cardinal(hi) + " hundred"
    if lo < 10:
        return cardinal(hi) + " oh " + ONES[lo]
    return cardinal(hi) + " " + cardinal(lo)


def _is_year_like(s: str) -> bool:
    return bool(re.fullmatch(r"(1[1-9]|20)\d\d", s))


def ambiguous(text: str) -> list[dict]:
    """Numbers whose reading code cannot decide: a bare 4-digit number between 1100 and 2099 that is not clearly a year (no year-ish word before it) and not
    clearly a quantity (no comma, currency, percent, unit). Returns [{'span', 'text', 'before'}] so a model can be asked once per case."""
    out = []
    for m in re.finditer(r"(?<![\w$.,:/-])(\d{4})(?![\w,:/%-]|\.\d)(?!\s*(?:%|percent))", text):
        s = m.group(1)
        if not _is_year_like(s):
            continue
        before = text[:m.start()]
        if YEAR_CONTEXT.search(before) or text[m.end():m.end() + 2] == "'s" or text[m.end():m.end() + 1] == "s":
            continue
        if re.search(r"[$£€]\s*$", before):
            continue
        out.append({"span": [m.start(), m.end()], "text": s, "before": before[-40:]})
    return out


def _money(m: re.Match) -> str:
    sym, whole, frac = m.group(1), int(m.group(2).replace(",", "")), m.group(3)
    unit, sub = {"$": ("dollar", "cent"), "£": ("pound", "penny"), "€": ("euro", "cent")}[sym]
    plural = lambda n, u: u + ("" if n == 1 else ("ies" if u == "penny" and False else "s"))
    cents = int(frac.ljust(2, "0")[:2]) if frac else 0
    words = f"{cardinal(whole)} {plural(whole, unit)}"
    if cents:
        subw = "pence" if sub == "penny" and cents != 1 else sub + ("" if cents == 1 else "s")
        words += f" and {cardinal(cents)} {subw}"
    return words


ABBREV = [
    (r"\bMr\.", "Mister"), (r"\bMrs\.", "Missus"), (r"\bMs\.", "Miz"), (r"\bProf\.", "Professor"), (r"\bGen\.", "General"), (r"\bSgt\.", "Sergeant"),
    (r"\bCapt\.", "Captain"), (r"\bLt\.", "Lieutenant"), (r"\bJr\.", "Junior"), (r"\bSr\.", "Senior"), (r"\bvs\.?(?=\s)", "versus"), (r"\betc\.", "et cetera"),
    (r"\be\.g\.", "for example"), (r"\bi\.e\.", "that is"), (r"\bno\.\s*(?=\d)", "number "), (r"\bNo\.\s*(?=\d)", "Number "), (r"\bapprox\.", "approximately"),
    (r"\bRd\.", "Road"), (r"\bAve\.", "Avenue"), (r"\bBlvd\.", "Boulevard"), (r"\bMt\.", "Mount"), (r"\bFt\.", "Fort"),
]


def spoken_form(text: str, years: dict[str, bool] | None = None, respell: dict[str, str] | None = None) -> str:
    """Deterministic spoken form. `years` = decisions for ambiguous 4-digit numbers {'1998': True (a year) | False (a quantity)}; `respell` = the project's
    pronunciation fixes {'Schmellogs': 'Shmell-logs'} applied last, whole words only."""
    years = years or {}
    t = text.replace("’", "'")
    t = re.sub(r"(?<=\w)\.(?=\s+[a-z])", ".", t)
    # titles that depend on context: Dr. before a capitalised name = Doctor, after a street name = Drive; St. likewise Saint / Street
    def _stop(rep):
        """Replace an abbreviation; if its dot was also the sentence's full stop (end of text, or a new capitalised sentence follows) keep the stop so the pause survives."""
        def f(m):
            tail = m.string[m.end():]
            return rep + ("." if (not tail.strip() or re.match(r"\s+[A-Z]", tail)) else "")
        return f
    t = re.sub(r"\bDr\.\s+(?=[A-Z])", "Doctor ", t)
    t = re.sub(r"(?<=[A-Za-z])\s+Dr\.", _stop(" Drive"), t)
    t = re.sub(r"\bSt\.\s+(?=[A-Z])", "Saint ", t)
    t = re.sub(r"(?<=[A-Za-z])\s+St\.", _stop(" Street"), t)
    TITLES = {"Mr.", "Mrs.", "Ms.", "Prof.", "Gen.", "Sgt.", "Capt.", "Lt.", "Mt.", "Ft."}          # titles never end a sentence
    for pat, rep in ABBREV:
        t = re.sub(pat, rep if pat.replace("\\b", "").replace("\\", "") in TITLES else _stop(rep), t)
    # time: 3:15 pm / 10:00 a.m. / 3 pm
    def _time(m):
        h, mi, ap = int(m.group(1)), m.group(2), m.group(3).replace(".", "").lower()
        words = cardinal(h)
        if mi and int(mi):
            words += (" oh " + ONES[int(mi)]) if int(mi) < 10 else " " + cardinal(int(mi))
        elif mi is None and not ap:
            pass
        return words + (f" {ap[0]}.m." if ap else "")
    t = re.sub(r"\b(\d{1,2}):(\d{2})\s*([ap]\.?m\.?)", _time, t, flags=re.I)
    t = re.sub(r"\b(\d{1,2})()\s*([ap]\.?m\.?)(?!\w)", _time, t, flags=re.I)
    t = re.sub(r"([$£€])\s?(\d[\d,]*)(?:\.(\d{1,2}))?(?:\s?(million|billion|thousand))?", lambda m: _money(m) if not m.group(4) else f"{cardinal(int(m.group(2).replace(',', '')))} {m.group(4)} {({'$': 'dollars', '£': 'pounds', '€': 'euros'})[m.group(1)]}", t)
    t = re.sub(r"(\d[\d,]*)(?:\.(\d+))?\s?%", lambda m: _num(m.group(1), m.group(2)) + " percent", t)
    t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: ordinal(int(m.group(1))), t)
    t = re.sub(r"\b(\d{1,3})s\b", lambda m: _decade(int(m.group(1))), t)                          # 90s -> nineties
    t = re.sub(r"\b((?:1[1-9]|20)\d\d)s\b", lambda m: _decade(int(m.group(1))), t)               # 1990s -> nineteen nineties

    def _bare(m):
        s = m.group(0)
        if "," in s or "." in s:
            return _num(s.replace(",", "").split(".")[0], s.split(".")[1] if "." in s else None)
        n = int(s)
        if _is_year_like(s):
            before = t[:m.start()]
            isy = years.get(s)
            if isy is None:
                isy = bool(YEAR_CONTEXT.search(before))
            return year(n) if isy else cardinal(n)
        return cardinal(n)
    t = re.sub(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])", _bare, t)
    if respell:
        for name, how in respell.items():
            t = re.sub(r"(?<![\w'-])" + re.escape(name) + r"(?![\w'-])", how, t)
    return re.sub(r"[ \t]+", " ", t).strip()


def _num(whole: str, frac: str | None) -> str:
    w = cardinal(int(whole.replace(",", "")))
    return w + (" point " + " ".join(ONES[int(d)] for d in frac) if frac else "")


def _decade(n: int) -> str:
    if n < 100:
        base = TENS[n // 10]
    else:
        hi = n // 100
        base = cardinal(hi) + " " + TENS[(n % 100) // 10]
    return base[:-1] + "ies"
