"""The 'small orchestrator' of the writing pipeline: ordinary code, no language model (writing pipeline spec: Chunking).

It only sorts, sizes and splices, so it cannot get stuck in a conversation with itself:
  * parse writer output into scenes and check the format (headings, character cues that match the bible, no missing scenes)
  * group critique findings by the scenes they touch and fill chunks up to the writer's `max_chunk_tokens`
  * splice rewritten scenes back by id
  * look up which story-bible entries a piece of text triggers (the lorebook job), and export / import a SillyTavern lorebook
"""
from __future__ import annotations

import re
from typing import Callable

HEADING = re.compile(r"^\s*(INT\.|EXT\.|INT\./EXT\.|INT/EXT\.|EST\.|I/E\.?)\s+\S", re.I)
MARK = re.compile(r"^\s*={2,}\s*SCENE\s+(\d+)\s*={2,}\s*$", re.I | re.M)
CUE = re.compile(r"^[A-Z][A-Z0-9 .'’\-]{0,40}(?:\s*\((?:V\.O\.|O\.S\.|O\.C\.|CONT'D|CONT’D)\))?$")
TRANSITION = re.compile(r"(TO:|FADE (IN|OUT)\.?|CUT TO BLACK\.?|THE END\.?)$")
SEVERITY = {"blocker": 0, "major": 1, "minor": 2}


def est_tokens(text: str) -> int:
    """Conservative token estimate (about 3 characters per token for prose)."""
    return len(text) // 3 + 1


# ====================================================================== parsing and format check
def parse_scenes(text: str) -> dict[int, str]:
    """Writer output -> {scene_id: scene text}. Scenes are introduced by '=== SCENE 7 ===' lines."""
    parts = MARK.split(text)
    out: dict[int, str] = {}
    for i in range(1, len(parts) - 1, 2):
        body = parts[i + 1].strip("\n").strip()
        if body:
            out[int(parts[i])] = body
    return out


def cues(scene_text: str) -> list[str]:
    """Character names that speak in a scene (Fountain: an ALL-CAPS line directly followed by dialogue)."""
    lines = scene_text.splitlines()
    found = []
    for i, ln in enumerate(lines[:-1]):
        s = ln.strip()
        if not s or HEADING.match(s) or TRANSITION.search(s) or s.endswith(":") or not CUE.match(s):
            continue
        nxt = lines[i + 1].strip()
        if nxt and not CUE.match(nxt) and not HEADING.match(nxt):
            found.append(re.sub(r"\s*\(.*?\)\s*$", "", s).strip())
    return found


def format_check(scene_text: str, known_names: set[str] | None = None) -> list[str]:
    """Mechanical problems with one scene ([] = fine). `known_names` are upper-cased character names/aliases from the bible."""
    problems = []
    body = [l for l in scene_text.splitlines() if l.strip()]
    if len(scene_text.strip()) < 20:
        return ["scene is empty or far too short"]
    if not HEADING.match(body[0]):
        problems.append("the scene must start with a scene heading line such as 'INT. KITCHEN - NIGHT'")
    if known_names:
        for c in dict.fromkeys(cues(scene_text)):
            if c.upper() not in known_names:
                problems.append(f"character cue '{c}' is not a character in the bible")
    return problems


def missing_scenes(ids: list[int]) -> list[int]:
    return sorted(set(range(1, max(ids) + 1)) - set(ids)) if ids else []


def dialogue_lines(scene_text: str) -> list[dict]:
    """[{speaker, text}] for the audio stage later."""
    out, lines = [], scene_text.splitlines()
    i = 0
    while i < len(lines) - 1:
        s = lines[i].strip()
        if s and not HEADING.match(s) and not TRANSITION.search(s) and not s.endswith(":") and CUE.match(s):
            j, said = i + 1, []
            while j < len(lines) and lines[j].strip() and not CUE.match(lines[j].strip()):
                if not lines[j].strip().startswith("("):
                    said.append(lines[j].strip())
                j += 1
            if said:
                out.append({"speaker": re.sub(r"\s*\(.*?\)\s*$", "", s).strip().lower(), "text": " ".join(said)})
            i = j
        else:
            i += 1
    return out


def one_line(scene_text: str, n: int = 160) -> str:
    """Cheap running summary of a scene (first action line): the orchestrator never asks a model for it."""
    for ln in scene_text.splitlines()[1:]:
        s = ln.strip()
        if s and not CUE.match(s) and not s.startswith("("):
            return s[:n]
    return scene_text.strip().splitlines()[0][:n]


def to_fountain(scenes: list[dict], title: str = "") -> str:
    head = f"Title: {title}\nCredit: written with the Movie App\n\n" if title else ""
    return head + "\n\n".join(s["text"].strip() for s in sorted(scenes, key=lambda s: s["scene_id"])) + "\n"


# ====================================================================== chunking
def _finding_text(f: dict, extra: str = "") -> str:
    return (f"[{f['id']}] ({f.get('category', '')}, {f.get('severity', '')}) scenes {f.get('scenes')}: {f.get('problem', '')} FIX: {f.get('fix', '')} "
            f"KEEP: {f.get('keep', '')} QUOTE: {f.get('quote', '')}{extra}")


def group_findings(findings: list[dict]) -> list[dict]:
    """Findings that touch the same or adjacent scenes go together (fixing them separately would make the writer undo its own work).
    Returns [{'scenes': sorted ids, 'findings': [...]}] in script order."""
    items = sorted((f for f in findings if f.get("scenes")), key=lambda f: min(f["scenes"]))
    groups: list[dict] = []
    for f in items:
        sc = set(f["scenes"])
        if groups and min(sc) <= max(groups[-1]["scenes"]) + 1:
            groups[-1]["scenes"] |= sc
            groups[-1]["findings"].append(f)
        else:
            groups.append({"scenes": set(sc), "findings": [f]})
    return [{"scenes": sorted(g["scenes"]), "findings": g["findings"]} for g in groups]


def make_chunks(findings: list[dict], scene_text: dict[int, str], max_tokens: int, overhead: Callable[[list[int]], int] = lambda ids: 0) -> list[dict]:
    """Fill chunks up to `max_tokens` counting everything that goes in: the scenes in full, their findings (with keep notes) and `overhead(scene_ids)`
    (the bible entries, neighbour summaries and voice notes the caller adds). A group whose scenes alone exceed the limit is split at scene
    boundaries and each finding is repeated on each piece with a note saying which scenes the other pieces cover.
    Returns [{'scenes': [ids], 'findings': [...]}] in script order."""
    def cost(ids: list[int], fs: list[dict]) -> int:
        return sum(est_tokens(scene_text.get(i, "")) for i in ids) + sum(est_tokens(_finding_text(f)) for f in fs) + overhead(ids)

    pieces: list[dict] = []
    for g in group_findings(findings):
        ids = [i for i in g["scenes"] if i in scene_text]
        if not ids:
            continue
        if cost(ids, g["findings"]) <= max_tokens or len(ids) == 1:
            pieces.append({"scenes": ids, "findings": g["findings"]})
            continue
        cur: list[int] = []
        split: list[list[int]] = []
        for i in ids:
            if cur and cost(cur + [i], g["findings"]) > max_tokens:
                split.append(cur)
                cur = []
            cur.append(i)
        if cur:
            split.append(cur)
        for part in split:
            others = [x for p in split if p is not part for x in p]
            fs = [{**f, "problem": f.get("problem", "") + (f" (This finding spans several chunks; the other scenes it covers are {others}.)" if others else "")} for f in g["findings"]
                  if set(f["scenes"]) & set(part) or not set(f["scenes"]) & set(ids)]
            pieces.append({"scenes": part, "findings": fs})
    # pack neighbouring pieces together while they still fit
    chunks: list[dict] = []
    for pc in pieces:
        if chunks and cost(chunks[-1]["scenes"] + pc["scenes"], chunks[-1]["findings"] + pc["findings"]) <= max_tokens and pc["scenes"][0] <= chunks[-1]["scenes"][-1] + 2:
            chunks[-1]["scenes"] = sorted(set(chunks[-1]["scenes"]) | set(pc["scenes"]))
            chunks[-1]["findings"] += pc["findings"]
        else:
            chunks.append({"scenes": list(pc["scenes"]), "findings": list(pc["findings"])})
    return chunks


def splice(scenes: list[dict], new_text: dict[int, str], known_names: set[str] | None, only: set[int] | None = None) -> tuple[list[int], dict[int, list[str]]]:
    """Replace scenes by id. A returned scene that fails the format check is NOT spliced in (the caller asks once more, then keeps the old scene).
    Returns (ids spliced, {id: problems} for the rejected ones)."""
    by_id = {s["scene_id"]: s for s in scenes}
    done, bad = [], {}
    for sid, text in new_text.items():
        if sid not in by_id or (only is not None and sid not in only):
            continue
        probs = format_check(text, known_names)
        if probs:
            bad[sid] = probs
            continue
        by_id[sid].setdefault("versions", []).append({"text": by_id[sid]["text"]})
        del by_id[sid]["versions"][:-3]
        by_id[sid]["text"] = text.strip()
        done.append(sid)
    return done, bad


# ====================================================================== actionable findings per pass
def select_round1(findings: list[dict]) -> list[dict]:
    """Round 1 sends every blocker and major, plus minors that sit in the same scene as one."""
    hot = {s for f in findings if f.get("severity") in ("blocker", "major") for s in f.get("scenes", [])}
    keep = [f for f in findings if f.get("severity") in ("blocker", "major") or set(f.get("scenes", [])) & hot]
    return sorted(keep, key=lambda f: (SEVERITY.get(f.get("severity"), 3), min(f.get("scenes") or [0])))


def select_round2(prior: list[dict], statuses: dict[str, str], new_findings: list[dict]) -> list[dict]:
    """Round 2 / final revision: only what is still open and still blocker or major (regressions first), plus new blockers/majors.
    A finding Qwen already closed is never re-raised: new findings that repeat a prior id are dropped."""
    prior_ids = {f["id"] for f in prior}
    out = []
    for f in prior:
        if statuses.get(f["id"], "not_fixed") in ("not_fixed", "partly", "regressed") and f.get("severity") in ("blocker", "major"):
            out.append({**f, "_status": statuses.get(f["id"], "not_fixed")})
    for f in new_findings:
        if f.get("severity") in ("blocker", "major") and f.get("id") not in prior_ids:
            out.append({**f, "_status": "new"})
    return sorted(out, key=lambda f: (f.get("_status") != "regressed", SEVERITY.get(f.get("severity"), 3), min(f.get("scenes") or [0])))


# ====================================================================== the story bible (lorebook job)
def entry_text(e: dict) -> str:
    f = e.get("fields") or {}
    body = "; ".join(f"{k}: {v}" for k, v in f.items() if v)
    return f"{e['type'].upper()} {e['name']}" + (f" (also {', '.join(e['aliases'])})" if e.get("aliases") else "") + (f" — {body}" if body else "")


def keywords(e: dict) -> list[str]:
    return [k for k in dict.fromkeys([e["name"], *e.get("aliases", []), *e.get("keywords", [])]) if k and k.strip()]


def triggered(bible: dict, text: str) -> list[dict]:
    """Entries to inject for a piece of text: any entry marked `always`, plus entries whose name, alias or keyword appears in it."""
    low = text.lower()
    return [e for e in (bible or {}).get("entries", []) if e.get("always") or any(re.search(r"\b" + re.escape(k.lower()) + r"\b", low) for k in keywords(e))]


def known_names(bible: dict | None) -> set[str]:
    out = set()
    for e in (bible or {}).get("entries", []):
        if e["type"] == "character":
            out |= {k.upper() for k in [e["name"], *e.get("aliases", [])]}
    return out


def to_lorebook(bible: dict, name: str) -> dict:
    """SillyTavern World Info JSON: one entry per bible entry, keyword-triggered unless `always`."""
    entries = {}
    for i, e in enumerate(bible.get("entries", [])):
        entries[str(i)] = {"uid": i, "key": keywords(e), "keysecondary": [], "comment": f"{e['type']}: {e['name']}", "content": e.get("st_text") or entry_text(e),
                           "constant": bool(e.get("always")), "selective": False, "selectiveLogic": 0, "addMemo": True, "order": 100 + i, "position": 0, "disable": False,
                           "excludeRecursion": False, "probability": 100, "useProbability": True, "depth": 4, "group": "", "displayIndex": i}
    return {"entries": entries}                  # SillyTavern 1.19 world files hold only `entries`; the file name is the book name


def from_lorebook(lore: dict, bible: dict) -> list[str]:
    """Merge edits made in SillyTavern back into the bible (human edits win). Returns the names that changed."""
    changed = []
    by_name = {e["name"].lower(): e for e in bible.get("entries", [])}
    for ent in (lore.get("entries") or {}).values():
        name = (ent.get("comment") or "").split(":", 1)[-1].strip().lower()
        e = by_name.get(name)
        if not e:
            continue
        content = (ent.get("content") or "").strip()
        if content and content != entry_text(e):
            e["st_text"], e["human_edited"] = content, True
            changed.append(e["name"])
        keys = [k for k in ent.get("key", []) if k]
        if keys and set(keys) != set(keywords(e)):
            e["keywords"], e["human_edited"] = [k for k in keys if k.lower() != e["name"].lower()], True
            changed.append(e["name"])
        e["always"] = bool(ent.get("constant", e.get("always", False)))
    return list(dict.fromkeys(changed))
