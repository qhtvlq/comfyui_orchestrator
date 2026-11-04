"""Which reference pictures a shot must be drawn with. Qwen lists them per shot (`entities`), but a re-saved plan or an update can drop that list, and then the keyframe is drawn from words alone:
the mom, the son and the product look different in every shot. This module is the app's own safety net: a shot with NO references listed gets the ones its keyframe prompt names (a character, the
location, a prop), by name; nothing Qwen or the user listed is ever changed."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .store import ENTITY_PRIORITY

if TYPE_CHECKING:  # pragma: no cover
    from .store import Project

STOP = {"the", "a", "an", "of", "and", "or", "in", "on", "at", "to", "for", "with", "s"}
MAX_PER_SHOT = 3          # the shot's reference slots: characters first, then the location, then props


def _tokens(name: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9']+", name.lower().replace("’", "'")) if t not in STOP and len(t) > 1]


def mentions(entity: dict, text: str) -> bool:
    """The entity's name (every distinctive word of it) appears in the text, whole words only: 'Mom' in 'Mom stands', 'Cereal box' in 'the Schmellog's Trash Cereal box'."""
    low = text.lower().replace("’", "'")
    toks = _tokens(entity["name"])
    return bool(toks) and all(re.search(rf"\b{re.escape(t)}(?:'s|s|es)?\b", low) for t in toks)


def link(p: "Project", shot: dict) -> list[str]:
    """Entity ids named in the shot's keyframe prompt (what is visible in the frame), best first, at most MAX_PER_SHOT."""
    text = shot.get("keyframe_prompt") or shot.get("description") or ""
    found = [e for e in p.data.get("entities", []) if text and mentions(e, text)]
    found.sort(key=lambda e: ENTITY_PRIORITY.get(e["entity_type"], 9))
    return [e["id"] for e in found[:MAX_PER_SHOT]]


def auto_link_all(p: "Project", only_unrendered: bool = False) -> dict[str, list[str]]:
    """Give every shot that has no references listed the ones its prompt names. Returns {shot id: [entity names]} for the shots changed."""
    changed: dict[str, list[str]] = {}
    for s in p.data["shots"]:
        if s.get("entities"):
            continue
        if only_unrendered and s["stages"]["keyframe"]["status"] in ("done", "generated"):
            continue
        ids = link(p, s)
        if ids:
            s["entities"] = ids
            changed[s["id"]] = [p.entity(i)["name"] for i in ids]
    if changed:
        p.save()
    return changed


# carried over when a re-saved plan leaves a field out for a shot that is plainly the same one (same position and title): Qwen's re-saves kept dropping them
CARRY = ("entities", "audio_start", "audio_end", "scene_id", "reference_assets", "video_family", "continuity", "segment_prompts", "end_from", "end_change", "guide_prompt", "video_loras")


def carry_over(old: dict | None, incoming: dict) -> tuple[dict, list[str]]:
    """`incoming` (what Qwen sent for this shot) plus whatever it left out that the shot already had. Returns (merged, names of fields restored)."""
    if not old or (incoming.get("title") or "").strip().lower() != (old.get("title") or "").strip().lower():
        return incoming, []
    merged, restored = dict(incoming), []
    for k in CARRY:
        key = "reference_assets" if k == "reference_assets" else k
        have = old.get("refs") if k == "reference_assets" else old.get(k)
        if k not in incoming and have not in (None, [], "", {}):
            merged[k] = have
            restored.append(k)
    return merged, restored
