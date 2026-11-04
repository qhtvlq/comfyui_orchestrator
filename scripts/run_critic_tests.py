#!/usr/bin/env python3
"""Score the critic on critic_tests/{bad,good}.

  python scripts/run_critic_tests.py [--set bad|good|all] [--check kf_anatomy] [--note "why I changed the prompt"]

Each asset has a label file next to it (same name, .json):
  {"check": "kf_anatomy", "defect": "raccoon has two tails", "item": "tails", "location_hint": ["right", "behind", "tail"],
   "shot_description": "...", "prompt": "...", "reference": "other_file.png", "keyframe": "kf.png"}
Reported: detection rate on the bad set, false-fail rate on the good set, and whether the finding's location/item is right.
A prompt revision is worth keeping only if detection improves without a large jump in false fails — results are saved with a
hash of prompts/critic/*.txt and compared with the previous run.
"""
import argparse, asyncio, hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orchestrator.app import App  # noqa: E402

EXT = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm", ".mov"}


def prompt_hash() -> str:
    h = hashlib.sha1()
    for f in sorted((ROOT / "prompts/critic").glob("*.txt")):
        h.update(f.read_bytes())
    return h.hexdigest()[:10]


def assets(kind: str):
    for f in sorted((ROOT / "critic_tests" / kind).iterdir()):
        if f.suffix.lower() in EXT and f.with_suffix(".json").exists():
            yield f, json.loads(f.with_suffix(".json").read_text())


def location_ok(res: dict, label: dict) -> tuple[bool, bool]:
    """(item correct, location correct) among the critical findings."""
    crit = [f for f in res["findings"] if f["severity"] == "critical"]
    item = label.get("item", "").lower()
    hints = [h.lower() for h in label.get("location_hint", [])]
    item_ok = (not item) or any(item in (f["item"] + " " + f["observed"]).lower() for f in crit)
    loc_ok = (not hints) or any(any(h in (f["location"] + " " + f["item"]).lower() for h in hints) for f in crit)
    return item_ok, loc_ok


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="all", choices=["bad", "good", "all"])
    ap.add_argument("--check", help="only assets whose label uses this check")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    A = App()
    A.vram.log = lambda m: None
    await A.vram.to_planner("critic tests")
    rows = []
    for kind in (["bad", "good"] if a.set == "all" else [a.set]):
        for f, label in assets(kind):
            for check in (label.get("checks") or [label.get("check", "kf_anatomy")]):
                if a.check and check != a.check:
                    continue
                t = time.time()
                res = await A.critic.run_labeled(f, {**label, "check": check}, ROOT / "critic_tests" / "results" / "work" / f"{f.stem}_{check}")
                item_ok, loc_ok = location_ok(res, label) if kind == "bad" else (None, None)
                rows.append({"set": kind, "file": f.name, "check": check, "verdict": res["verdict"], "critical": res["critical"],
                             "minor": res["minor"], "item_ok": item_ok, "location_ok": loc_ok, "secs": round(time.time() - t, 1),
                             "findings": [f"{x['severity']}: {x['item']} @ {x['location']}" for x in res["findings"]][:4], "defect": label.get("defect", "")})
                r = rows[-1]
                mark = ("DETECTED" if r["verdict"] == "fail" else "MISSED  ") if kind == "bad" else ("false-fail" if r["verdict"] == "fail" else "ok       ")
                print(f"{kind:4} {mark} {r['file'][:34]:34} {check:14} {r['verdict']:6} loc={'-' if loc_ok is None else ('Y' if loc_ok else 'N')} {r['findings'][:1]}", flush=True)
    bad = [r for r in rows if r["set"] == "bad"]
    good = [r for r in rows if r["set"] == "good"]
    det = sum(r["verdict"] == "fail" for r in bad)
    summary = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"), "note": a.note, "prompt_hash": prompt_hash(), "model": A.cfg.planner_model,
        "bad_n": len(bad), "detected": det, "detection_rate": round(det / len(bad), 3) if bad else None,
        "location_correct": round(sum(bool(r["location_ok"]) for r in bad if r["verdict"] == "fail") / max(1, det), 3) if bad else None,
        "good_n": len(good), "false_fails": sum(r["verdict"] == "fail" for r in good),
        "false_fail_rate": round(sum(r["verdict"] == "fail" for r in good) / len(good), 3) if good else None,
    }
    res_dir = ROOT / "critic_tests" / "results"
    prev = sorted(res_dir.glob("run_*.json"))
    (res_dir / f"run_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    if prev:
        old = json.loads(prev[-1].read_text())["summary"]
        print(f"\n  vs previous run ({old['when']}, prompts {old['prompt_hash']}): detection {old['detection_rate']} -> {summary['detection_rate']}, "
              f"false-fail {old['false_fail_rate']} -> {summary['false_fail_rate']}")
    if len(bad) < 30 or len(good) < 20:
        print(f"\n  NOTE: aim for 30+ bad and 20+ good assets (now {len(bad)} / {len(good)}) before trusting these rates.")
    await A.vram.to_idle()


asyncio.run(main())
