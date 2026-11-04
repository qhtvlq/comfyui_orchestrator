#!/usr/bin/env python3
"""Scan the ComfyUI models folder into model_registry.json and print the report (registered / flagged / categories without scores)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orchestrator import config, registry  # noqa: E402

cfg = config.load()
reg, rep = registry.rescan(cfg.models_dir)
print(registry.summary_report(reg, rep))
print()
for f in sorted(reg["flags"], key=lambda f: f["severity"] != "warn"):
    print(("⚠ " if f["severity"] == "warn" else "· ") + f["msg"])
