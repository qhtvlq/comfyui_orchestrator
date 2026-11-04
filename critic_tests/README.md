# critic_tests

Known-bad and known-good assets used to score the critic prompts (see the main README, "Calibration").

Label file (same name as the asset, `.json`):

```json
{"checks": ["kf_anatomy"], "defect": "raccoon has two ringed tails side by side", "item": "tail",
 "location_hint": ["tail", "right", "behind"], "shot_description": "...", "prompt": "...",
 "reference": "other_file.png", "keyframe": "kf.png", "reference_label": "Elias (character)"}
```

* `checks` — which critic check(s) to run on this asset (`kf_anatomy`, `kf_adherence`, `kf_consistency`, `kf_style`, `kf_technical`, `vid_*`).
* `item` / `location_hint` — what the finding should be about and any of these words must appear in its location.
* Good-set labels need only `checks` (and optionally `note`).

Grow the bad set from real failures: any defect you catch that the critic missed goes in (UI: *Report missed defect*).
Known gaps in this seed set: no video clips yet (a tail appearing mid-shot, face drift), few hand cases.
