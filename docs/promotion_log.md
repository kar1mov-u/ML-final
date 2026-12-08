# Promotion log

Written by `retrain.py`, one row per candidate, promoted or not. Never delete rows.
Scores are on the same held-out week for both models (level macro F1 / salary MAE in USD).

| Date | Live | Candidate | Held-out week | Live score | Candidate score | Promoted? |
|---|---|---|---|---|---|---|
| 2026-12-09 | v1 | v2 | 2026-11-24 (81 posts) | 0.5879 / 368.59 | 0.7507 / 317.82 | yes |

v2 (2026-12-09): level = `keyword_rule_ranges` (experience range read by its lower number, experiment log row 44), salary = Ridge retrained on all posts up to 24 Nov. Held-out: every post collected after the v1 release data (24 Nov 18:03 – 5 Dec, `retrain.py --days 11`), seen by neither model; the newest 7 days alone had only 20 posts (10 with a level). Over30: v1 48%, v2 30%. Run on Railway; files copied into git (same sha256).
