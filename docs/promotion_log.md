# Promotion log

Written by `retrain.py`, one row per candidate, promoted or not. Never delete rows.
Scores are on the same held-out week for both models (level macro F1 / salary MAE in USD).

| Date | Live | Candidate | Held-out week | Live score | Candidate score | Promoted? |
|---|---|---|---|---|---|---|
| 2026-12-09 | v1 | v2 | 2026-11-24 (81 posts) | 0.5879 / 368.59 | 0.7507 / 317.82 | yes |
| 2026-12-09 | v2 | v3 | 2026-11-24 (81 posts) | 0.7507 / 317.82 | 0.8515 / 314.13 | yes |
| 2026-12-14 | v3 | v4 | 2026-12-06 (92 posts) | 0.82 / 326.42 | 0.8117 / 317.63 | no |

v2 (2026-12-09): level = `keyword_rule_ranges` (experience range read by its lower number, experiment log row 44), salary = Ridge retrained on all posts up to 24 Nov. Held-out: every post collected after the v1 release data (24 Nov 18:03 – 5 Dec, `retrain.py --days 11`), seen by neither model; the newest 7 days alone had only 20 posts (10 with a level). Over30: v1 48%, v2 30%. Run on Railway; files copied into git (same sha256).

v3 (2026-12-09): level = Logistic Regression on TF-IDF (C=30, tuned by CV on train, experiment log rows 45–46) replaces the if/else keyword rule; salary = Ridge retrained (now incl. 1 user correction). Same held-out posts as the v1 → v2 gate (`retrain.py --level logistic_regression --days 11`). Over30 unchanged (30%). The app now says when the model's level differs from the level the post states.

v4 (2026-12-14): the Monday job's candidate, same model types as v3, trained on posts up to 6 Dec. Better salary, slightly worse level, so the gate kept v3 (held-out rows: 85 with a level, 30 with a salary). Over30: v3 50%, v4 47%. Row copied by hand from the Railway log: on the server `retrain.py` writes this file inside the container, which is replaced at every deploy. The same numbers are in `model_v4.json` on the volume.
