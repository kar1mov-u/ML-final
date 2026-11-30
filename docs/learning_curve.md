# Learning curve

Models: level `logistic_regression_hints`, salary `linear_ridge_hints_log`. Validation = newest 20% of the train part (685 posts, from 2025-11-18); never the test set.

| Training posts used | Posts | Level macro F1 | Salary MAE (USD) |
|---|---|---|---|
| 20% | 548 | 0.8486 | 403.2 |
| 40% | 1095 | 0.8469 | 395.34 |
| 60% | 1642 | 0.8496 | 380.07 |
| 80% | 2189 | 0.8436 | 375.03 |
| 100% | 2736 | 0.8466 | 375.57 |

**Reading it:** if the last rows still improve, more data helps (keep collecting weekly); if they are flat, better features or labels matter more than more posts.

**Result (2026-11-30):** level F1 is flat (0.84–0.85) from 20% to 100% of the data, so more posts
will not improve it; the label is mostly read from level words and years. Salary MAE improves from
403 to 375 USD up to 80% of the data and then stops, so more data helps salary only a little.
Next step is therefore better labels (hand-check, fix salary typos found in error analysis), not
more collection. Validation MAE here (375) is lower than the 5-fold CV MAE (524) because these are
recent posts; the early CV folds validate on 2019–2022 posts with fewer examples to learn from.
