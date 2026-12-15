# Model card: v3 (live since 2026-12-09)

- **What it predicts, and for whom:** the level (junior / middle / senior) and the monthly salary in USD of an
  IT job posting in Uzbekistan, for students looking for jobs and the university career centre.
  **Input: the vacancy text in English** (the app rejects other languages; users translate first).
- **What changed since v1:** v2 fixed how the keyword rule reads experience ranges ("1–3 years" → 1, not 3).
  v3 replaces the rule with a learned level model. The salary model type never changed, only its training data.
- **Models:** level = Logistic Regression on TF-IDF (C=30, `class_weight` balanced); salary = Ridge regression
  on TF-IDF. One scikit-learn `Pipeline` each; salary amounts are removed from the text inside the pipeline.
- **Training data:** the same sources as v1 (`docs/model_card_v1.md`), now with all unique IT vacancies from
  18 Feb 2019 to 24 Nov 2026 and 1 user correction: 3,481 rows with a level, 3,585 with a salary. This includes
  the old v1 test period: that test set was used once, for v1, so v2 and v3 have **no test score**. They are
  compared on newer posts instead. Labels and English text come from Gemini (offline only).

## Offline results
CV = 5 time-ordered folds on the train part only (before 2026-09-01), from `models/model_v3.json` and
`train.py --cv-only`:

| Level model | Macro F1 (CV) | | Salary model | MAE (CV) |
|---|---|---|---|---|
| Dummy (most frequent) | 0.236 | | Dummy (median) | $711 |
| Smart baseline (keyword rule, as in v1) | 0.765 | | Smart baseline (keyword median) | $711 |
| Keyword rule, ranges fixed (v2) | **0.796** | | Linear regression | $595 |
| Naive Bayes | 0.295 | | kNN / decision tree | $605 / $666 |
| **Logistic Regression (released)** | 0.723 | | **Ridge (released)** | **$567** |

## Why v3 is live although the rule has the better CV score
The promotion gate decides, not CV: both versions are scored on the same posts that neither has seen
(81 posts collected after the v1 data; 68 with a level, 33 with a salary).

| | Level F1 | Salary MAE | Overestimated by >30% |
|---|---|---|---|
| v2 (keyword rule) | 0.751 | $318 | 30% |
| **v3 (Logistic Regression)** | **0.852** | **$314** | 30% |

Two reasons the order can change: Logistic Regression improves with more data (CV folds, oldest to newest: 0.58,
0.62, 0.74, 0.81, 0.86; it beats the rule on the newest fold, experiment log row 46), and it can guess when a
post states neither level nor years (0.58 vs 0.13 for the rule).
**Caution:** 68 posts is a small sample, so the size of the gain is uncertain, and the $4 salary
difference is too small to mean anything. The level score held on later posts (0.81–0.82,
`docs/monitoring_report.md`).

## Known weaknesses
- **It can contradict the post.** The rule is better when the post names the level (CV 0.79 vs 0.74) or gives
  only years (0.65 vs 0.53). The app says so when the model and the post differ.
- **Salary is often too high:** 40% of posts overestimated by more than 30% in CV, and 50% (15 of 30) in the
  newest week. The app shows a range, not one number.
- **Few junior salaries:** junior posts often hide the salary, so the model saw few of them.
- **English only:** Uzbek and Russian posts must be translated first; a poor translation may change the result.
- **Posted salaries are not paid salaries**, and Telegram + hh.uz are not the whole market.

## What is logged, and who can see it
Time, the first 500 characters of the vacancy text with contacts removed, the prediction, the level's confidence,
the model version, and the user's correction if they send one (`prediction_log`). Only the two of us can read it.

**Correction, 2026-12-15:** `model_v3.json` first listed a level CV score of 0.673, copied by `retrain.py` from v1
(Logistic Regression before tuning). The right score is 0.723. The model itself and the gate result are unchanged.
