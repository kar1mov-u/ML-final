# Monitoring report (week 14, one page)

**DRAFT: numbers read on 2026-12-15 from `/monitor` and the weekly job log. Update before submitting.
Places marked TODO need the two of us.**

## Users and predictions per day
60 level/salary predictions and 2 CVs since 19 Nov. Two user answers: 1 correction, 1 "my real role".

| Day | 19 Nov | 26 Nov | 27 Nov | 30 Nov | 1 Dec | 9 Dec | 10 Dec | 11–15 Dec |
|---|---|---|---|---|---|---|---|---|
| Predictions | 8 | 1 | 1 | 21 | 10 | 18 | 1 | 0 |

Only 19 predictions came on or after release day (9 Dec), and none since 10 Dec. The log stores no
user id (privacy), so it counts predictions, not people. It also includes our own tests.
**TODO:** number of users outside the pair (target: at least 10), counted by us: ____

## Live metric next to the offline metric
Live = v3's error on vacancies published after v3 was created. Offline = cross-validation on the train part.

| v3 | Posts | Level macro F1 | Salary MAE |
|---|---|---|---|
| Offline (CV) | 2,610 with level / 3,163 with salary | 0.723 | $567 |
| Live, 9–13 Dec | 68 | **0.811** | **$329** |

Live is better than offline. The likely reasons:
- **The model has more data now.** Early CV folds learn from few, old posts (F1 0.58); the newest fold
  scores 0.86. The CV average hides this trend.
- **The posts are different.** This week's collection stored 230 posts from hh.uz and 20 from Telegram; the train part is
  99% Telegram. hh.uz states the years of experience on its vacancies, which makes the level easier to find.
- **Salary:** we saw the same at the v1 release ($496 on test vs $567 in CV): newer posts have lower
  salaries, and lower salaries give smaller errors in dollars.

The salary result is not all good news: in the newest week (from 6 Dec) v3 overestimated **15 of 30** salaries
by more than 30% (CV: 40%). That is the costly mistake for a student, and a lower MAE hides it.
These are also one week's numbers, so they will move. The labels come from Gemini, not from people.

## Inputs unlike the training data
- 31 of 60 inputs name no level and no years (about 25% of our collected posts do). For these the answer is
  close to a guess; the app shows the model's confidence, which is lower for such posts.
- Texts that are not English, too short or too long are refused before prediction and are not logged, so we
  cannot count them.

**TODO:** look through the log for non-IT posts and odd texts: ____

## Model decisions (promotion gate)
Both versions are scored on the same posts, which neither has seen. Full log: `docs/promotion_log.md`.

| Gate | Posts | Live: F1 / MAE | Candidate: F1 / MAE | Promoted? |
|---|---|---|---|---|
| v1 → v2, 9 Dec | 81 | 0.588 / $369 | 0.751 / $318 | **yes** |
| v2 → v3, 9 Dec | 81 | 0.751 / $318 | 0.852 / $314 | **yes** |
| v3 → v4, 14 Dec | 92 | 0.820 / $326 | 0.812 / $318 | **no** |

v4 is v3 retrained on newer posts. It was better on salary but slightly worse on level, and the gate
does not allow a loss on either, so v3 stays live. Both differences are small.
