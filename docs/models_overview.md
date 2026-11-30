# All our models on one page

## What happens when a user presses "Estimate"

```
pasted text
   │
   ▼
1. SIMPLE CHECKS        empty? not text? > 6,000 chars? < 15 words?        → error message
   │
   ▼
2. INPUT CHECK (3 learned checks, models/input_check.joblib)
   a. word overlap      < 56% of words seen in real vacancies              → refused
   b. "is it a vacancy?" score < 0.27                                      → refused
                         score 0.27–0.37                                   → estimate + warning
   c. "is it IT?"        score < 0.36                                      → estimate + warning
   │
   ▼
3. LEVEL MODEL          junior / middle / senior + "because …" reasons
4. SALARY MODEL         about $X; half of similar jobs pay $low – $high
   │
   ▼
5. LOG                  prediction_log (text without personal data, prediction, model version)
```

## The models

| # | Model | Question | Trained on | How it works | Score (CV, train part) | Live? |
|---|---|---|---|---|---|---|
| 1 | **Level, v0** (smart baseline) | junior / middle / senior? | nothing to learn, a rule (most frequent level as fallback) | level word in the text wins, else years asked for (<1 junior, 1–3 middle, 3+ senior) | macro F1 0.75 | **yes, now** |
| 2 | **Salary, v0** (smart baseline) | USD per month? | 3,163 train posts with a salary | median salary of posts with the same title keyword ("python", "qa" …) | MAE $699 | **yes, now** |
| 3 | **Level, v1 candidate** (`stated_or_guessed`) | junior / middle / senior? | 2,610 train posts with a known level | if the post names a level or asks for N years → that (the label rule); otherwise a logistic regression on the **job content only** (level words and years hidden) guesses | total 0.815; stated (94% of posts) ~85% right; **guessed (6%) 48% right** | at release (week 13) |
| 4 | **Salary, v1 candidate** | USD per month? | 3,163 train posts with a salary | Ridge (linear regression) on TF-IDF + 7 hints (v2 reading), learns log(salary) | MAE **$522**, 27% overestimated | at release (week 13) |
| 5 | **Input check: vacancy?** | is the text an employer's vacancy? | 4,526 vacancies vs 281 ads/meetups + 2,128 job-seeker posts | logistic regression on TF-IDF | 99.9% of real vacancies not refused; 75% of job seekers refused | **yes, now** |
| 6 | **Input check: IT?** | is it an IT job? | 3,421 IT vs 1,105 non-IT vacancies | logistic regression on TF-IDF | 95% of IT jobs no warning; 78% of non-IT warned | **yes, now** |
| 7 | **Input check: word overlap** | is it like our data? | words in ≥3 real vacancies | share of the text's words we have seen | 99% of real vacancies pass | **yes, now** |

Also compared, not used (experiment log): dummy (always middle / median salary), Naive Bayes, plain
logistic regression, kNN, decision tree, Naive Bayes + hints, kNN + hints.

**The 7 level hints** = yes/no: mentions senior? middle? junior? asks for no years? <1 year? 1–3? 3+?
Version 2 (`read_years`) also reads "от 2-х лет", "опыт не требуется" (= 0 years), "от года" and "#junior_dev".
Skills: tried a skill-count feature, +0.005 only; skill names already help through the TF-IDF words.

## The honest truth about the level
The level label was made from level words and years of experience, so most of the level "score" is
reading what the post says. With those clues hidden, the job content alone predicts the level with
macro F1 **0.45** (dummy 0.24). The app therefore says "stated in the post" or "rough guess".
Salary is the real prediction: MAE $522 vs $698 for the smart baseline.

## Where each model's labels come from
- Level, salary, is-vacancy, is-IT: **Gemini** read every post and filled these fields (data cleaning
  only). Checked on 100 posts by a second AI (Claude): 96% agreement on level, 99% on salary.
- Job-seeker examples: real UstozShogird seeker posts, only skills / profession / goal kept.

## How they are trained
| Model | Command | Data split |
|---|---|---|
| Level + salary | `python train.py` (`--cv-only` = compare only; `--final` = release, scores the test set once) | train = posts before 2026-09-01; test = after, locked |
| Input check | `python -m scripts.train_input_check` | train period only |
| After release | `python retrain.py` (weekly job runs it): v2 replaces v1 only if better on the newest week | newest week held out |

All use 5-fold time-ordered cross-validation (learn on older posts, check on newer ones).

## When they work well, and when not
| Works well | Works badly (known, measured) |
|---|---|
| The post names the level → level F1 0.86 | Post states neither level nor years → level F1 0.70 (was 0.55 before better experience reading) |
| Uzbek posts → level 0.87, MAE $384 | English posts → MAE $737 (they pay most and vary most) |
| Russian posts are the most common in the data (47%) | Russian level F1 only 0.77 (cause still open) |
| Normal-length employer vacancies (99.9% accepted) | Russian job-seeker messages are not refused (seeker examples are Uzbek) |
| Salary for typical jobs ($500–$2,000) | Salary can't know company budget: the same role pays 2× between companies |
| | More data won't help much: the learning curve is flat |
