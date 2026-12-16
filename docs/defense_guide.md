# Defense guide

Checked against the code, the saved model files and a copy of the live database from 15 December 2026.
Lines marked **Say** are short enough to speak. The rest is for questions.

## 1. Where to start: the order of the talk

| # | Part | Show | Minutes |
|---|---|---|---|
| 1 | The problem and who it helps | live site | 1 |
| 2 | Live demo: one vacancy, one CV | `/`, `/cv` | 2 |
| 3 | The whole system in one picture | diagram in section 3 | 1 |
| 4 | Data: collect, clean, label, store | `clean.py`, one database row | 3 |
| 5 | Models: baselines, training, results | results tables | 4 |
| 6 | Serving, logging, weekly retraining | `/monitor` | 2 |
| 7 | Weak points and what we would do next | – | 1 |

Start with the demo. After the professor has seen a result, every later part answers "how did it get that?"
The minutes are a suggestion: adjust them to your slot. One of you can take parts 1–4 and the other 5–7, but
**both** must be able to explain any part.

## 2. Opening

**Say:** "Students in Uzbekistan see IT job posts but often can't tell which level a job is or what it should pay.
Many posts hide the salary. Our site reads a vacancy and estimates the level and the monthly salary. A second page
reads a CV and suggests the three IT roles that fit it best. The models are simple, course-level models. The work is
in the system around them: it collects new posts every week, logs every prediction, measures its own error on new
posts and retrains itself."

- **Level** is classification: junior, middle or senior. Metric: **macro F1**, because the classes are uneven
  (57% middle, 28% senior, 15% junior) and each one should count the same.
- **Salary** is regression: USD per month. Metric: **MAE**, the average error in dollars.
- **The costly mistake** is promising too much money, so we also track the share of posts we overestimate by more
  than 30%.

**Demo text** (real output of v3: middle, about $1,290, range $770–$1,670):

```
Python Developer
Our company in Tashkent is looking for a backend developer for the payments team.
Requirements: from 2 years of experience with Python and Django, PostgreSQL, Docker and REST API.
We offer an office in the centre and a friendly team. Salary 1500-2000 USD.
Contact: @some_hr, +998 90 123 45 67
```

**Demo CV:** `Skills: Python, Django, PostgreSQL, Docker, Git` → backend 92%, fullstack 7%, data / ml 1%.

## 3. The whole system

```
OFFLINE, every Monday                                   ONLINE, every request
Telegram + hh.uz                                        user pastes text
   ↓ collect.py: remove personal data, group reposts       ↓ check the input
raw_posts                                               saved scikit-learn Pipeline
   ↓ extract.py: Gemini labels and translates              ↓
vacancies, translations                                 level + salary shown
   ↓ train.py / retrain.py                                 ↓
model_vN.joblib + .json ────── models/LIVE ──────→      prediction_log
   ↑                                                       │
   └──────────── user corrections become labels ───────────┘
```

**Say:** "There are two halves. Offline, we prepare data and train. Online, we only load the saved model and predict.
Gemini is used offline only. It never makes a prediction for a user."

## 4. Flow 1: collecting data (`collect.py`)

| Source | How | Posts in the live database |
|---|---|---|
| 6 public Telegram channels | the public web pages `t.me/s/<channel>`, no login (`telegram.py`) | 6,459 |
| hh.uz | vacancy pages for 21 IT job categories (`hh.py`) | 1,931 |
| **Total** | | **8,390** |

- **Telegram:** read pages from newest to oldest, about 1.5 seconds apart, and stop at a page where every post is
  already stored.
- **hh.uz:** the search gives vacancy ids, then we open each new vacancy page. We have written permission
  (`hh_permission.md`), wait at least 3 seconds between requests, and say honestly who we are. If the site
  blocks us, the run stops; we never work around it.
- Vacancies that don't look like IT are remembered in `hh_skipped`, so we never download them again.

## 5. Flow 2: cleaning (`jobtracker/clean.py`)

1. **Personal data** (`scrub_pii`), **before saving**: phones, e-mails, @usernames, links and contact names become
   `[phone]`, `[email]` and so on. All job posts are saved through `insert_post`, which calls it. It works with
   patterns, so an unusual name could still get through.
2. **Reposts** (`assign_dup_groups`): the same text after normalising, or TF-IDF cosine similarity of at least
   0.90, counts as one vacancy. Only the first post of a group is labelled and used for training.
3. **Labels** (`llm.py`, Gemini, 10 posts per request, offline): is it an IT job, title, level, years, salary,
   skills. The answer must fit a fixed schema. Our own code then applies the level rule:
   - level named in the post → use it (intern → junior, lead → senior)
   - otherwise years: under 1 = junior, 1 to under 3 = middle, 3 or more = senior
   - otherwise unknown, not used to train the level model
4. **Salary to USD per month** (`to_usd_month`): range → middle; "from X" → X; "up to Y" → Y; fixed rates
   ($1 = 12,500 so'm); per year ÷ 12; per hour × 168; outside $100–$20,000 → dropped.
5. **Translation** (Gemini, offline): posts are in Uzbek, Russian and English. With one language, the model learns one
   vocabulary. Level F1 of Logistic Regression rose from 0.57 to 0.67.
6. **Salary removed from the model's input** (`strip_salary`), inside the Pipeline. Otherwise the model
   would simply read the answer. This is our **leakage guard**.

**How good are Gemini's labels?** On 100 posts, a second AI model (Claude) agreed on 96% of levels and 95% of "is it
IT". On 114 hh.uz posts, Gemini's salary matched hh's own salary field every time. Our own hand check is not filled
in yet, so say that if asked.

## 6. Flow 3: storing and reading (`db.py`, `data.py`)

SQLite, one file. On Railway it sits on a volume (a permanent disk), so it survives restarts and new deployments.

| Table | One row is |
|---|---|
| `raw_posts` | a collected post, personal data removed, with its repost group |
| `vacancies` | Gemini's labels for a post, plus the model and prompt version that made them |
| `translations` | the English text the models read |
| `hh_meta` / `hh_skipped` | hh's own fields / non-IT ids |
| `seeker_posts`, `seeker_roles` | job seekers' skills and wanted role, for testing the CV model (local copy only) |
| `prediction_log` | every prediction, and the user's correction |

**Why SQLite?** One server and a few thousand rows: no separate database server to run.

**Reading for training** (`load_vacancies`): join `raw_posts`, `vacancies` and `translations`; keep IT jobs only;
keep one post per repost group; sort by date; mark posts before **1 September 2026** as train and later ones as
test.

## 7. Flow 4: training (`train.py`)

1. Load 3,421 training vacancies: 2,610 have a level, 3,163 have a salary.
2. Compare every model with **5-fold time-ordered cross-validation** on the training part only. Each fold learns from
   older posts and is checked on the next newer ones.
3. Train the chosen model again on all training rows.
4. Save `model_vN.joblib` (the models) and `model_vN.json` (scores and data information). Versions are never
   overwritten.

**Every model is one Pipeline:** `clean text → TF-IDF → model`. The same object is cross-validated, saved and used
on the site, so text is treated the same way in training and in use.

**TF-IDF** turns text into numbers. A word gets a high weight if it appears in this post but is rare in others. We use
single words and word pairs, so "2 years" is one feature, with up to 20,000 features.

**Why split by date?** "We predict future posts, so we test on later posts. A random split would let the model learn
from the future and give a score that is too good."

## 8. The models

| Model | How it works | Used for |
|---|---|---|
| Dummy | always the most frequent level / the median salary | lowest bar |
| Keyword rule | looks for "senior", "junior" or years of experience | level baseline |
| Keyword median | median salary for posts with the same title keyword | salary baseline |
| Naive Bayes | which words are typical for each class, treating words as independent | level, CV roles |
| **Logistic Regression** | each word adds or removes points per class; points become probabilities | **level (live), CV roles (live)** |
| Linear Regression | salary = sum of word weights | salary |
| **Ridge** | linear regression with a penalty that keeps weights small | **salary (live)** |
| kNN | average of the 10 most similar posts (CV roles: vote of 25) | salary, CV roles |
| Decision Tree | a series of yes/no questions about words | salary |

Settings: Logistic Regression C=30 for level and C=3 for roles, with rare classes weighted up; Ridge alpha=1.
C was chosen by cross-validation.

**Why Ridge and not plain Linear Regression?** "We have up to 20,000 word features and about 3,000 posts. Plain linear
regression memorises noise. The penalty cut the error from $595 to $567."

**What the level model looks at:** in the demo text, the strongest clues for middle are "2 years" and "from 2". For
senior, the top learned words are "senior", "3" and "3 years".

## 9. Results and testing

Each kind of data answers a different question:

| Data | Question | Used |
|---|---|---|
| Cross-validation on train | Which model and settings? | as often as needed |
| Test set (from 1 Sep 2026) | How good is the release, honestly? | **once**, for v1 |
| Newest posts (promotion gate) | Is the new version better than the live one? | at each retraining |
| Each new week | How is the live model doing now? | on `/monitor` |

**Level and salary, cross-validation**

| Level model | Macro F1 | | Salary model | MAE |
|---|---|---|---|---|
| Dummy | 0.24 | | Dummy | $711 |
| Keyword rule | 0.76 | | Keyword median | $711 |
| Keyword rule, ranges fixed | **0.80** | | Linear Regression | $595 |
| Naive Bayes | 0.30 | | **Ridge (live)** | **$567** |
| **Logistic Regression (live)** | 0.72 | | kNN / Decision Tree | $605 / $666 |

**Versions**

| Version | Level model | Result |
|---|---|---|
| v1 | keyword rule | test set, once: F1 0.60, MAE $496 |
| v2 | keyword rule, ranges fixed | beat v1 on 81 new posts: F1 0.75 vs 0.59, MAE $318 vs $369 |
| **v3, live** | **Logistic Regression** | beat v2 on the same 81 posts: F1 0.85 vs 0.75, MAE $314 vs $318 |
| v4 | Logistic Regression, newer data | **not promoted** (92 posts): F1 0.812 vs 0.820, MAE $318 vs $326 |

Salary is Ridge in every version. v3 has no test score of its own, because the test set was already used for v1.
On 68 vacancies published after its release, v3 scored **F1 0.81 and MAE $329**.

**CV role finder** (13 roles)

Training: 3,041 vacancies. The role label comes from the job title by a fixed rule. Pipeline: find known skills (a list of
545) → TF-IDF over skills → Logistic Regression → top 3.

| Model | Right role in top 3 | Macro F1 |
|---|---|---|
| Dummy | 58% | 0.04 |
| Skill vote (baseline) | 87% | 0.39 |
| Naive Bayes / kNN | 90% / 89% | 0.54 / 0.52 |
| **Logistic Regression (live)** | **91%** | **0.62** |

Tested once: 695 later vacancies, **92%** in the top 3; 1,900 real job seekers, **93%**. The second test matters
more, because the model learned from job ads but is used on people's skills. Say also that the dummy already gets 58%
in cross-validation, because backend is so common. On job seekers the macro F1 is only 0.53: rare roles are weaker.

## 10. Flow 5: serving (`app.py`, `service.py`)

1. The user pastes text. `check_input` refuses empty, too long (over 6,000 characters), too short (under 15 words)
   or non-English text, with a clear message.
2. The model, loaded in memory at start-up, predicts the level with a probability, and the salary with a range. The
   range is where the middle half of real salaries fell in cross-validation.
3. The page says whether the post states the level, whether it is a guess, or whether the model disagrees with the post.
4. `prediction_log` gets the Tashkent time, the first 500 characters without contacts, the prediction, the confidence
   and the model version. For a CV we store only the skills found, never the text.
5. The user can correct the answer. The correction is saved as the label of that row.

**Hosting:** Flask with gunicorn, in Docker, on Railway, with HTTPS. Railway restarts it after a crash. Secrets are
Railway variables, not in git.
**Roll back:** set `MODEL_VERSION=v2` in Railway. `/health` shows the version being served.

## 11. Flow 6: the weekly loop (`weekly.py`, `retrain.py`)

Every Monday after 06:00: **backup → collect → label → translate → retrain → gate.**

The candidate trains on all posts except the newest week, plus user corrections. Then it and the live model are scored on that
same newest week. **It goes live only if it is not worse on either target and better on at least one.**

**Say:** "Last Monday the system trained v4. It was better on salary but slightly worse on level, so it was
refused and v3 stayed. Nobody had to decide that by hand."

## 12. Hard questions, with honest answers

**Your keyword rule has a better CV score (0.80 vs 0.72). Why is Logistic Regression live?**
"The gate decides, on posts neither version had seen, and there it won 0.85 to 0.75. It also improves with more data: from
0.58 on the oldest fold to 0.86 on the newest, where it beats the rule. And when a post states no level and no years,
it scores 0.58 and the rule 0.13. But the gate had only 68 posts with a level, so our evidence is limited."

**The level label comes from level words and years, and the model sees those words. Isn't it just reading the answer?**
"Often, yes. 56% of labelled posts name the level and 39% give years. We measured it: with those clues removed, Logistic
Regression gets 0.45, against 0.24 for the dummy. So real prediction from the job content is much harder. That's why the
page separates 'stated in the post' from 'rough guess'."

**Why was the v1 test score (0.60) so much lower than CV (0.76)?**
"The test period is 71% hh.uz posts, while training is 99% Telegram. hh.uz writes '1–3 years', and our rule read the
3 and said senior. We found it after the release, fixed it in v2, and did not score the test set again."

**Why did you use Gemini if this is an ML project?**
"Posts in three languages have no labels. Gemini prepares the data; our own scikit-learn models learn from it and
make every prediction. If Gemini were down, the site would still work."

**How do you know there is no leakage?**
"We split by date, keep one post per repost group, remove salaries inside the Pipeline, and fit TF-IDF inside each fold.
One small exception: the CV skill list is built once from all training posts, before the folds. It uses no role labels
and no test posts."

**Why is the live error lower than the offline one?**
"The live model has more training data than the early folds. Also, newer posts have lower salaries, so the errors are
smaller in dollars. It isn't all good: in the newest week we overestimated 15 of 30 salaries by more than 30%."

**If I run `python train.py` now, do I get v3?**
"It rebuilds from the database, but it picks the best CV score, which is the keyword rule for level. For v3's model types:
`python train.py --level logistic_regression`. v3 itself came from `retrain.py`, which also used newer posts."

**What does the 99% confidence mean?**
"It is the model's own probability. We haven't checked whether 99% really means right 99 times in 100."

## 13. Weak points to say before they are found

- Salary is hard to predict: the live error is about $330, and the model often guesses too high.
- Gemini made the labels. We still owe a human check.
- The evaluation samples for new versions are small: 68 to 85 posts with a level.
- Posted salaries are not paid salaries, and many posts hide them.
- English input only.

**Next steps:** more weekly data, human-checked labels, and more user corrections (only 2 so far).

## 14. Before the defense

- [ ] At least 10 people outside the pair use the site (hard rule). The log has 62 predictions, including our own tests, and does not count people.
- [ ] Fill in the hand labels and the causes in the error-analysis files.
- [ ] Finish the swap-and-break report, the README Team section and the final report.
- [ ] Open the site on a phone, and record a **backup video** of the demo.
- [ ] Each of you explains sections 7, 9 and 12 aloud without reading.
- [ ] On the day: open `/health`, run the demo text once, and read the newest numbers on `/monitor`.

**Files to have open:** `jobtracker/clean.py`, `jobtracker/models.py`, `train.py`, `jobtracker/service.py`,
`docs/experiment_log.md`.
