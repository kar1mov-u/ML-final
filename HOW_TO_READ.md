# How to read this project

A guide for anyone opening the repo for the first time: a partner preparing for the viva,
a grader, or the pair that attacks us in swap-and-break. It tells you **what to read, in what
order, and what to notice**, and points to the detailed docs instead of repeating them.

- Want to run it, deploy it, or see the architecture diagram? → `README.md`.
- Want the course rules we follow? → `CLAUDE.md` and `ML_Final_Project_Handbook.pdf`.

---

## 1. The project in 30 seconds

A student pastes an IT job post from Uzbekistan, in English. The web app answers:

- **level**: junior / middle / senior (classification, metric: macro F1)
- **salary**: USD per month with a range (regression, metric: MAE in USD)

A second page, `/cv`, takes a CV and suggests the 3 IT roles that fit its skills best.

To get there we:

1. **collect** public job posts (Telegram channels + hh.uz),
2. **remove personal data** before anything is saved,
3. **group reposts** so one vacancy counts once,
4. let **Gemini label** each post (level, salary, skills) and **translate** it to English. The LLM only prepares the data and never makes a prediction for a user,
5. **train simple scikit-learn models** on the English text → labels,
6. **serve** the saved model in a Flask app that **logs every prediction**,
7. every week: collect new posts → measure the live error → **retrain**, and promote the new model **only if it wins**.

Remember one sentence: **the model is simple; the software around it is real.**

---

## 2. Two worlds: offline and online

Most confusion goes away once you see that the code splits into two parts that only meet
at the **model files** and the **database**.

```
           OFFLINE (weekly, started on Monday)                  ONLINE (every request)
┌──────────────────────────────────────────────────────┐    ┌──────────────────────────────┐
│ collect → scrub PII → raw_posts → dedupe → Gemini    │    │ user text                    │
│   → vacancies + translations → train.py / retrain.py │    │   → check_input              │
│        → models/model_vN.joblib + .json + LIVE ──────┼───►│   → Predictor (sklearn only) │
└──────────────────────────────────────────────────────┘    │   → prediction_log           │
                         ▲                                  └──────────────┬───────────────┘
                         └──────── user corrections (labels) ◄─────────────┘
```

| | Offline | Online |
|---|---|---|
| Entry points | `collect.py`, `extract.py`, `train.py`, `retrain.py`, `weekly.py` (runs the others) | `app.py` |
| Uses Gemini? | yes, for labels and translations | **never** |
| Writes | `raw_posts`, `vacancies`, `translations`, `hh_meta`, model files | `prediction_log` |

---

## 3. Map of the repo

```
app.py              ONLINE  – Flask routes only (/, /feedback, /cv, /dashboard, /monitor, /health)
collect.py          OFFLINE – new posts from Telegram and hh.uz
extract.py          OFFLINE – Gemini: labels; --translate makes the English text
train.py            OFFLINE – compare models with CV, save model_vN (the one-command rebuild)
retrain.py          OFFLINE – new candidate + promotion gate
tune.py             OFFLINE – proof of the model settings by CV (measures only, changes nothing)
weekly.py           OFFLINE – backup → collect → extract → translate → retrain, and its Monday timer

jobtracker/         the library; everything above imports from here
  config.py           settings: channels, TEST_START date, model names (secrets come from .env)
  db.py               SQLite tables + insert_post (the only way job posts get into the DB)
  telegram.py, hh.py  the two collectors
  clean.py            privacy, reposts, salary removal (leakage guard), salary → USD, English check
  llm.py              Gemini: fields, prompts, resumable calls, level label rule
  data.py             load unique IT vacancies, date split, metrics (defined once, used everywhere)
  models.py           every level/salary candidate as ONE Pipeline; model files and models/LIVE
  roles.py            the CV role finder
  service.py          what the app does: input checks, prediction, log, feedback, dashboard, monitoring

templates/, static/ the web pages
tests/              pytest: cleaning, hh parsing, models, roles, the app
models/             model_v0…v3, roles_v1 (.joblib + .json) + LIVE (which version is served)
docs/               the paperwork graders look for (see §8)
notebooks/data_exploration.ipynb  the data step by step: cleaning funnel, targets, traps (train only)
notebooks/eda.ipynb model checks: learning curve, worst errors, label check
data/               jobs.db + logs. NOT in git
```

---

## 4. Reading order

Each step builds on the one before. A careful read takes an afternoon.

### Step 1: the rules (15 min)
1. **`CLAUDE.md`**, sections "Chosen project" and "Hard rules". Every design choice in the code
   comes back to one of these rules.
2. **`jobtracker/config.py`**. Notice `TEST_START = "2026-09-01"`: the split date never moves.

### Step 2: the data, from the source to the table (45 min)
3. **`jobtracker/db.py`**: the tables. Notice that `insert_post` calls `scrub_pii`, so a job post
   cannot be saved unscrubbed.
4. **`jobtracker/clean.py`**: several jobs live here; keep them apart:
   - `scrub_pii`: privacy, runs **before saving**.
   - `normalize`, `text_hash`, `assign_dup_groups`: reposts (same hash, or TF-IDF cosine ≥ 0.90) → one `dup_group`.
   - `strip_salary`: the **leakage guard**, runs **inside the model Pipeline**.
   - `to_usd_month`: range → midpoint, "from X" → X, fixed currency rates, per year/hour → per month,
     absurd values → missing.
   - `is_english`: the app's language check.
5. **`jobtracker/telegram.py`**: how the public `t.me/s/<channel>` pages are read.
6. **`jobtracker/hh.py`**: the polite crawler (≥3 s delay, honest User-Agent, stops when blocked; the
   search URL is the only query-string URL). Read `docs/hh_permission.md` next to it.

### Step 3: labels and translation (30 min)
7. **`jobtracker/llm.py`**: `Extraction` = the fields Gemini must fill, `SYSTEM_PROMPT` = the label rules.
   10 posts per request, saved after every request (resumable). `final_level()` applies the **level
   rule in code**: named level → years → unknown. `translate()` makes the English text the models read.

### Step 4: the ML core (1 hour, the most important part for the viva)
8. **`jobtracker/data.py`**: `load_vacancies` keeps **one post per dup group** and adds the `split`
   column by date, so no repost can sit on both sides. The metrics are here too (`macro_f1`,
   `overestimated_30`, `evaluate`).
9. **`jobtracker/models.py`**: every candidate is `make(model, features)` = `Pipeline([clean → TF-IDF → model])`.
   The smart baselines (`KeywordLevelRule`, `KeywordSalaryMedian`) are written as sklearn estimators, so
   they go through the same CV as the real models. The second half is the model registry:
   `model_vN.joblib`, `model_vN.json`, `models/LIVE`. Versions are never overwritten.
10. **`train.py`**: follow `main()`: load → `TimeSeriesSplit(5)` CV on **train only** → refit the
    winner → save. `--final` scores the test set, and `models.released()` makes sure it happens **only once**.
11. **`jobtracker/roles.py`**: the CV role finder: `role_from_title` (label rule) → `SkillFinder` →
    TF-IDF over skills → Logistic Regression → top 3 of 12 roles.

### Step 5: serving (30 min)
12. **`jobtracker/service.py`**: `check_input` (wrong type / empty / too long / too short / not English →
    message), `Predictor.predict` (level + reason, salary + range), `log_prediction` (scrubbed, first 500
    characters, Tashkent time), `save_feedback` (user corrections → `label`), `live_metric` (monitoring).
13. **`app.py`**: the routes. Notice `get_predictor()`: if `models/LIVE` changes, the app loads
    the new version on the next request, and if that fails it keeps serving the old one.

### Step 6: the loop after release (20 min)
14. **`retrain.py`**: held-out = newest week; the candidate trains on everything older **plus user
    corrections**; `beats()` = not worse on either target and better on at least one. Every decision
    goes into `docs/promotion_log.md`.
15. **`weekly.py`**: the Monday job. The week is marked as done **before** the job starts, so a crash
    cannot restart it again and again.

### Step 7: proof that it works
16. **`tests/`**: read the test names; each one guards a rule (see §6).
17. **`docs/experiment_log.md`**: the story of every run, failures included.

---

## 5. Follow one job post end to end

The best way to check you understand it: trace a single post (the ids are only an example).

| # | What happens | Where |
|---|---|---|
| 1 | Post `8431` is downloaded from `t.me/s/uzdev_jobs` | `telegram.collect_channel` |
| 2 | Phone, e-mail, @username, links, contact name → `[phone]`, `[email]`… | `clean.scrub_pii` (called by `db.insert_post`) |
| 3 | Row saved in `raw_posts` (unique on source + channel + msg_id) | `db.insert_post` |
| 4 | It is the first post of its group, so `dup_group` = its own id; later reposts get the same number | `clean.assign_dup_groups` |
| 5 | Only the first post of a group goes to Gemini, 10 posts per request | `llm.pending_posts`, `llm.extract` |
| 6 | Answer validated, level rule applied, salary → USD/month | `llm.Extraction`, `llm.final_level`, `clean.to_usd_month` |
| 7 | Row saved in `vacancies` with `extracted_json`, `llm_model`, `prompt_version` | `llm.save` |
| 8 | IT vacancies are translated to English → `translations` | `llm.translate` |
| 9 | Posted before 2026-09-01 → `split = "train"` | `data.load_vacancies` |
| 10 | Used in 5-fold time-ordered CV; salary numbers removed from its text first | `train.py`, `models.clean_texts` |
| 11 | Model saved as `model_vN`, `LIVE` points to it | `models.save`, `models.set_live` |
| 12 | A student pastes a similar post → checked → predicted → logged | `app.answer` → `service.py` |
| 13 | The student corrects the level to senior → `prediction_log.label` | `service.save_feedback` |
| 14 | Next Monday this correction is an extra training row for the candidate | `retrain.feedback_rows` |

---

## 6. Where each rule is enforced in the code

Graders and the viva will ask "how do you know there is no leakage?" and similar questions. Point at the code:

| Rule | Enforced by | Tested by |
|---|---|---|
| No personal data stored with job posts | `db.insert_post` always calls `clean.scrub_pii` | `test_clean.py::test_scrub_*`, `test_hh.py::test_stored_text_is_scrubbed` |
| The CV text is not stored | `service.log_roles` logs only the skills found | `test_roles.py::test_cv_page_logs_skills_not_the_cv` |
| Split by date, not random | `config.TEST_START`, `data.load_vacancies` | `test_models.py::test_split_by_date` |
| Reposts never cross the split | `clean.assign_dup_groups` + `load_vacancies` keeps one post per group | — |
| No salary leakage into the input | `models.clean_texts` → `clean.strip_salary`, **inside** the Pipeline | `test_clean.py::test_strip_salary_*` |
| Model choice by CV on train only | `train.py` (`TimeSeriesSplit`, only `train` rows) | — |
| Test set used once | `train.py --final` + `models.released()` refuse a second time | — |
| Same preprocessing in training and serving | one `Pipeline` object is saved and loaded as it is; no LLM at serving time | `test_models.py::test_every_candidate_trains_and_predicts` |
| Bad input never crashes | `service.check_input`, `check_feedback`, `check_cv` | `test_app.py::test_input_checks`, `test_feedback_checks`, `test_roles.py::test_cv_input_checks` |
| A broken model file never takes the app down | `app.get_predictor` | `test_app.py::test_health_and_missing_model_keeps_current` |
| A new version only if it beats the live one | `retrain.beats` on the same held-out posts | — |
| Polite, permitted scraping | `hh.Client` (delay, User-Agent, stop on block) | `test_hh.py::test_search_is_the_only_query_url` |
| Secrets out of git | `.env` (gitignored), read in `config.py` | — |

---

## 7. Key ideas explained simply

- **Pipeline**: a chain `clean → TF-IDF → model` saved as **one object**. CV, the saved file
  and the app all use the same chain, so text is prepared the same way in training and serving.
- **TF-IDF**: turns text into numbers: words frequent in this post but rare overall get high weight.
  We use single words and word pairs (`ngram_range=(1, 2)`).
- **TimeSeriesSplit**: CV where each fold trains on older posts and validates on the next ones,
  like the real situation (predicting future posts).
- **Dummy vs smart baseline**: dummy = always the most frequent level / median salary.
  Smart = a simple rule a human would write (keyword → level, median salary per title keyword).
  If a model cannot beat them, we say so (v1 shipped the keyword rule because it won the CV).
- **Macro F1**: average F1 over junior, middle and senior, so a rare level counts as much as a common one.
- **MAE**: average absolute salary error in USD. We also track **over30** = share of posts where we
  promise >30% too much (the costly mistake for a student).
- **Ridge**: linear regression with a penalty that keeps the weights small. With thousands of word
  features and a few thousand posts, plain linear regression overfits.
- **Promotion gate**: the new model must not be worse on either target and must be better on at
  least one, on the **same** newest week, before `models/LIVE` switches to it.

---

## 8. The paperwork (`docs/`)

| Week | File | What it answers |
|---|---|---|
| 9 | `data_plan.md`, `first_50_rows.csv`, `hh_permission.md` | Where does the data come from, is it allowed? |
| 10–15 | `experiment_log.md` | Every run, CV only, failures kept |
| 11, 13 | `error_analysis_level.md`, `error_analysis_salary.md` | The 20 worst predictions and their causes (causes still to fill in) |
| 12 | `labels/label_check.md`, `labels/hand_labels.csv` | How good are Gemini's labels? (AI second check done, hand labels still to fill in) |
| 13 | `decision_note.md`, `release_checklist.md`, `model_card_v1.md` | What shipped as v1 and why |
| after v1 | `model_card_v3.md`, `model_card_roles_v1.md`, `promotion_log.md` | What is live now, and each promotion decision |
| 14 | `monitoring_report.md` (draft), `swap_and_break.md` (empty) | Live vs offline, attacks |

---

## 9. Learn it by running it

Reading is faster when you can poke at it. With the venv active and `data/jobs.db` present:

```bash
python -m pytest                          # all should pass
python train.py --cv-only                 # compares every level and salary model, saves nothing
python app.py                             # open http://127.0.0.1:8000, paste a vacancy in English
```

Small experiments that teach a lot:
- Paste a post, then the same post with "Senior" changed to "Junior". Does the model follow the word?
- Paste a post with "3000$" in it, then without. The salary should **not** change (leakage guard).
- Paste "hello", then a post in Russian. Which checks in `check_input` answered?
- `MODEL_VERSION=v1 python app.py`, then open `/health`: an older version is served (this is a rollback).
- `sqlite3 data/jobs.db "SELECT * FROM prediction_log ORDER BY id DESC LIMIT 5;"`

---

## 10. Questions to be able to answer (viva check)

1. Why split by date and not randomly? What would go wrong with a random split here?
2. How do reposts end up on one side of the split only?
3. Why is the salary removed from the input text, and where exactly does that happen?
4. Why is Gemini used for labels but not for serving?
5. How did you check that Gemini's labels are right? What was the agreement?
6. What are the dummy and smart baselines, and by how much does the live model beat them? Why is v3 live although the rule has the better CV score?
7. Why macro F1 and not accuracy? Why MAE and the over-30% share?
8. Why Ridge instead of plain linear regression? Why are all posts translated to English?
9. How do you guarantee the test set is scored only once?
10. What happens if the server reboots? If a new model file is broken? How do you roll back?
11. How does a user's correction become training data?
12. When does a new version replace the live one? What happened with v2, v3 and v4?
13. Live error vs offline error: is there a gap, and why?
