# Uzbekistan IT Job Market Tracker
Paste an IT job vacancy from Uzbekistan (in English) and get its level (junior / middle / senior) and an estimated
monthly salary, plus a weekly view of the skills employers ask for. Built for students and the career centre.

Live link: https://web-production-64885b5b.up.railway.app  (also `/cv`, `/dashboard`, `/monitor`)

**CV role finder** (`/cv`): paste a CV and get the skills we recognise, the 3 IT roles they fit best,
and the skills employers often ask for in those roles. The CV text is not stored.

## Result
All models are course models in one scikit-learn `Pipeline` each, trained on the English text of
the posts. Model choice = cross-validation on the training part (5 time-ordered folds, before
2026-09-01); the test set was scored once, at the v1 release. Each model's main setting (C, alpha, k, depth)
was chosen the same way: `python tune.py` reruns that search (it changes no model), tables in `docs/tuning_results.md`.

**Level and salary** (CV on train)

| Model | Level macro F1 | Salary MAE (USD) |
|---|---|---|
| Dummy (most frequent level / median salary) | 0.24 | 711 |
| Smart baseline (keyword rule / title-keyword median) | 0.76 | 711 |
| Keyword rule, experience ranges fixed (v2; code removed 2026-12-17, in git history) | **0.80** | – |
| Naive Bayes | 0.30 | – |
| Logistic Regression (C=30) | 0.72 | – |
| Linear Regression | – | 595 |
| Ridge (linear regression with a penalty) | – | **567** |
| kNN / Decision Tree | – | 605 / 666 |

- **v1** (keyword rule + Ridge), test set scored once: level F1 0.60, salary MAE $496. Level fell
  because the test period is 71% hh.uz posts, whose "1–3 years" the rule read as senior
  (`docs/model_card_v1.md`).
- **Promotion gate** (same 81 posts collected after the v1 data, `docs/promotion_log.md`):

  | | Level model | Level F1 | Salary MAE |
  |---|---|---|---|
  | v1 | keyword rule | 0.59 | $369 |
  | v2 | keyword rule, ranges fixed | 0.75 | $318 |
  | **v3 (live)** | **Logistic Regression** | **0.85** | **$314** |

- **Live metric** (`/monitor`, read 2026-12-15): on the 68 vacancies published after v3 was created, level F1
  **0.81** and salary MAE **$329** (offline CV: 0.72 and $567). Why they differ: `docs/monitoring_report.md`.
- **v4**, trained by the weekly job on 2026-12-14, was **not promoted**: better salary ($318 vs $326) but
  slightly worse level (0.812 vs 0.820) on the same 92 posts.

**CV role finder** (`roles_v1`, `docs/model_card_roles_v1.md`)

| Model | CV top-3 accuracy | CV macro F1 |
|---|---|---|
| Dummy (most frequent role) | 0.58 | 0.04 |
| Smart: each skill votes for its roles | 0.87 | 0.39 |
| Naive Bayes / kNN | 0.90 / 0.89 | 0.54 / 0.52 |
| **Logistic Regression (released)** | **0.91** | **0.62** |

Test, scored once: vacancies from 2026-09-01 top-3 accuracy 0.92; **1,900 real job seekers** (trained
on job ads only) 0.93.

## Architecture
```
Telegram channels ─┐
                   ├─► collect.py ─► raw_posts (personal data removed, reposts grouped)
hh.uz vacancies  ──┘         │
                             ▼
                   extract.py (Gemini: labels only) ─► vacancies
                   extract.py --translate (Gemini: English text) ─► translations
                             │
                             ▼
                   train.py (CV, one Pipeline per target) ─► models/model_vN.joblib + .json, models/LIVE
                             │
                             ▼
                   app.py (estimate, dashboard, monitor) ─► prediction_log (+ user corrections = labels)
                             │
                   weekly.py (Mondays): backup → collect → extract → translate → retrain.py (promotion gate)
```

## Code
| File | What it does |
|---|---|
| `collect.py` | new posts from Telegram channels and hh.uz into the database |
| `extract.py` | Gemini turns each post into labels (level, salary, skills, IT job?); `--translate` makes the English text the models read |
| `train.py` | cross-validates all models, saves the chosen ones as a version |
| `retrain.py` | trains a new candidate; it replaces the live model only if it is better |
| `tune.py` | proof of each model's setting (C, alpha, k, depth) by CV on train; changes nothing, writes `docs/tuning_results.md` |
| `weekly.py` | the weekly job (backup, collect, extract, translate, retrain) and its Monday timer |
| `app.py` | the website: routes only |
| `jobtracker/config.py`, `db.py` | settings, database tables |
| `jobtracker/telegram.py`, `hh.py` | the two collectors (polite: delay, honest User-Agent, stop if blocked) |
| `jobtracker/clean.py` | personal-data removal, salary removal (leakage guard), reposts, salary → USD |
| `jobtracker/llm.py` | the Gemini extraction and its label rules (also: English translation, job seekers' roles) |
| `jobtracker/roles.py` | CV role finder: role label rule, skill finder, role models, `roles_vN` files |
| `jobtracker/data.py` | loading, the date split, the metrics |
| `jobtracker/models.py` | the models (baselines + course models) and saving/loading versions |
| `jobtracker/service.py` | what the app does: input checks, prediction, log, feedback, dashboard, monitoring, CV role finder |
| `notebooks/showcase.ipynb` | **start here:** the whole project in one notebook (data → cleaning → models → v1 test score → promotion gate → live service → role finder); reads saved models only, retrains nothing, runs in ~20 s |
| `notebooks/data_exploration.ipynb` | data exploration step by step (train part only): cleaning funnel, both targets, roles and skills, unusual values, traps from the brief |
| `notebooks/model_checks.ipynb` | model checks (train part only): level reading-vs-predicting, learning curve, 20 worst errors, label check |
| `tests/` | pytest: cleaning, hh parsing, models, roles, the app |

## Data
Public Telegram IT job channels and hh.uz (with permission, `docs/hh_permission.md`): 7,984 posts
(2019 – Nov 2026), 6,679 after removing reposts, 4,375 IT vacancies (3,421 train, 954 test from
2026-09-01). Phone numbers, e-mails, @usernames, links and names are removed before anything is
stored. Gemini reads each post and fills in the labels (data cleaning only, never the served
prediction). A second reading of 100 posts **by another AI (Claude), not by us**, agreed on 96% of levels
(`docs/labels/label_check.md`); the human check (`docs/labels/hand_labels.csv`) is still to do.
Past hh.uz vacancies (before our first crawl) were added once from the Internet Archive's public index;
that one-off code was removed on 2026-12-17 and is in git history (commit `cf2e0f7`, `hh.wayback_ids`).
Posts are in Uzbek, Russian and English, so Gemini also translates every IT vacancy to English
(offline, table `translations`) and the models are trained on English text only: one vocabulary
instead of three (experiment log rows 40–42). The app therefore asks users for English text.

## How to run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # add GEMINI_API_KEY (free, aistudio.google.com/apikey)
python collect.py                  # new posts (first time: --full --pages 150)
python extract.py                  # labels (resumable)
python extract.py --translate      # English text for the models (resumable)
python -m pytest                   # checks
python train.py --cv-only          # compare models (CV on train only)
python train.py                    # save the best as models/model_vN.joblib + .json
python extract.py --seeker-roles   # CV role finder: the role each job seeker wants (its test set)
python train.py --roles --cv-only  # CV role finder: compare role models (CV on train only)
python app.py                      # http://127.0.0.1:8000
```
Try it: paste a post, then the same post with "Senior" changed to "Junior" (does the level follow the word?);
the same post with and without "3000$" (the salary must not change: leakage guard); `MODEL_VERSION=v1 python app.py`
then `/health` (a rollback).

## How to read the code
The code has two halves that meet only at the **model files** and the **database**:
- **Offline** (`collect.py`, `extract.py`, `train.py`, `retrain.py`, `weekly.py`): collect, label with Gemini,
  translate, train, retrain. Gemini is used only here.
- **Online** (`app.py` → `jobtracker/service.py`): check the input, predict with the saved sklearn Pipeline,
  log. No Gemini, no outside call.

Reading order: `CLAUDE.md` (the rules) → `jobtracker/config.py` (`TEST_START`) → `db.py` and `clean.py`
(privacy, reposts, leakage guard, salary → USD) → `llm.py` (labels) → `data.py` (one post per repost group,
date split, metrics) → `models.py` (every candidate is `clean → TF-IDF → model` in one Pipeline; the model
files) → `train.py` → `roles.py` → `service.py` and `app.py` → `retrain.py` and `weekly.py` → `tests/`.

**Where each rule is enforced**

| Rule | Enforced by | Tested by |
|---|---|---|
| No personal data stored with job posts | `db.insert_post` always calls `clean.scrub_pii` | `test_clean.py`, `test_hh.py::test_stored_text_is_scrubbed` |
| The CV text is not stored | `service.log_roles` logs only the skills found | `test_roles.py::test_cv_page_logs_skills_not_the_cv` |
| Split by date, reposts never cross it | `config.TEST_START`, `clean.assign_dup_groups`, `data.load_vacancies` | `test_models.py::test_split_by_date` |
| No salary leakage into the input | `models.clean_texts` → `clean.strip_salary`, **inside** the Pipeline | `test_clean.py::test_strip_salary_*` |
| Model choice by CV on train only; test used once | `train.py` (`TimeSeriesSplit`, train rows), `--final` + `models.released()` | – |
| Same preprocessing in training and serving | one saved Pipeline; no LLM at serving time | `test_models.py::test_every_candidate_trains_and_predicts` |
| Bad input never crashes; a broken model file never takes the app down | `service.check_input`, `check_feedback`, `check_cv`; `app.get_predictor` | `test_app.py`, `test_roles.py::test_cv_input_checks` |
| A new version only if it beats the live one | `retrain.beats` on the same held-out posts | – |
| Polite, permitted scraping | `hh.Client` (delay, User-Agent, stop on block) | `test_hh.py::test_search_is_the_only_query_url` |

**The paperwork** (`docs/`): `data_plan.md`, `first_50_rows.csv`, `hh_permission.md` (week 9) ·
`experiment_log.md` (every run, failures kept) · `error_analysis_level.md`, `error_analysis_salary.md` ·
`labels/label_check.md` · `decision_note.md`, `release_checklist.md`, `model_card_v1.md` (v1) ·
`model_card_v3.md`, `model_card_roles_v1.md`, `promotion_log.md` (what is live) · `monitoring_report.md`,
`swap_and_break.md` (week 14) · `tuning_results.md` · `defense_guide.md` (viva questions and answers).

## How to deploy
**Where it runs:** [Railway](https://railway.com), project `it-job-estimator`, service `web`. Railway builds
the `Dockerfile` and gives HTTPS on `*.up.railway.app`. A **volume** at `/app/data` holds the database and
the models, so both survive restarts and redeploys. Secrets are Railway variables, never in git. Service
settings: health check `/health`, restart policy **Always**.

| Variable | Value | Why |
|---|---|---|
| `GEMINI_API_KEY` | (secret) | weekly label extraction |
| `DB_PATH` | `/app/data/jobs.db` | database on the volume |
| `MODELS_DIR` | `/app/data/models` | models on the volume (git models are copied in at start-up) |
| `WEEKLY_JOB` | `on` | the app runs `weekly.py` every Monday after 06:00 Tashkent time |

**Deploy a new version (code or model)**
```bash
python train.py --version v1 --final     # release only: saves models/model_v1.* and sets models/LIVE
git add models && git commit -m "model v1" && git tag v1 && git push --tags
railway up --detach                      # new image; v1 is copied onto the volume and served
```
**Roll back:** set `MODEL_VERSION=v0` in Railway (overrides `models/LIVE`); `/health` shows the version.
**On restart:** Railway restarts the container after a crash or redeploy; the database and models are on
the volume, so posts, predictions and labels survive (tested 2026-11-26).
**Backup:** the weekly job keeps the last 4 gzipped copies in `/app/data/backups/`.

## What we learned
- **The level label is mostly written in the post.** A model that reads the level word or the years
  scores high but predicts little; split by what the post states, only posts with neither are real
  prediction (Logistic Regression 0.59 vs rule 0.18 there, `notebooks/model_checks.ipynb` section 1).
- **Simple models, honest numbers.** Feature engineering got the level to 0.84, but most of that was
  reading the answer; plain TF-IDF with course models is easier to explain and the comparison is fair.
- **Posts are not the market.** Posted salaries are not paid salaries, many posts hide the salary
  (40% of those are junior), and the same role pays 2× between companies, which no text model can see.

## Team
_TBD: names and who did what._
