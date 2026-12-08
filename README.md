# Uzbekistan IT Job Market Tracker
Paste an IT job vacancy from Uzbekistan (in English) and get its level (junior / middle / senior) and an estimated
monthly salary, plus a weekly view of the skills employers ask for. Built for students and the career centre.

Live link: https://web-production-64885b5b.up.railway.app  (also `/dashboard`, `/monitor`)

## Result
Cross-validation on the training part (5 time-ordered folds; the test set is untouched until v1).
All models are course models on TF-IDF word features, each one scikit-learn `Pipeline`.

| Model | Level macro F1 | Salary MAE (USD) |
|---|---|---|
| Dummy (most frequent level / median salary) | 0.24 | 711 |
| Smart baseline (keyword rule / title-keyword median) | **0.75** | 698 |
| Naive Bayes | 0.35 | – |
| Logistic Regression | 0.57 | – |
| Linear Regression | – | 610 |
| Ridge (linear regression with a penalty) | – | **571** |
| kNN | – | 622 |
| Decision Tree | – | 655 |

- **Salary:** Ridge beats both baselines (571 vs 698 USD). The app shows "about $X; half of similar
  jobs pay between ..." (the middle 50% of real salaries around the estimate in CV).
- **Level:** the keyword rule wins overall. That is expected: the level label itself comes from the
  level word or the years of experience written in the post, so reading them is hard to beat. Where the
  post states neither, Logistic Regression is far better than the rule (macro F1 0.59 vs 0.18). The app
  says "stated in the post" or "rough guess" accordingly.
- Live now: `model_v0` (the two smart baselines). Live metric: after the v1 release.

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
| `weekly.py` | the weekly job (backup, collect, extract, translate, retrain) and its Monday timer |
| `app.py` | the website: routes only |
| `jobtracker/config.py`, `db.py` | settings, database tables |
| `jobtracker/telegram.py`, `hh.py` | the two collectors (polite: delay, honest User-Agent, stop if blocked) |
| `jobtracker/clean.py` | personal-data removal, salary removal (leakage guard), reposts, salary → USD |
| `jobtracker/llm.py` | the Gemini extraction and its label rules |
| `jobtracker/data.py` | loading, the date split, the metrics |
| `jobtracker/models.py` | the models (baselines + course models) and saving/loading versions |
| `jobtracker/service.py` | what the app does: input checks, prediction, log, feedback, dashboard, monitoring |
| `notebooks/eda.ipynb` | data exploration, level reading-vs-predicting, learning curve, 20 worst errors, label check |

## Data
Public Telegram IT job channels and hh.uz (with permission, `docs/hh_permission.md`): 7,984 posts
(2019 – Nov 2026), 6,679 after removing reposts, 4,375 IT vacancies (3,421 train, 954 test from
2026-09-01). Phone numbers, e-mails, @usernames, links and names are removed before anything is
stored. Gemini reads each post and fills in the labels (data cleaning only, never the served
prediction). A second reading of 100 posts agreed on 96% of levels (`docs/labels/label_check.md`).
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
python app.py                      # http://127.0.0.1:8000
```
Templates the course asks for: `docs/experiment_log.md`, `docs/error_analysis_*.md`, `docs/decision_note.md`,
`docs/release_checklist.md`, `docs/model_card_v1.md`, `docs/monitoring_report.md`, `docs/swap_and_break.md`.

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
  scores high but predicts little; we report "stated" vs "guessed" separately, and only the guess is
  real prediction (Logistic Regression 0.59 vs rule 0.18 there).
- **Simple models, honest numbers.** Feature engineering got the level to 0.84, but most of that was
  reading the answer; plain TF-IDF with course models is easier to explain and the comparison is fair.
- **Posts are not the market.** Posted salaries are not paid salaries, many posts hide the salary
  (40% of those are junior), and the same role pays 2× between companies, which no text model can see.

## Team
_TBD: names and who did what._
