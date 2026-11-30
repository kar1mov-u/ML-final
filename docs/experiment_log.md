# Experiment log

One row per run. **Never delete a row**, including failed runs. Scores are cross-validation on the
training part only (split by date); the test set is used once, at release.

| # | Date | Target | What changed | Why we tried it | CV score | Kept? | Who |
|---|------|--------|--------------|-----------------|----------|-------|-----|
| 1 | 2026-11-19 | salary | Dummy baseline (median) | Reference point | MAE 712, over30 33% | Yes (reference) |  |
| 2 | 2026-11-19 | salary | Smart baseline: median salary per title keyword | The rule to beat | MAE 694, over30 31% | Yes, in v0 |  |
| 3 | 2026-11-19 | level | Dummy baseline (most frequent level) | Reference point | macro F1 0.236 | Yes (reference) |  |
| 4 | 2026-11-19 | level | Smart baseline: keyword → level rule | The rule to beat | macro F1 0.749 | Yes, in v0 |  |
| 5 | 2026-11-19 | level | MultinomialNB on TF-IDF (1–2 grams) | First course model | macro F1 0.349 | No (below rule) |  |
| 6 | 2026-11-19 | level | LogReg (balanced) on TF-IDF | Second course model | macro F1 0.556 | No (below rule) |  |
| 7 | 2026-11-19 | salary | Ridge (linear) on TF-IDF | Course model | MAE 573, over30 40% | Candidate: best MAE but overestimates more often |  |
| 8 | 2026-11-19 | salary | kNN (k=10, cosine) on TF-IDF | Course model | MAE 618, over30 38% | No |  |
| 9 | 2026-11-19 | salary | Decision tree (depth 8) on TF-IDF | Course model | MAE 666, over30 38% | No |  |
| 10 | 2026-11-19 | salary | Smart baseline searches the keyword in the title lines first (brief: "same job-title keyword") | Match the brief's definition | MAE 699, over30 33% (was 694 / 31%) | Yes, matches the brief; v0 rebuilt with it |  |
| 11 | 2026-11-19 | both | TF-IDF keeps 1-character tokens (`token_pattern`) | Error analysis: "3 years" lost its "3" | LogReg 0.556→0.576; NB 0.349→0.352; Ridge MAE 573→571 | Yes (small gain) |  |
| 12 | 2026-11-19 | level | TF-IDF min_df 2, 50k features | More vocabulary | LogReg 0.565, NB 0.310 (worse) | No |  |
| 13 | 2026-11-19 | level | LogReg + 7 level hints (level words + years bins), only the first level word flagged | Give the model what the rule sees | macro F1 0.770 | No: "Middle/Senior" lost one word |  |
| 14 | 2026-11-19 | level | LogReg + 7 level hints, every level word flagged, hints weight 3 | Fix of row 13 | **macro F1 0.825** (beats rule 0.749) | Yes: v1 candidate |  |
| 15 | 2026-11-19 | level | Naive Bayes + level hints (weight 3) | Same idea for NB | macro F1 0.695 (weight 1: 0.494) | No (below rule) |  |
| 16 | 2026-11-19 | salary | kNN + level hints | Seniority drives pay | MAE 581, over30 35% | No |  |
| 17 | 2026-11-19 | salary | Ridge + level hints | Seniority drives pay | MAE 539, over30 36% | Superseded by 18 |  |
| 18 | 2026-11-19 | salary | Ridge + level hints, trained on log(salary) | Salaries are skewed; overestimates are the costly error | **MAE 524, over30 27%** (beats smart 699 / 33%) | Yes: v1 candidate |  |
| 19 | 2026-11-22 | both | All candidates re-run from scratch on the bigger DB (Telegram + hh.uz): 4,375 IT vacancies, train 3,421 (2,610 level / 3,163 salary), test 954 untouched | New data source; check the ranking still holds | Level: dummy 0.236, rule 0.751, NB 0.354, LogReg 0.571, NB+hints 0.696, **LogReg+hints 0.826**. Salary MAE: dummy 711, smart 698, Ridge 571, kNN 622, tree 655, kNN+hints 580, **Ridge+hints log 524 (over30 27%)** | Same winners as rows 14 and 18; scores almost unchanged (train grew by only 20 rows: hh posts are almost all in the test period) |  |
| 20 | 2026-11-30 | level | LogReg + hints + separate TF-IDF of the title lines (first 3 lines), C=1 | Title says the role and often the level | macro F1 0.829 (was 0.826) | No: gain within fold noise, adds a feature block |  |
| 21 | 2026-11-30 | level | Same, C = 0.3 / 3 (less / more freedom) | Tune regularisation on CV | C=0.3: 0.822, C=3: 0.831 | No: +0.005 is within noise; keep C=1 (simpler) |  |
| 22 | 2026-11-30 | salary | Ridge + hints on log(salary), alpha 0.3 / 1 / 3, with and without title TF-IDF | Tune regularisation; title = role | MAE 525–539; best stays alpha=1 without title (524, over30 27%) | No change: text features have reached their limit |  |
| 23 | 2026-11-30 | input check | Hand-written word lists (job-seeker phrases, IT words) | Quick fix after a job-seeker message got a prediction | Missed typos ("lokking"); not measurable | No: replaced by row 24 |  |
| 24 | 2026-11-30 | input check | Learned: LogReg on TF-IDF, vacancy vs not-job posts (ads, meetups), + word overlap | Learn what a vacancy looks like from our labels | At 99% of real vacancies passing: ads/meetups caught 52%, job seekers ~0% (no seeker examples), 4/10 probe texts rejected | No: blind to job seekers |  |
| 25 | 2026-11-30 | input check | + 2,128 job-seeker posts (skills/profession/goal only) as "not a vacancy" examples | Fix the blind spot with real data | Real vacancies passing 99%; job seekers caught 76%, ads/meetups 49%; 7/10 probes rejected (Russian seeker, "open to work", salary question still pass) | Yes |  |
| 26 | 2026-11-30 | input check | IT warning cut-off: 99% → 95% of IT jobs see no warning | It only warns, so it can be stricter | Non-IT jobs warned 56% → 78% | Yes |  |
| 27 | 2026-11-30 | both | Scores per post language for the v1 candidates (CV validation folds, `train.py` now saves `cv_by_language`) | Brief's swap-and-break idea: "a posting in English" | Level F1: uz 0.87, en 0.86, mixed 0.77, ru 0.77. Salary MAE: uz $384, mixed $399, ru $577, en $737; over30 26–29% for all | Analysis only (no model change) |  |
| 28 | 2026-11-30 | input check | Two-step vacancy check: refuse only below 0.27 (99.9% of real vacancies score higher), warn between 0.27 and 0.37 | A short real vacancy ("Ищем Python разработчика … Django, PostgreSQL") was refused: seeker examples are short skill lists, so the model partly learned "short list = seeker" | Real vacancies refused 1% → 0.1%; job seekers refused 76% → 75%; ads refused 49% → 33% (now warned instead) | Yes: refusing a real vacancy is the costly mistake |  |
| 29 | 2026-11-30 | level | Hints read experience better (`read_years`, `LevelHints2`): "от 2-х лет", "опыт не требуется" / "tajriba talab qilinmaydi" → 0, "от года" → 1, "#junior_dev" | In 158 of 250 posts where the hints found no clue, the experience WAS stated (error analysis) | macro F1 0.826 → **0.837**; posts with neither clue (old hints): 0.55 → **0.70** | Yes: new best level model (`logistic_regression_hints2`) |  |
| 30 | 2026-11-30 | level | + extra level words (amaliyot, shogird, младший; старший/ведущий + role) | More words for junior/senior | 0.817 / 0.821 (worse) | No: these words also appear in other meanings |  |
| 31 | 2026-11-30 | level | + number of known skills in the post | Senior posts may list more skills | +0.005 (within fold noise) | No: skill names are already in the TF-IDF words |  |
| 32 | 2026-11-30 | salary | Ridge on log(salary) with the better hints | Same reading helps salary? | MAE 524 → 522, over30 27% | Yes (tiny gain): `linear_ridge_hints2_log` |  |
| 33 | 2026-11-30 | level | Do we need a model at all? (a) the label rule with the better reading, no learning; (b) LogReg on the 7 hints only, no words | The level label comes from level words + years, so the hints may be enough | (a) rule 0.762 (neither group 0.47); (b) **hints-only 0.834** (neither 0.72) vs words + hints 0.837 | Finding: the words add only +0.003. A model is needed (it beats the rule by 0.07, mostly by weighing conflicting clues and guessing better when there is no clue), but a 7-input model is almost as good as the full one |  |
| 34 | 2026-11-30 | level | **Level from job content only:** level words and every experience/years phrase removed from the input, then TF-IDF + NB / LogReg | The label is made from level words + years, so a model that sees them mostly reads the answer. How much can be PREDICTED from the job itself? | Dummy 0.236; NB 0.339; **LogReg 0.449** (0.54 on posts that never state a level) | **Key finding:** the 0.84 of rows 29/33 is mostly reading; real level prediction from content is 0.45. Proposal: show the stated level as stated, use the content model only when the post states none |  |

Setup for rows 1–9: 3,401 train vacancies (2,590 with level, 3,157 with salary), 5-fold
`TimeSeriesSplit`, test = posts from 2026-09-01 (276, untouched). Saved as `model_v0` (rows 4 + 10).

## Data / label versions
| Date | Change | Effect |
|------|--------|--------|
| 2026-11-18 | Extraction prompt v2, model `gemini-3.5-flash-lite`; level rule applied in code (`final_level`) | first 20 posts: levels follow the rule consistently |
| 2026-11-19 | Full extraction: 5,122 posts (4,682 gemini-3.5-flash-lite, 440 fallback gemini-3.1-flash-lite) | 3,677 IT vacancies |
| 2026-11-19 | Leakage fix: `strip_salary` now removes so‘m / сўм / soums | 583 currency tokens leaked before, 0 after |
| 2026-11-22 | New source: hh.uz vacancy pages (`scripts/collect_hh.py`, sitemap → page, robots-checked). Crawl paused after 3,917 of 8,677 sitemap pages (hh slowed responses; we back off) | 816 hh posts stored, 808 unique (0 duplicates of Telegram posts); Gemini: 259 IT vacancies (54 with salary), all posted 2026-11-09…21, i.e. in the test period |
| 2026-11-22 | Label check: Gemini salary vs hh's structured salary field on the 54 hh IT posts that have both | 54/54 within 5% (median difference $0); Gemini found a salary on every post where hh has one |
| 2026-11-22 | hh.uz crawl run 3: discovery from 596 IT category pages (`/vacancies/<title>`, first page only) instead of the full sitemap | 1,007 new pages checked (54% IT vs ~10% from the sitemap), +545 posts; hh total 1,361 posts → 559 unique IT vacancies (115 with salary), posted 2026-10-23…11-22 (all in the test period). All unique IT vacancies: 4,238 |
| 2026-11-22 | Label check repeated on all hh IT posts: Gemini salary vs hh's structured salary field | 114/114 within 5%; 1 post where Gemini found a salary that hh's field lacks |
| 2026-11-22 | hh.uz runs 4–5: hh search over 21 IT roles (all pages, active only: hh ignores `archived`/date filters when logged out); 403 on restricted vacancies no longer treated as a block; wider IT title filter (+33 re-checked); Wayback Machine ids for past vacancies (288 pages) | hh 1,570 posts → 696 unique IT vacancies (158 with salary); only 18 hh IT posts are older than TEST_START. All unique IT vacancies: 4,375 (train 3,421 / test 954) |
| 2026-11-30 | App salary range: was estimate ± CV MAE (symmetric, e.g. $300–$1,700); now estimate × the 25th–75th percentile of real/predicted on CV folds ("half of similar jobs pay …"). Added `salary_range_ratio` [0.64, 1.75] to `model_v0.json` (model itself unchanged); `train.py` saves it for every new version (best model: [0.735, 1.5]) | Range for a $1,000 estimate: $300–$1,700 → $640–$1,750 (v0), $735–$1,500 (v1 candidate) |
| 2026-11-30 | Label check (AI second check, not human): Claude labelled the 100-post sample blind with the written rules (`docs/labels/claude_labels.csv`) | Agreement with Gemini: is_it_job 95%, level 96%, salary 99% (within 5%). Found 2 wrong salary labels in training (one-off / per-project pay taken as monthly) and a rule gap for posts naming two levels (`docs/labels/label_check.md`) |
