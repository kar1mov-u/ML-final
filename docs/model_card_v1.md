# Model card: v1

- **What it predicts, and for whom:** the level (junior / middle / senior) and the monthly salary in USD of an
  IT job posting in Uzbekistan, for students looking for jobs and the university career centre.
  **Input: the vacancy text in English** (the app rejects other languages; users translate first).
- **Training data:** public Telegram IT job channels (uzdev_jobs 1,820, click_jobs 449, it_jobs_uz 436,
  uzpythonjobs 397, UstozShogird 294, itvakansiyalar 7) and hh.uz (18); list in `jobtracker/config.py`.
  3,421 unique IT vacancies (reposts grouped), 18 Feb 2019 – 31 Aug 2026; 2,610 with a level, 3,163 with a
  salary. Test set: 954 vacancies from 1 Sep 2026 to 24 Nov 2026. Labels extracted by Gemini (prompt v2),
  checked on 100 posts by a second, blind AI reading (agreement: level 96%, IT job 95%, salary within 5%
  99%; `docs/labels/label_check.md`; not a human check). Text translated into English by Gemini
  (prompt t1), offline only.
- **Models:** level = keyword rule (level word, else years of experience, else "middle");
  salary = Ridge regression on TF-IDF. One scikit-learn `Pipeline` each; salary amounts are removed
  from the text inside the pipeline.
- **Offline results** (from `models/model_v1.json`; CV = time-ordered 5 folds on train; the test set
  is scored once, for the released models only):

| Model | Level macro F1 (CV) | Salary MAE (CV) | Test (once) |
|---|---|---|---|
| Dummy (most frequent / median) | 0.236 | $711 | not scored |
| Smart baseline (keyword rule / keyword median) | 0.765 | $711 | not scored |
| Logistic regression / naive Bayes (level) | 0.673 / 0.295 | | not scored |
| Linear regression / kNN / tree (salary) | | $595 / $605 / $666 | not scored |
| **Released: keyword rule + Ridge** | **0.765** | **$567** | **level F1 0.600, salary MAE $496** (over30 46%; 830 level / 404 salary rows) |

- **Test vs CV (released 2026-12-09, test computed once):** salary is better on test ($496 vs $567),
  level is much worse (0.600 vs 0.765). The test period is **71% hh.uz posts** (train: 1%), because hh.uz
  was scraped only for recent, active vacancies. hh.uz shows "Work experience: 1–3 years" on every
  vacancy; the rule reads the upper number (3) and says senior, while the label rule says middle:
  254 of 356 middle test posts were called senior. On posts that name the level the rule still gets
  0.771 (CV 0.792). Test salaries are lower and fewer (42% of test posts show one, 92% in train).
- **Known weaknesses (from error analysis):**
  - Experience ranges ("1–3 years", hh.uz format) are read by their upper number, so many middle jobs
    are called senior. First fix for v2 (read the lower number, as the label rule does); it must pass
    the promotion gate.
  - Posts with no level word and no years (25% of posts) always get "middle", shown as a rough guess
    (F1 0.13 on such posts; logistic regression would get 0.58).
  - Ridge overestimates 40% of salaries by more than 30%. Junior posts often hide the salary, so the
    model saw few junior salaries and tends to overestimate them.
  - English only: an untranslated Uzbek or Russian post is rejected; a poor translation may change the result.
  - Few hh.uz posts (18): mostly Telegram vacancies, which may differ from hh.uz vacancies.
- **What the service logs and who can see it:** time, the vacancy text with contacts removed, the prediction and
  the model version, in `prediction_log`. Only the two of us can read it.
