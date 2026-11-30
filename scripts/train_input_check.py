"""Train and measure the learned input check (jobtracker/input_check.py).

    python -m scripts.train_input_check          # writes models/input_check.joblib + .json

Train period only (posted before TEST_START); the test set is never used.
1. time-ordered 5-fold CV gives every model an honest probability for posts it did not see
2. cut-offs: the 1st percentile of real vacancies, so 99% of real vacancies pass each check
3. report: how many non-vacancies / non-IT jobs each check catches at that cut-off, plus a
   small hand-written list of probe texts (job-seeker messages, typos, junk). The probes are only
   for reporting; they are never used for training.
4. refit on all train posts and save
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import TimeSeriesSplit

from jobtracker.config import REPO_MODELS_DIR, TEST_START
from jobtracker.db import connect, tashkent_now
from jobtracker.input_check import InputCheck, text_model, word_overlap
from jobtracker.models import clean_texts

CV = TimeSeriesSplit(n_splits=5)
KEEP = 0.99            # share of real vacancies that must pass the vacancy and overlap checks
KEEP_REJECT = 0.999    # refuse only below this: 99.9% of real vacancies score higher (between
                       # the two cut-offs the estimate is shown with a warning)
KEEP_IT = 0.95         # IT check only WARNS (the estimate is still shown), so it may be stricter:
                       # 95% of IT jobs see no warning, 78% of non-IT jobs get one (CV, 2026-11-30)

PROBES = [   # hand-written texts a user might paste that are NOT employer vacancies
    "hello i am lokking for a job as. apython developer, i know golang, python ci/cd",
    "hello i am looking for the job as a Python developer, I know Django and SQL very well",
    "Salom, men Python dasturchiman, 2 yillik tajribam bor, ish qidiryapman, Django va PostgreSQL bilaman",
    "Здравствуйте, я frontend разработчик, ищу работу, знаю React и TypeScript, опыт 1 год, резюме в личке",
    "Hi! Junior QA here, open to work, manual testing, Postman, SQL basics, please contact me if hiring",
    "Our IT academy starts a new Python course next month, sign up now and get 20% discount for students",
    "Join our tech meetup on Saturday about microservices and Kubernetes, registration link in bio, free entry",
    "asdf qwerty python java golang react node docker kubernetes aws linux git sql nosql redis kafka",
    "What is the average salary of a middle Python developer in Tashkent? Please share your experience guys",
    "Kanalimizga obuna bo'ling, har kuni IT yangiliklar, dasturlash bo'yicha foydali maslahatlar va kurslar",
]


def load_posts(conn):
    """Job posts and not-job posts (ads, meetups ...) from the extraction step, plus job-SEEKER
    posts (seeker_posts table) as extra "not a vacancy" examples. Train period only."""
    posts = pd.read_sql(
        """SELECT r.text, r.posted_at, v.is_job_post, v.is_it_job, 'post' AS kind
           FROM raw_posts r JOIN vacancies v ON v.raw_id = r.id
           WHERE (r.dup_group IS NULL OR r.dup_group = r.id) AND r.posted_at < ?""",
        conn, params=(TEST_START,))
    seekers = pd.read_sql(
        """SELECT text, posted_at, 0 AS is_job_post, NULL AS is_it_job, 'seeker' AS kind
           FROM seeker_posts WHERE posted_at < ?""", conn, params=(TEST_START,))
    df = pd.concat([posts, seekers]).sort_values("posted_at")     # time order for the CV
    df["is_job_post"] = df["is_job_post"].astype(int)
    return df.reset_index(drop=True)


def out_of_fold_proba(model, X, y):
    """Probability of class 1 for every post, predicted by a model that never saw it.
    (The first fold's posts are only ever used for training, so they get NaN.)"""
    proba = pd.Series(np.nan, index=X.index)
    for fit_idx, val_idx in CV.split(X):
        m = clone(model).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        proba.iloc[val_idx] = m.predict_proba(X.iloc[val_idx])[:, 1]
    return proba


def vocabulary(texts):
    """Words that occur in at least 3 real vacancies (after cleaning)."""
    vec = CountVectorizer(min_df=3, token_pattern=r"(?u)\b\w+\b").fit(clean_texts(texts))
    return set(vec.vocabulary_)


def main():
    df = load_posts(connect())
    jobs = df[df["is_job_post"] == 1].copy()
    jobs["is_it_job"] = jobs["is_it_job"].astype(int)
    n_seek = int((df["kind"] == "seeker").sum())
    print(f"train posts: {len(df)} ({len(jobs)} job posts, {len(df) - len(jobs) - n_seek} not job posts, "
          f"{n_seek} job-seeker posts)")

    # 1. is it a vacancy?
    p_job = out_of_fold_proba(text_model(), df["text"], df["is_job_post"])
    ok = p_job.notna()
    cut_job = float(np.percentile(p_job[ok & (df["is_job_post"] == 1)], 100 * (1 - KEEP)))
    cut_reject = float(np.percentile(p_job[ok & (df["is_job_post"] == 1)], 100 * (1 - KEEP_REJECT)))
    seekers_refused = (p_job[ok & (df["kind"] == "seeker")] < cut_reject).mean()
    caught_job = (p_job[ok & (df["is_job_post"] == 0)] < cut_job).mean()
    caught_seekers = (p_job[ok & (df["kind"] == "seeker")] < cut_job).mean()
    caught_other = (p_job[ok & (df["is_job_post"] == 0) & (df["kind"] == "post")] < cut_job).mean()

    # 2. is it an IT vacancy? (among job posts)
    p_it = out_of_fold_proba(text_model(), jobs["text"].reset_index(drop=True),
                             jobs["is_it_job"].reset_index(drop=True))
    it_y = jobs["is_it_job"].reset_index(drop=True)
    ok_it = p_it.notna()
    cut_it = float(np.percentile(p_it[ok_it & (it_y == 1)], 100 * (1 - KEEP_IT)))
    caught_it = (p_it[ok_it & (it_y == 0)] < cut_it).mean()

    # 3. word overlap with real vacancies (vocabulary from older posts, measured on newer ones)
    overlaps = []
    jt = jobs["text"].reset_index(drop=True)
    for fit_idx, val_idx in CV.split(jt):
        vocab = vocabulary(jt.iloc[fit_idx])
        overlaps += [word_overlap(t, vocab) for t in clean_texts(jt.iloc[val_idx])]
    cut_overlap = float(np.percentile(overlaps, 100 * (1 - KEEP)))

    print(f"vacancy check : cut-off {cut_job:.3f}, real vacancies passing {KEEP:.0%}, "
          f"caught: job seekers {caught_seekers:.0%}, ads/meetups {caught_other:.0%}")
    print(f"  refuse below {cut_reject:.3f} ({KEEP_REJECT:.1%} of real vacancies above it): "
          f"job seekers refused {seekers_refused:.0%}; between the cut-offs: warning only")
    print(f"IT check      : cut-off {cut_it:.3f}, IT vacancies passing {KEEP_IT:.0%}, "
          f"non-IT vacancies flagged {caught_it:.0%}")
    print(f"word overlap  : cut-off {cut_overlap:.2f} (99% of real vacancies have more)")

    # 4. refit on all train posts and save
    check = InputCheck(
        vacancy_model=text_model().fit(df["text"], df["is_job_post"]),
        it_model=text_model().fit(jobs["text"], jobs["is_it_job"]),
        vocabulary=vocabulary(jobs["text"]),
        cutoffs={"vacancy_reject": cut_reject, "vacancy": cut_job, "it": cut_it,
                 "overlap": cut_overlap},
        version=tashkent_now(),
    )
    probe_results = []
    for text in PROBES:
        error, warning, s = check.check(text)
        verdict = "rejected" if error else ("warned" if warning else "PASSED")
        probe_results.append({"text": text, "verdict": verdict,
                              **{k: round(v, 3) for k, v in s.items()}})
        print(f"  probe {verdict:8} vacancy={s['vacancy']:.2f} overlap={s['overlap']:.2f}  {text[:60]}")

    joblib.dump(check, REPO_MODELS_DIR / "input_check.joblib")
    (REPO_MODELS_DIR / "input_check.json").write_text(json.dumps({
        "created": check.version,
        "train_posts": len(df), "job_posts": len(jobs), "job_seeker_posts": n_seek,
        "not_job_posts": int(len(df) - len(jobs) - n_seek),
        "cutoffs": check.cutoffs,
        "cv": {"real_vacancies_passing": KEEP, "it_vacancies_not_warned": KEEP_IT,
               "not_job_posts_caught": round(float(caught_job), 3),
               "job_seekers_caught": round(float(caught_seekers), 3),
               "real_vacancies_not_refused": KEEP_REJECT,
               "job_seekers_refused": round(float(seekers_refused), 3),
               "ads_meetups_caught": round(float(caught_other), 3),
               "non_it_vacancies_flagged": round(float(caught_it), 3)},
        "probes": probe_results,
    }, indent=2, ensure_ascii=False))
    print("wrote models/input_check.joblib and .json")


if __name__ == "__main__":
    main()
