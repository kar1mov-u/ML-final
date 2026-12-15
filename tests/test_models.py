"""Model smoke test and the date split."""
import numpy as np
import pandas as pd

from jobtracker.data import load_vacancies
from jobtracker.db import connect
from jobtracker.models import KeywordLevelRule, level_candidates, salary_candidates
from retrain import cv_scores

# a tiny fake data set: enough rows for TF-IDF (min_df=3) and kNN (10 neighbours)
TEXTS = ([f"Senior Python developer {i}, 5 years, Django, PostgreSQL, salary 3000$" for i in range(10)]
         + [f"Junior frontend developer {i}, React, no experience, 500$" for i in range(10)]
         + [f"Middle Java developer {i}, 2 years, Spring, 1500$" for i in range(10)])
LEVELS = ["senior"] * 10 + ["junior"] * 10 + ["middle"] * 10
SALARIES = [3000] * 10 + [500] * 10 + [1500] * 10


def test_every_candidate_trains_and_predicts():
    for name, pipe in level_candidates().items():
        pred = pipe.fit(TEXTS, LEVELS).predict(["Senior Python developer, Django"])
        assert pred[0] in {"junior", "middle", "senior"}, name
    for name, pipe in salary_candidates().items():
        pred = pipe.fit(TEXTS, SALARIES).predict(["Junior frontend developer, React"])
        assert np.isfinite(pred[0]), name


def test_keyword_level_rule():
    rule = KeywordLevelRule().fit(["x", "y"], ["middle", "middle"])
    assert list(rule.predict(["senior go developer", "3+ years of java", "something else"])) == \
        ["senior", "senior", "middle"]


def test_split_by_date(tmp_path):
    conn = connect(tmp_path / "t.db")
    for i, date in enumerate(["2026-08-31T23:00:00+00:00", "2026-09-01T00:00:00+00:00"]):
        conn.execute("INSERT INTO raw_posts (id, source, channel, msg_id, posted_at, text, text_hash,"
                     " dup_group, collected_at) VALUES (?, 'tg', 'c', ?, ?, 'text', 'h', ?, 'now')",
                     (i + 1, i + 1, date, i + 1))
        conn.execute("INSERT INTO vacancies (raw_id, is_job_post, is_it_job, level, salary_usd,"
                     " extracted_json, llm_model, prompt_version, extracted_at)"
                     " VALUES (?, 1, 1, 'lead', 1000, '{}', 'test', 'v0', 'now')", (i + 1,))
    df = load_vacancies(conn, english=False)
    assert list(df["split"]) == ["train", "test"]
    assert list(df["level"]) == ["senior", "senior"]            # lead merged into senior


def test_experience_range_reads_lower_number_only_in_v2():
    from jobtracker.models import years_required
    text = "work experience: 1–3 years, python"
    assert years_required(text) == 3.0                          # v1 behaviour, kept frozen
    assert years_required(text, lowest_in_range=True) == 1.0    # v2 candidate
    assert years_required("from 1 to 3 years", lowest_in_range=True) == 1.0
    assert years_required("3+ years of experience", lowest_in_range=True) == 3.0
    rule = KeywordLevelRule(lowest_in_range=True).fit(["x"], ["middle"])
    assert list(rule.predict([text])) == ["middle"]
    assert list(KeywordLevelRule().fit(["x"], ["middle"]).predict([text])) == ["senior"]


def test_retrain_saves_the_candidates_own_cv_scores():
    """v2 and v3 were saved with v1's scores: v2's own model was missing, v3's was from before tuning."""
    order = [i + 10 * k for i in range(10) for k in range(3)]           # mix the levels over time
    df = pd.DataFrame({"text": [TEXTS[i] for i in order], "level": [LEVELS[i] for i in order],
                       "salary_usd": [SALARIES[i] for i in order], "split": "train"})
    test_row = pd.DataFrame({"text": ["x"], "level": ["boss"], "salary_usd": [1e9], "split": "test"})
    old = {"level": {"smart_keyword_rule": {"macro_f1": 0.5}, "logistic_regression": {"macro_f1": -1}},
           "salary": {"ridge": {"mae": -1, "over30": -1}}}
    cv = cv_scores(pd.concat([df, test_row]), "logistic_regression", "ridge", old)
    assert cv == cv_scores(df, "logistic_regression", "ridge", old)     # test rows are never used
    assert cv["level"]["logistic_regression"]["macro_f1"] >= 0          # measured, not copied
    assert cv["salary"]["ridge"]["mae"] >= 0
    assert cv["level"]["smart_keyword_rule"] == {"macro_f1": 0.5}       # others kept for comparison
    assert "keyword_rule_ranges" in cv_scores(df, "keyword_rule_ranges", "ridge", old)["level"]
