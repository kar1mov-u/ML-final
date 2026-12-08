"""Load the vacancies from the database and apply the fixed date split.

One row = one unique vacancy (the first post of each duplicate group), so reposts can never
end up on both sides of the split.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, make_scorer, mean_absolute_error

from jobtracker.config import TEST_START

# The brief asks for three levels. The LLM also finds "intern" and "lead";
# we merge them into the nearest of the three (documented label rule).
LEVEL_MAP = {"intern": "junior", "junior": "junior", "middle": "middle",
             "senior": "senior", "lead": "senior"}
LEVELS = ["junior", "middle", "senior"]


def load_vacancies(conn, english: bool = True) -> pd.DataFrame:
    """All extracted IT job posts, oldest first, with a `split` column (train / test).
    english=True (default, decided 2026-12-09, log row 41): `text` is the English translation
    made offline by Gemini (extract.py --translate); posts not translated yet are left out.
    english=False: the original post text (Uzbek / Russian / English)."""
    text, join = ("t.text_en AS text", "JOIN translations t ON t.raw_id = r.id") if english else ("r.text", "")
    df = pd.read_sql(
        f"""SELECT r.id, r.channel, r.posted_at, {text},
                  v.title, v.level, v.salary_usd, v.skills, v.language
           FROM raw_posts r
           JOIN vacancies v ON v.raw_id = r.id
           {join}
           WHERE v.is_job_post = 1 AND v.is_it_job = 1
             AND (r.dup_group IS NULL OR r.dup_group = r.id)
           ORDER BY r.posted_at""",
        conn,
    )
    df["posted_at"] = pd.to_datetime(df["posted_at"], utc=True)
    df["level"] = df["level"].map(LEVEL_MAP)          # "unknown" becomes NaN
    df["split"] = "train"
    df.loc[df["posted_at"] >= pd.Timestamp(TEST_START, tz="UTC"), "split"] = "test"
    return df


def level_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for the level model: level known."""
    return df[df["level"].notna()]


def salary_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for the salary model: the post states a salary (see clean.to_usd_month)."""
    return df[df["salary_usd"].notna()]


def week_start(posted_at: pd.Series) -> pd.Series:
    """Monday of each post's week (for per-week counts and the live metric)."""
    return posted_at.dt.tz_localize(None).dt.to_period("W").dt.start_time


# --- metrics, defined once: CV (train.py), the one test score, the promotion gate, the live metric

def overestimated_30(y_true, y_pred):
    """Cost of mistakes from the brief: share of posts where we promise >30% too much."""
    return float(np.mean(np.asarray(y_pred) > 1.3 * np.asarray(y_true)))


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


LEVEL_SCORING = {"macro_f1": make_scorer(macro_f1)}
SALARY_SCORING = {"mae": make_scorer(mean_absolute_error), "over30": make_scorer(overestimated_30)}


def evaluate(level_model, salary_model, df):
    """Score both models on the vacancies in df. A metric is None when df has no rows for it."""
    lv, sal = level_rows(df), salary_rows(df)
    scores = {"level_macro_f1": None, "salary_mae": None, "salary_over30": None,
              "rows": {"level": len(lv), "salary": len(sal)}}
    if len(lv):
        scores["level_macro_f1"] = round(macro_f1(lv["level"], level_model.predict(lv["text"])), 4)
    if len(sal):
        pred = salary_model.predict(sal["text"])
        scores["salary_mae"] = round(mean_absolute_error(sal["salary_usd"], pred), 2)
        scores["salary_over30"] = round(overestimated_30(sal["salary_usd"], pred), 4)
    return scores
