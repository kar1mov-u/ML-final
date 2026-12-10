"""What the web app does, in one place (app.py only maps URLs to these functions).

1. check_input()     simple input checks: wrong type, empty, too long, too short, not English
2. Predictor         loads model_vN once; predict() -> level (+ why) and salary (+ range)
3. log_prediction()  one row per request in prediction_log; check/save_feedback() = user labels
4. market_stats()    numbers for the weekly dashboard (counts and medians, no model)
5. usage(), live_metric()   numbers for the monitoring page
6. RoleFinder, log_roles()  the CV role finder: skills in a CV -> top 3 IT roles (roles.py)
No LLM here: the saved scikit-learn pipelines read the raw text directly.
"""
import json
import re
from collections import Counter

import pandas as pd

from jobtracker.clean import MAX_USD, MIN_USD, is_english, scrub_pii
from jobtracker.data import LEVELS, evaluate, load_vacancies, week_start
from jobtracker.db import tashkent_now
from jobtracker.roles import ROLES, top_roles
from jobtracker.models import (KeywordLevelRule, clean_texts, level_from_years, level_word,
                               live_version, load, newest, years_required)

MIN_WORDS = 15        # only 2 of 4,375 real IT vacancies are shorter
MAX_CHARS = 6000
LOGGED_CHARS = 500    # the log keeps only the start of the input


# --- 1. input checks ---------------------------------------------------------------------------

def check_input(text):
    """An error message, or None when the text can be estimated."""
    if not isinstance(text, str):
        return "Please send the vacancy as text."
    text = text.strip()
    if not text:
        return "The text is empty. Paste a job vacancy."
    if len(text) > MAX_CHARS:
        return f"The text is too long (max {MAX_CHARS} characters). Paste one vacancy."
    if len(re.findall(r"\w+", text)) < MIN_WORDS:
        return (f"The text is too short (at least {MIN_WORDS} words). Paste the full vacancy "
                "with role, requirements and experience.")
    if not is_english(text):
        return ("Please paste the vacancy in English. The model was trained on English text "
                "(translate an Uzbek or Russian post first, e.g. with Google Translate).")
    return None


# --- 2. prediction -----------------------------------------------------------------------------

def level_reason(text, lowest_in_range=True):
    """What the post itself says about the level: (stated / guess, reason in plain words, the
    level our label rule reads from the post or None). The level label comes from the level word
    or the years of experience in the post, so we say when the post states it."""
    clean = clean_texts([text])[0]
    word = level_word(clean)
    if word:
        return "stated", f"the post names the level ({word})", word
    years = years_required(clean, lowest_in_range)
    if years is not None:
        return "stated", (f"the post asks for {years:g}+ years of experience (under 1 year = "
                          "junior, 1 to under 3 = middle, 3 or more = senior)"), level_from_years(years)
    return "guess", ("the post states no level or experience, so this is a rough guess "
                     "from the rest of the text"), None


class Predictor:
    """One model version, loaded once."""

    def __init__(self, version=None):
        self.version = version or live_version()
        models, self.meta = load(self.version)
        self.level_model, self.salary_model = models["level"], models["salary"]

    def predict(self, text):
        # v1's rule read "1–3 years" as 3 (frozen as released); every other model is explained
        # with the label rule's reading (the lower number)
        rule = self.level_model[-1]
        lowest = getattr(rule, "lowest_in_range", not isinstance(rule, KeywordLevelRule))
        source, reason, stated = level_reason(text, lowest)
        level = str(self.level_model.predict([text])[0])
        if stated and stated != level:      # a learned model can disagree with what the post says
            source = "differs"
            reason += f", but the model reads the whole text and says {level}"
        confidence = None                                    # rule baselines have none
        if hasattr(self.level_model, "predict_proba"):
            confidence = round(float(self.level_model.predict_proba([text])[0].max()), 2)
        salary = float(self.salary_model.predict([text])[0])
        if "salary_range_ratio" in self.meta:                # half of real salaries fall in here
            low_ratio, high_ratio = self.meta["salary_range_ratio"]
            low, high = salary * low_ratio, salary * high_ratio
        else:
            low, high = salary - self.meta["salary_cv_mae"], salary + self.meta["salary_cv_mae"]
        return {
            "level": level,
            "level_source": source,                          # stated / guess
            "reason": reason,
            "confidence": confidence,
            "salary_usd": round(salary, -1),
            "salary_low": max(MIN_USD, round(low, -1)),
            "salary_high": round(high, -1),
            "model_version": self.version,
        }


# --- 3. prediction log and feedback ----------------------------------------------------------

def log_prediction(conn, text, result):
    """One row per request, input without personal data. Returns the row id (for feedback)."""
    prediction = {k: result[k] for k in ("level", "salary_usd", "salary_low", "salary_high")}
    cur = conn.execute(
        "INSERT INTO prediction_log (time, input, prediction, confidence, model_version)"
        " VALUES (?, ?, ?, ?, ?)",
        (tashkent_now(), scrub_pii(text)[:LOGGED_CHARS], json.dumps(prediction),
         result["confidence"], result["model_version"]),
    )
    conn.commit()
    return cur.lastrowid


def check_feedback(level, salary):
    """Validate a user's correction. Returns (error, label dict)."""
    label = {}
    if level:
        if level not in LEVELS:
            return "Level must be junior, middle or senior.", None
        label["level"] = level
    if salary not in (None, ""):
        try:
            salary = float(salary)
        except (TypeError, ValueError):
            return "Salary must be a number (USD per month).", None
        if not MIN_USD <= salary <= MAX_USD:
            return f"Salary must be between {MIN_USD} and {MAX_USD:,} USD per month.", None
        label["salary_usd"] = salary
    if not label:
        return "Choose a level or enter a salary.", None
    return None, label


def save_feedback(conn, prediction_id, label):
    """Store a user's correction as the label of that prediction (feedback loop)."""
    updated = conn.execute("UPDATE prediction_log SET label = ?, label_time = ? WHERE id = ?",
                           (json.dumps(label), tashkent_now(), prediction_id)).rowcount
    conn.commit()
    return updated == 1


# --- 4. weekly dashboard -----------------------------------------------------------------------

WEEKS = 12          # the dashboard looks at the last 12 weeks of posts


def market_stats(conn):
    df = load_vacancies(conn, english=False)          # counts only: include untranslated posts
    since = df["posted_at"].max() - pd.Timedelta(weeks=WEEKS)
    df = df[df["posted_at"] > since]
    per_week = week_start(df["posted_at"]).value_counts().sort_index()
    skills = Counter(s for row in df["skills"] for s in json.loads(row or "[]"))
    by_level = (df.dropna(subset=["salary_usd", "level"]).groupby("level")["salary_usd"]
                .agg(["count", "median"]).reindex(LEVELS).dropna())
    return {
        "since": since.strftime("%d %b %Y"),
        "posts": len(df),
        "per_week": [(d.strftime("%d %b"), int(n)) for d, n in per_week.items()],
        "top_skills": skills.most_common(15),
        "salary_by_level": [(lvl, int(r["count"]), int(r["median"])) for lvl, r in by_level.iterrows()],
    }


# --- 5. monitoring -----------------------------------------------------------------------------

def usage(conn, days=30):
    """Predictions per day, how many got a user correction, and inputs unlike our data.
    The CV role finder's rows are counted apart (cvs, cv_labelled)."""
    cvs, cv_labelled = conn.execute("SELECT count(*), count(label) FROM prediction_log"
                                    " WHERE model_version LIKE 'roles%'").fetchone()
    log = pd.read_sql("SELECT time, input, label FROM prediction_log"
                      " WHERE model_version NOT LIKE 'roles%'", conn)   # CV role finder: own counts
    if log.empty:
        return {"total": 0, "per_day": [], "labelled": 0, "odd": {}, "cvs": cvs, "cv_labelled": cv_labelled}
    per_day = log["time"].str[:10].value_counts().sort_index().tail(days)   # Tashkent days
    texts = log["input"]
    odd = {
        "no level word and no years": int(sum(level_word(t.lower()) is None and
                                              years_required(t) is None for t in texts)),
        f"very long (cut to {LOGGED_CHARS} chars)": int((texts.str.len() >= LOGGED_CHARS).sum()),
    }
    return {"total": len(log), "per_day": list(per_day.items()),
            "labelled": int(log["label"].notna().sum()), "odd": odd, "cvs": cvs, "cv_labelled": cv_labelled}


def live_metric(conn, predictor, created):
    """The live model's error on each NEW week of collected posts (published after the model was
    created). Shown only after the v1 release: before it, new weeks belong to the test set."""
    df = load_vacancies(conn)
    df = df[df["posted_at"] > pd.Timestamp(created).tz_convert("UTC")]
    rows = []
    for start, week in df.groupby(week_start(df["posted_at"])):
        s = evaluate(predictor.level_model, predictor.salary_model, week)
        rows.append({"week": start.strftime("%d %b %Y"), "posts": len(week),
                     "level_f1": s["level_macro_f1"], "salary_mae": s["salary_mae"]})
    return rows


# --- 6. CV role finder (roles.py) --------------------------------------------------------------

MAX_CV_CHARS = 20000
MIN_SKILLS = 2        # fewer skills than this: too little to suggest a role


def check_cv(text, skills):
    """An error message, or None. `skills` = the skills found in the text."""
    if not isinstance(text, str):
        return "Please send your CV as text."
    if not text.strip():
        return "The text is empty. Paste your CV, or at least your skills."
    if len(text) > MAX_CV_CHARS:
        return f"The text is too long (max {MAX_CV_CHARS:,} characters). Paste the CV text only."
    if len(skills) < MIN_SKILLS:
        return (f"We found {len(skills)} known skill(s) in the text. Paste a CV that lists your "
                "skills and tools (e.g. Python, React, Docker, Figma, SQL).")
    return None


class RoleFinder:
    """The newest role model (models/roles_vN), loaded once."""

    def __init__(self, version=None):
        self.pipe, self.meta = load(version or newest("roles"), kind="roles")
        self.version = self.meta["version"]                  # e.g. "roles_v1"
        self.finder = self.pipe.named_steps["skills"]

    def find(self, text):
        """Skills found, top 3 roles with probability, and per role the skills employers often ask
        for that the CV does not mention (from training vacancies, no model)."""
        skills = self.finder.find(text)
        error = check_cv(text, skills)
        if error:
            return {"error": error}
        found = set(skills)
        suggestions = [{"role": role, "probability": round(p, 2),
                        "missing": [s for s in self.meta["top_skills"].get(role, []) if s not in found][:5]}
                       for role, p in top_roles(self.pipe, [text])[0]]
        return {"skills": skills, "roles": suggestions, "model_version": self.version}


def log_roles(conn, result):
    """One row per CV, WITHOUT the CV text (it holds names and contacts): only the skills found."""
    cur = conn.execute(
        "INSERT INTO prediction_log (time, input, prediction, confidence, model_version)"
        " VALUES (?, ?, ?, ?, ?)",
        (tashkent_now(), "skills: " + ", ".join(result["skills"]),
         json.dumps([[r["role"], r["probability"]] for r in result["roles"]]),
         result["roles"][0]["probability"], result["model_version"]))
    conn.commit()
    return cur.lastrowid


def check_role_feedback(role):
    if role not in ROLES:
        return "Choose one of the roles in the list.", None
    return None, {"role": role}
