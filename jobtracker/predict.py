"""Everything the app needs to answer one request: input checks, the model, the prediction log.

No LLM here: the saved scikit-learn pipelines read the raw text directly.
"""
import json
import re

import joblib

from jobtracker.clean import scrub_pii
from jobtracker.config import REPO_MODELS_DIR
from jobtracker.data import LEVELS
from jobtracker.db import tashkent_now
from jobtracker.models import clean_texts, level_word, read_years, years_required
from jobtracker.registry import live_version, load
from jobtracker.salary import MAX_USD, MIN_USD

MIN_WORDS = 15        # only 2 of 4,375 real IT vacancies are shorter
MAX_CHARS = 6000
LOGGED_CHARS = 500         # the log keeps only the start of the input

# Words that show the text is about an IT job. Used only for a friendly warning.
_input_check = None


def input_check():
    """The learned input check (jobtracker/input_check.py), loaded once."""
    global _input_check
    if _input_check is None:
        _input_check = joblib.load(REPO_MODELS_DIR / "input_check.joblib")
    return _input_check


def check_input(text):
    """Return (error, warning). error = cannot predict; warning = predict but tell the user.
    Simple checks first (type, empty, length), then the learned check: is it a vacancy, is it
    an IT vacancy, is it like the posts we trained on (scripts/train_input_check.py)."""
    if not isinstance(text, str):
        return "Please send the vacancy as text.", None
    text = text.strip()
    if not text:
        return "The text is empty. Paste a job vacancy.", None
    if len(text) > MAX_CHARS:
        return f"The text is too long (max {MAX_CHARS} characters). Paste one vacancy.", None
    if len(re.findall(r"\w+", text)) < MIN_WORDS:
        return (f"The text is too short (at least {MIN_WORDS} words). Paste the full vacancy "
                "with role, requirements and experience.", None)
    error, warning, _ = input_check().check(text)
    return error, warning


GUESS_NOTE = ("the post does not state a level or experience, so this is a rough guess from the "
              "duties and skills (about half of such guesses are right)")


def explain_level(level_model, text):
    """(level, source, reason, confidence) with source "named" / "years" / "guess".
    New models (StatedOrGuessedLevel) explain themselves. Older ones (live v0 rule) are explained
    with their own reading of the text, so the reason always matches what the model did."""
    if hasattr(level_model, "explain"):
        level, source, confidence = level_model.explain(text)
        clean = clean_texts([text])[0]
        years = read_years(clean)
    else:
        level = str(level_model.predict([text])[0])
        clean = clean_texts([text])[0]
        years = years_required(clean)
        source = "named" if level_word(clean) else ("years" if years is not None else "guess")
        confidence = None
    if source == "named":
        reason = "stated in the post (it names the level)"
    elif source == "years":
        reason = (f"stated in the post: it asks for {years:g}+ years of experience "
                  "(under 1 year = junior, 1–3 = middle, 3+ = senior)")
    else:
        reason = GUESS_NOTE
    return level, source, reason, confidence


class Predictor:
    """One model version, loaded once."""

    def __init__(self, version=None):
        self.version = version or live_version()
        models, self.meta = load(self.version)
        self.level_model, self.salary_model = models["level"], models["salary"]

    def predict(self, text):
        level, source, reason, confidence = explain_level(self.level_model, text)
        salary = float(self.salary_model.predict([text])[0])
        if "salary_range_ratio" in self.meta:                # half of real salaries fall in here
            low_ratio, high_ratio = self.meta["salary_range_ratio"]
            low, high = salary * low_ratio, salary * high_ratio
        else:                                                # older models: +- the CV error
            low, high = salary - self.meta["salary_cv_mae"], salary + self.meta["salary_cv_mae"]
        return {
            "level": level,
            "level_source": source,                          # named / years / guess
            "reasons": [reason],
            "confidence": confidence,                        # only for guesses
            "salary_usd": round(salary, -1),
            "salary_low": max(MIN_USD, round(low, -1)),
            "salary_high": round(high, -1),
            "model_version": self.version,
        }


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
