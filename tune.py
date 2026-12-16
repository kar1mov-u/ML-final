"""Proof that each model's main setting was chosen by cross-validation. Changes nothing:
it trains no model to keep, saves no model and does not touch models.py. It only measures.

    python tune.py           # about 1 minute; writes docs/tuning_results.md

For each model we try ONE setting (C, alpha, k or depth) with a few values, using the same
time-ordered folds as train.py, on TRAIN rows only (the test set is never read).
The value written in models.py or roles.py is marked "used" in the table.
"""
import json

from sklearn.model_selection import cross_validate

from jobtracker import models, roles
from jobtracker.config import ROOT, TEST_START
from jobtracker.data import LEVEL_SCORING, SALARY_SCORING, level_rows, load_vacancies, salary_rows
from jobtracker.db import connect, tashkent_now
from train import CV

LEVEL_TUNING = [
    ("logistic_regression", "C", [0.3, 1, 3, 10, 30, 100, 300]),
    ("naive_bayes", "alpha", [0.03, 0.1, 0.3, 0.5, 1]),
]
SALARY_TUNING = [
    ("ridge", "alpha", [0.1, 0.3, 1, 3, 10]),
    ("knn", "n_neighbors", [5, 10, 25, 50]),
    ("decision_tree", "max_depth", [4, 8, 16]),
]
ROLES_TUNING = [
    ("logistic_regression", "C", [1, 3, 10, 30]),
    ("naive_bayes", "alpha", [0.03, 0.1, 0.3, 1]),
    ("knn", "n_neighbors", [10, 25, 50]),
]
TUNING_FILE = ROOT / "docs" / "tuning_results.md"


def try_values(title, pipe, setting, values, X, y, scorer, higher_is_better):
    """Cross-validate the pipeline once for each value of one setting of its model.
    Prints a small table and returns the same table as Markdown lines (for the results file)."""
    model = pipe.named_steps["model"]
    used = getattr(model, setting)

    # 1. score every value: mean of the 5 folds and the spread between them
    results = []
    for value in values:
        setattr(model, setting, value)
        result = cross_validate(pipe, X, y, cv=CV, scoring=scorer, n_jobs=-1)   # n_jobs=-1: all CPU cores
        scores = result["test_score"]
        results.append((value, scores.mean(), scores.std()))
    setattr(model, setting, used)          # put the used value back

    # 2. the best value
    best = results[0]
    for row in results:
        if higher_is_better and row[1] > best[1]:
            best = row
        if not higher_is_better and row[1] < best[1]:
            best = row

    # 3. print for the terminal, and the same as Markdown for the file
    print(f"\n  {title}  ({setting})")
    print(f"  {'value':>8}  {'mean':>9}  {'spread':>8}")
    lines = ["", f"**{title}** ({setting})", "", "| Value | Mean CV score | Spread (std) | |", "|---:|---:|---:|---|"]
    for value, mean, spread in results:
        mark = ""
        if value == used:
            mark = "used"
        if value == best[0]:
            mark = (mark + " best").strip()
        print(f"  {value:>8}  {mean:>9.4f}  {spread:>8.4f}  {mark}")
        lines.append(f"| {value} | {mean:.4f} | {spread:.4f} | {mark} |")
    return lines


def section(title):
    """A heading: printed for the terminal, Markdown for the file."""
    print("\n" + "=" * 50 + "\n" + title + "\n" + "=" * 50)
    return ["", "## " + title]


def tune():
    df = load_vacancies(connect())
    train = df[df["split"] == "train"]
    lines = ["# Hyperparameter search", "",
             f"Written by `python tune.py` on {tashkent_now()[:10]}. Train rows only (posted before "
             f"{TEST_START}), the same 5 time-ordered folds as the model comparison. The test set is not read.",
             "\"used\" = the value written in models.py / roles.py; \"best\" = the best mean CV score."]

    lines += section("Level: macro F1 (higher is better)")
    lv = level_rows(train)
    for name, setting, values in LEVEL_TUNING:
        pipe = models.level_candidates()[name]
        lines += try_values(name, pipe, setting, values, lv["text"], lv["level"],
                            LEVEL_SCORING["macro_f1"], higher_is_better=True)

    lines += section("Salary: MAE in USD (lower is better)")
    sal = salary_rows(train)
    for name, setting, values in SALARY_TUNING:
        pipe = models.salary_candidates()[name]
        lines += try_values(name, pipe, setting, values, sal["text"], sal["salary_usd"],
                            SALARY_SCORING["mae"], higher_is_better=False)

    lines += section("CV role finder: top-3 accuracy (higher is better)")
    rows = roles.role_rows(train)
    skill_lists = [json.loads(s or "[]") for s in rows["skills"]]
    vocab = roles.skill_vocabulary(skill_lists)
    for name, setting, values in ROLES_TUNING:
        pipe = roles.role_candidates(vocab)[name]
        lines += try_values(name, pipe, setting, values, rows["text"], rows["role"],
                            roles.top3_accuracy, higher_is_better=True)

    TUNING_FILE.write_text("\n".join(lines) + "\n")
    print("\nwritten to docs/tuning_results.md")


if __name__ == "__main__":
    tune()
