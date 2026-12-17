"""Proof that each model's main setting was chosen by cross-validation. Changes nothing:
it trains no model to keep, saves no model and does not touch models.py. It only measures.

    python tune.py           # a few minutes; writes docs/tuning_results.md

For each model we try ONE setting (C, alpha, k or depth) with a few values, using the same
time-ordered folds as train.py, on TRAIN rows only (the test set is never read).
The value written in models.py or roles.py is marked "used" in the table.

The last part compares our released models (LogReg for level, Ridge for salary) with two models
from OUTSIDE the course, linear SVM and Random Forest, on the same folds. They are only measured
here, never trained for the app: the brief allows course models only (CLAUDE.md, hard rule 4).
"""
import json

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_validate
from sklearn.svm import LinearSVC, LinearSVR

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


# --- models outside the course: measured only, never used by the app --------------------------
# Same clean -> TF-IDF Pipeline as our models, so only the model differs.

def outside_level_models():
    return {
        # linear SVM: a straight boundary over word weights, like LogReg, but a different loss
        # (hinge) and no probabilities. class_weight as in our LogReg, so the comparison is fair
        "linear_svm": models.make(LinearSVC(C=1.0, class_weight="balanced", max_iter=10_000),
                                  models.tfidf()),
        # Random Forest: 300 deep trees, each on a random sample of posts and words, voting
        "random_forest": models.make(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=1, class_weight="balanced", n_jobs=-1, random_state=0),
            models.tfidf()),
    }


def outside_salary_models():
    return {
        # linear SVR: linear like Ridge, but ignores errors smaller than epsilon ($100) and
        # grows the penalty linearly (not squared) for bigger ones
        "linear_svr": models.make(LinearSVR(C=1.0, epsilon=100, loss="epsilon_insensitive",
                                            max_iter=20_000, random_state=0), models.tfidf()),
        "random_forest": models.make(RandomForestRegressor(
            n_estimators=300, min_samples_leaf=1, max_features="sqrt", n_jobs=-1, random_state=0),
            models.tfidf()),
    }


# (model, setting, values) tried for each outside model, so each gets its best chance
OUTSIDE_LEVEL_TUNING = [
    ("linear_svm", "C", [0.03, 0.1, 0.3, 1, 3]),
    ("random_forest", "min_samples_leaf", [1, 3, 10]),
]
OUTSIDE_SALARY_TUNING = [
    ("linear_svr", "C", [100, 300, 1000, 3000]),       # target is in USD, so C is large
    ("random_forest", "min_samples_leaf", [1, 3, 10]),
]


def try_values(title, pipe, setting, values, X, y, scorer, higher_is_better):
    """Cross-validate the pipeline once for each value of one setting of its model.
    Prints a small table and returns the same table as Markdown lines (for the results file),
    and the best row: (value, mean score, spread)."""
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
    return lines, best


def section(title):
    """A heading: printed for the terminal, Markdown for the file."""
    print("\n" + "=" * 50 + "\n" + title + "\n" + "=" * 50)
    return ["", "## " + title]


def summary(title, rows, higher_is_better):
    """Best CV score of our model (first row) next to each outside model, and who wins.
    The verdict comes from the numbers: a difference smaller than the fold spread is called a tie."""
    _, ours_mean, ours_spread = rows[0][1]
    print(f"\n  {title}")
    lines = ["", f"**Summary: {title}**", "",
             "| Model | Best setting | Mean CV score | Spread (std) | vs ours |", "|---|---:|---:|---:|---|"]
    for name, (value, mean, spread) in rows:
        if name.endswith("(ours)"):
            verdict = ""
        else:
            ours_better = ours_mean > mean if higher_is_better else ours_mean < mean
            gap = abs(ours_mean - mean)
            if gap < ours_spread:
                verdict = f"tie (gap {gap:.4f} < fold spread {ours_spread:.4f})"
            elif ours_better:
                verdict = f"ours better by {gap:.4f}"
            else:
                verdict = f"**outside model better by {gap:.4f}**"
        print(f"  {name:<28} {str(value):>6}  {mean:>9.4f}  {spread:>8.4f}  {verdict}")
        lines.append(f"| {name} | {value} | {mean:.4f} | {spread:.4f} | {verdict} |")
    return lines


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
        table, best = try_values(name, pipe, setting, values, lv["text"], lv["level"],
                                 LEVEL_SCORING["macro_f1"], higher_is_better=True)
        lines += table
        if name == "logistic_regression":
            ours_level = best

    lines += section("Salary: MAE in USD (lower is better)")
    sal = salary_rows(train)
    for name, setting, values in SALARY_TUNING:
        pipe = models.salary_candidates()[name]
        table, best = try_values(name, pipe, setting, values, sal["text"], sal["salary_usd"],
                                 SALARY_SCORING["mae"], higher_is_better=False)
        lines += table
        if name == "ridge":
            ours_salary = best

    lines += section("CV role finder: top-3 accuracy (higher is better)")
    rows = roles.role_rows(train)
    skill_lists = [json.loads(s or "[]") for s in rows["skills"]]
    vocab = roles.skill_vocabulary(skill_lists)
    for name, setting, values in ROLES_TUNING:
        pipe = roles.role_candidates(vocab)[name]
        table, _ = try_values(name, pipe, setting, values, rows["text"], rows["role"],
                              roles.top3_accuracy, higher_is_better=True)
        lines += table

    lines += section("Outside the course: linear SVM and Random Forest vs our models")
    lines += ["", "Measured only; the app never uses them (the brief allows course models only). Each "
              "outside model gets its main setting tuned on the same folds, so it gets its best chance."]
    level_rows_ = [("logistic_regression (ours)", ours_level)]
    for name, setting, values in OUTSIDE_LEVEL_TUNING:
        table, best = try_values("level: " + name, outside_level_models()[name], setting, values,
                                 lv["text"], lv["level"], LEVEL_SCORING["macro_f1"], higher_is_better=True)
        lines += table
        level_rows_.append((name, best))
    salary_rows_ = [("ridge (ours)", ours_salary)]
    for name, setting, values in OUTSIDE_SALARY_TUNING:
        table, best = try_values("salary: " + name, outside_salary_models()[name], setting, values,
                                 sal["text"], sal["salary_usd"], SALARY_SCORING["mae"], higher_is_better=False)
        lines += table
        salary_rows_.append((name, best))
    lines += summary("Level macro F1 (higher is better)", level_rows_, higher_is_better=True)
    lines += summary("Salary MAE in USD (lower is better)", salary_rows_, higher_is_better=False)

    TUNING_FILE.write_text("\n".join(lines) + "\n")
    print("\nwritten to docs/tuning_results.md")


if __name__ == "__main__":
    tune()
