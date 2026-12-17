"""Proof that each model's main setting was chosen by cross-validation. Changes nothing:
it trains no model to keep, saves no model and does not touch models.py. It only measures.

    python tune.py           # about a minute; writes docs/tuning_results.md

For each model we try ONE setting (C, alpha, k, depth ...) with a few values, using the same
time-ordered folds as train.py, on TRAIN rows only (the test set is never read).

Linear SVM and Random Forest are cross-validated the same way. A summary table lists the best
setting of every model and its scores. The app only uses the models in models.py and roles.py.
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
    ("linear_svm", "C", [0.03, 0.1, 0.3, 1, 3]),
    ("random_forest", "min_samples_leaf", [1, 3, 10]),
]
SALARY_TUNING = [
    ("ridge", "alpha", [0.1, 0.3, 1, 3, 10]),
    ("knn", "n_neighbors", [5, 10, 25, 50]),
    ("decision_tree", "max_depth", [4, 8, 16]),
    ("linear_svr", "C", [100, 300, 1000, 3000]),        # target is in USD, so C is large
    ("random_forest", "min_samples_leaf", [1, 3, 10]),
]
ROLES_TUNING = [
    ("logistic_regression", "C", [1, 3, 10, 30]),
    ("naive_bayes", "alpha", [0.03, 0.1, 0.3, 1]),
    ("knn", "n_neighbors", [10, 25, 50]),
]
TUNING_FILE = ROOT / "docs" / "tuning_results.md"


# --- two more models to compare with: compared here only, not in models.py --------------------
# Same clean -> TF-IDF Pipeline as our models, so only the model differs.

def level_pipelines():
    return {
        **models.level_candidates(),
        # linear SVM: a straight boundary over word weights, like LogReg, but a different loss
        # (hinge) and no probabilities. class_weight as in our LogReg, so the comparison is fair
        "linear_svm": models.make(LinearSVC(C=1.0, class_weight="balanced", max_iter=10_000),
                                  models.tfidf()),
        # Random Forest: 300 deep trees, each on a random sample of posts and words, voting
        "random_forest": models.make(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=1, class_weight="balanced", n_jobs=-1, random_state=0),
            models.tfidf()),
    }


def salary_pipelines():
    return {
        **models.salary_candidates(),
        # linear SVR: linear like Ridge, but ignores errors smaller than epsilon ($100) and
        # grows the penalty linearly (not squared) for bigger ones
        "linear_svr": models.make(LinearSVR(C=1.0, epsilon=100, loss="epsilon_insensitive",
                                            max_iter=20_000, random_state=0), models.tfidf()),
        "random_forest": models.make(RandomForestRegressor(
            n_estimators=300, min_samples_leaf=1, max_features="sqrt", n_jobs=-1, random_state=0),
            models.tfidf()),
    }


def table(title, header, rows):
    """Print one aligned table and return the same table as Markdown lines."""
    cells = [[str(c) for c in row] for row in [header] + rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    print(f"\n{title}")
    for row in cells:
        print("  " + "  ".join(c.ljust(w) if i == 0 else c.rjust(w)
                               for i, (c, w) in enumerate(zip(row, widths))))
    return (["", f"**{title}**", "", "| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
            + ["| " + " | ".join(row) + " |" for row in cells[1:]])


def try_values(title, pipe, setting, values, X, y, scorer, higher_is_better):
    """Cross-validate the pipeline once per value of one setting of its model.
    Returns the table (Markdown lines) and the best row: (value, mean, std)."""
    model = pipe.named_steps["model"]
    used = getattr(model, setting)
    results = []
    for value in values:
        setattr(model, setting, value)
        scores = cross_validate(pipe, X, y, cv=CV, scoring=scorer, n_jobs=-1)["test_score"]
        results.append((value, scores.mean(), scores.std()))
    setattr(model, setting, used)                       # put the value from models.py back

    best = (max if higher_is_better else min)(results, key=lambda r: r[1])
    rows = [[value, f"{mean:.4f}", f"{std:.4f}"] for value, mean, std in results]
    return table(f"{title} ({setting})", [setting, "mean", "std"], rows), best


def summary(title, best_of):
    """The best setting of every model and its scores."""
    rows = [[name, value, f"{mean:.4f}", f"{std:.4f}"] for name, (value, mean, std) in best_of.items()]
    return table(title, ["model", "setting", "mean", "std"], rows)


def tune():
    df = load_vacancies(connect())
    train = df[df["split"] == "train"]
    lines = ["# Tuning results", "",
             f"`python tune.py` · {tashkent_now()[:10]} · train rows (before {TEST_START}) · TimeSeriesSplit(5)"]

    lines += ["", "## Level · macro F1 (higher is better)"]
    lv = level_rows(train)
    best_level = {}
    for name, setting, values in LEVEL_TUNING:
        t, best_level[name] = try_values(name, level_pipelines()[name], setting, values,
                                         lv["text"], lv["level"], LEVEL_SCORING["macro_f1"], True)
        lines += t
    lines += summary("Level · best of each model (macro F1, higher is better)", best_level)

    lines += ["", "## Salary · MAE in USD (lower is better)"]
    sal = salary_rows(train)
    best_salary = {}
    for name, setting, values in SALARY_TUNING:
        t, best_salary[name] = try_values(name, salary_pipelines()[name], setting, values,
                                          sal["text"], sal["salary_usd"], SALARY_SCORING["mae"], False)
        lines += t
    lines += summary("Salary · best of each model (MAE, lower is better)", best_salary)

    lines += ["", "## CV role finder · top-3 accuracy (higher is better)"]
    rows = roles.role_rows(train)
    vocab = roles.skill_vocabulary([json.loads(s or "[]") for s in rows["skills"]])
    for name, setting, values in ROLES_TUNING:
        t, _ = try_values(name, roles.role_candidates(vocab)[name], setting, values,
                          rows["text"], rows["role"], roles.top3_accuracy, True)
        lines += t

    TUNING_FILE.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    tune()
