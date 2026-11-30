"""Learning curve for the decision note: would more data help?

    python -m scripts.learning_curve        # writes docs/learning_curve.md

Train part only. The newest 20% of it is held out as validation (never the test set); the model
learns from the newest 20%, 40%, ... 100% of the older posts (the most recent data first, as when
the weekly job adds new posts) and is scored on the same validation posts each time.
If the validation score still improves at 100%, more data should help; if it is flat, it won't.
"""
from pathlib import Path

from jobtracker.data import level_rows, load_vacancies, salary_rows
from jobtracker.db import connect
from jobtracker.metrics import evaluate
from jobtracker.models import level_candidates, salary_candidates

LEVEL_MODEL, SALARY_MODEL = "logistic_regression_hints", "linear_ridge_hints_log"
FRACTIONS = [0.2, 0.4, 0.6, 0.8, 1.0]


def main():
    df = load_vacancies(connect())
    train = df[df["split"] == "train"]                        # oldest first; test never used
    cut = int(len(train) * 0.8)
    older, valid = train.iloc[:cut], train.iloc[cut:]

    rows = []
    for frac in FRACTIONS:
        part = older.iloc[int(len(older) * (1 - frac)):]      # the newest `frac` of older posts
        lv, sal = level_rows(part), salary_rows(part)
        level_model = level_candidates()[LEVEL_MODEL].fit(lv["text"], lv["level"])
        salary_model = salary_candidates()[SALARY_MODEL].fit(sal["text"], sal["salary_usd"])
        s = evaluate(level_model, salary_model, valid)
        rows.append((frac, len(part), s["level_macro_f1"], s["salary_mae"]))
        print(f"{frac:.0%} of training posts ({len(part)}): level F1 {s['level_macro_f1']}, "
              f"salary MAE {s['salary_mae']}")

    lines = [
        "# Learning curve", "",
        f"Models: level `{LEVEL_MODEL}`, salary `{SALARY_MODEL}`. Validation = newest 20% of the "
        f"train part ({len(valid)} posts, from {valid['posted_at'].min():%Y-%m-%d}); never the test set.",
        "", "| Training posts used | Posts | Level macro F1 | Salary MAE (USD) |", "|---|---|---|---|",
    ] + [f"| {f:.0%} | {n} | {f1} | {mae} |" for f, n, f1, mae in rows] + [
        "", "**Reading it:** if the last rows still improve, more data helps (keep collecting weekly); "
        "if they are flat, better features or labels matter more than more posts.",
    ]
    Path("docs/learning_curve.md").write_text("\n".join(lines) + "\n")
    print("wrote docs/learning_curve.md")


if __name__ == "__main__":
    main()
