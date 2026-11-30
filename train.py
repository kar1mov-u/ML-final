"""Rebuild the models from the database in one command.

    python train.py                  # compare all models with CV, save the best as the next version
    python train.py --cv-only        # only print the CV comparison (for the experiment log)
    python train.py --version v0 --level smart_keyword_rule --salary smart_keyword_median
                                     # save chosen models instead of the CV winners
    python train.py --version v1 --final
                                     # RELEASE ONLY: also score the test set, once

Steps
1. load unique IT vacancies from the DB, split by date (config.TEST_START)
2. on the TRAIN part only: time-ordered 5-fold cross-validation for every candidate
3. refit the chosen candidates on all train rows
4. save models/model_vN.joblib + model_vN.json (jobtracker/registry.py)
The test rows are never touched unless --final is given, and --final works only once.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit, cross_validate

from jobtracker import registry
from jobtracker.config import PROMPT_VERSION, TEST_START
from jobtracker.data import level_rows, load_vacancies, salary_rows
from jobtracker.db import connect, tashkent_now
from jobtracker.metrics import (LEVEL_SCORING, SALARY_SCORING, evaluate, macro_f1,
                                overestimated_30)
from jobtracker.models import (clean_texts, level_candidates, level_word, salary_candidates,
                               years_required)

CV = TimeSeriesSplit(n_splits=5)   # each fold: train on older posts, validate on the next ones


def cross_validate_all(candidates, X, y, scoring):
    """{name: {metric: mean CV score}} for every candidate."""
    results = {}
    for name, pipe in candidates.items():
        cv = cross_validate(pipe, X, y, cv=CV, scoring=scoring)
        results[name] = {m: round(float(cv[f"test_{m}"].mean()), 4) for m in scoring}
    return results


def validation_predictions(pipe, X, y):
    """Predictions for the CV validation folds (each post predicted by a model that never saw
    it). Returns (row positions, predictions). Used for the range and the breakdowns below."""
    rows, preds = [], []
    for fit_idx, val_idx in CV.split(X):
        model = clone(pipe).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        rows.extend(val_idx)
        preds.extend(model.predict(X.iloc[val_idx]))
    return np.array(rows), np.array(preds)


def salary_spread(pipe, X, y):
    """How real salaries spread around the prediction, measured on the CV validation folds:
    the 25th and 75th percentile of real / predicted. The app shows prediction x these two
    numbers as "half of similar jobs pay between ... and ...". Ratios, not +-, because salary
    errors are lopsided: a job is far more likely to pay 1.7x the estimate than 0.3x."""
    rows, pred = validation_predictions(pipe, X, y)
    low, high = np.percentile(y.to_numpy()[rows] / pred, [25, 75])
    return [round(float(low), 3), round(float(high), 3)]


def level_by_clue(pipe, X, y):
    """Macro F1 on the CV validation folds, split by what the post says about the level:
    names it ("Senior ..."), only gives years ("3+ years"), or neither. The label rule is
    "level word, else years", so the first two groups are mostly reading; "neither" is the
    real prediction task. Reported separately so a high total score cannot hide that."""
    rows, pred = validation_predictions(pipe, X, y)
    true = y.to_numpy()[rows]
    group = np.array([clue_group(t) for t in clean_texts(X)])[rows]
    return {g: {"posts": int((group == g).sum()),
                "macro_f1": round(macro_f1(true[group == g], pred[group == g]), 4)}
            for g in ["level word", "years only", "neither"] if (group == g).any()}


def by_language(level_pipe, salary_pipe, lv, sal):
    """Level macro F1 and salary MAE on the CV validation folds, per post language
    (ru / uz / en / mixed, from the extraction step). Shows whether, e.g., English posts,
    which are rarer in our data, get worse estimates."""
    result = {}
    rows, pred = validation_predictions(level_pipe, lv["text"], lv["level"])
    true, lang = lv["level"].to_numpy()[rows], lv["language"].to_numpy()[rows]
    for g in pd.unique(lang):
        result.setdefault(g, {})["level_macro_f1"] = round(macro_f1(true[lang == g], pred[lang == g]), 4)
        result[g]["level_posts"] = int((lang == g).sum())
    rows, pred = validation_predictions(salary_pipe, sal["text"], sal["salary_usd"])
    true, lang = sal["salary_usd"].to_numpy()[rows], sal["language"].to_numpy()[rows]
    for g in pd.unique(lang):
        result.setdefault(g, {})["salary_mae"] = round(float(np.mean(np.abs(true[lang == g] - pred[lang == g]))), 1)
        result[g]["salary_over30"] = round(overestimated_30(true[lang == g], pred[lang == g]), 3)
        result[g]["salary_posts"] = int((lang == g).sum())
    return dict(sorted(result.items(), key=lambda kv: -kv[1].get("level_posts", 0)))


def clue_group(text):
    if level_word(text):
        return "level word"
    return "years only" if years_required(text) is not None else "neither"


def print_table(title, results):
    metrics = list(next(iter(results.values())))
    print(f"\n{title}\n  {'model':26}" + "".join(f"{m:>10}" for m in metrics))
    for name, scores in results.items():
        print(f"  {name:26}" + "".join(f"{scores[m]:>10}" for m in metrics))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", help="e.g. v0, v1 (default: next free number)")
    parser.add_argument("--level", help="level model to save (default: best macro F1)")
    parser.add_argument("--salary", help="salary model to save (default: lowest MAE)")
    parser.add_argument("--final", action="store_true", help="score the test set (release only)")
    parser.add_argument("--cv-only", action="store_true", help="compare models, save nothing")
    args = parser.parse_args(argv)

    version = args.version or registry.next_version()
    if registry.exists(version):
        raise SystemExit(f"model_{version} already exists: versions are never overwritten.")
    if args.final and registry.released():
        raise SystemExit(f"The test set was already used in {registry.released()}. "
                         "It may be used only once (handbook rule).")

    # 1. data
    df = load_vacancies(connect())
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    lv, sal = level_rows(train), salary_rows(train)
    print(f"{len(df)} IT vacancies: {len(train)} train / {len(test)} test (test from {TEST_START})")
    print(f"train rows with level: {len(lv)}, with salary: {len(sal)}")

    # 2. cross-validation on train only
    level_cv = cross_validate_all(level_candidates(), lv["text"], lv["level"], LEVEL_SCORING)
    salary_cv = cross_validate_all(salary_candidates(), sal["text"], sal["salary_usd"], SALARY_SCORING)
    print_table("LEVEL (macro F1, higher is better)", level_cv)
    print_table("SALARY (MAE in USD and share overestimated >30%, lower is better)", salary_cv)
    if args.cv_only:
        return

    # 3. choose and refit on all train rows
    level_name = args.level or max(level_cv, key=lambda n: level_cv[n]["macro_f1"])
    salary_name = args.salary or min(salary_cv, key=lambda n: salary_cv[n]["mae"])
    level_model = level_candidates()[level_name].fit(lv["text"], lv["level"])
    salary_model = salary_candidates()[salary_name].fit(sal["text"], sal["salary_usd"])
    print(f"\nsaving {version}: level = {level_name}, salary = {salary_name}")
    by_clue = level_by_clue(level_candidates()[level_name], lv["text"], lv["level"])
    print("level macro F1 by what the post states (CV):",
          ", ".join(f"{g}: {v['macro_f1']} ({v['posts']} posts)" for g, v in by_clue.items()))
    languages = by_language(level_candidates()[level_name], salary_candidates()[salary_name], lv, sal)
    print("by post language (CV):")
    for g, v in languages.items():
        print(f"  {g:6} level F1 {v.get('level_macro_f1')} ({v.get('level_posts', 0)} posts) | "
              f"salary MAE {v.get('salary_mae')} USD, over30 {v.get('salary_over30')} "
              f"({v.get('salary_posts', 0)} posts)")

    # 4. (release only) the one and only test evaluation
    test_scores = evaluate(level_model, salary_model, test) if args.final else None
    if test_scores:
        print(f"TEST (computed once): {test_scores}")

    registry.save(version, {"level": level_model, "salary": salary_model}, {
        "created": tashkent_now(),
        "level_model": level_name,
        "salary_model": salary_name,
        "data": {
            "vacancies": len(df), "train": len(train), "test": len(test),
            "train_level_rows": len(lv), "train_salary_rows": len(sal),
            "first_post": str(df["posted_at"].min().date()) if len(df) else None,
            "test_start": TEST_START,
            "extraction_prompt": PROMPT_VERSION,
        },
        "cv": {"level": level_cv, "salary": salary_cv},
        "level_cv_by_clue": by_clue,          # honest view: "neither" = real prediction
        "cv_by_language": languages,
        "salary_cv_mae": salary_cv[salary_name]["mae"],
        # the app's range: prediction x [low, high] holds half of real salaries (CV)
        "salary_range_ratio": salary_spread(salary_candidates()[salary_name],
                                            sal["text"], sal["salary_usd"]),
        "test": test_scores,
    })
    print(f"wrote models/model_{version}.joblib and .json")
    if args.final:                      # the release becomes the model users get
        registry.set_live(version)
        print(f"models/LIVE -> {version}")


if __name__ == "__main__":
    main()
