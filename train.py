"""Rebuild the models from the database in one command.

    python train.py --cv-only            # compare all models with cross-validation, save nothing
    python train.py                      # save the best as the next version (models/model_vN.*)
    python train.py --version v1 --final # RELEASE ONLY: also scores the test set, once
    python train.py --roles --cv-only    # CV role finder: compare the role models (roles.py)
    python train.py --roles --final      # role finder release: models/roles_vN.*, test sets once
    python train.py --cv-only --original # experiment: the same on the original (untranslated) text

1. load the unique IT vacancies (English translations); split by date (train: before TEST_START, test: after)
2. on the TRAIN part only: time-ordered 5-fold cross-validation of every candidate
   (learn on older posts, check on the next newer ones)
3. refit the best level and salary models on all train rows; measure the salary range
4. save models/model_vN.joblib + .json. The test rows are touched only with --final, and
   --final works only once.
"""
import argparse
import json
from collections import Counter

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit, cross_validate

from jobtracker import models, roles
from jobtracker.config import PROMPT_VERSION, TEST_START
from jobtracker.data import (LEVEL_SCORING, SALARY_SCORING, evaluate, level_rows, load_vacancies,
                             salary_rows)
from jobtracker.db import connect, tashkent_now

# 5 time-ordered folds: each trains on older posts and validates on the next newer ones.
# Not random KFold: that would let the model learn from the future.
CV = TimeSeriesSplit(n_splits=5)


def cross_validate_all(candidates, X, y, scoring):
    """{model name: {metric: mean CV score}}."""
    results = {}
    for name, pipe in candidates.items():
        cv = cross_validate(pipe, X, y, cv=CV, scoring=scoring)
        results[name] = {m: round(float(cv[f"test_{m}"].mean()), 4) for m in scoring}
    return results


def salary_spread(pipe, X, y):
    """The 25th and 75th percentile of real / predicted salary on the CV validation folds.
    The app shows "half of similar jobs pay between estimate x low and estimate x high"."""
    ratios = []
    for fit_idx, val_idx in CV.split(X):
        model = clone(pipe).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        ratios.extend(y.iloc[val_idx].to_numpy() / model.predict(X.iloc[val_idx]))
    low, high = np.percentile(ratios, [25, 75])
    return [round(float(low), 3), round(float(high), 3)]


def train_roles(args):
    """The CV role finder (roles.py): same steps as the level/salary models, own files roles_vN."""
    from sklearn.metrics import f1_score

    def top3(est, X, y):
        return roles.top3_accuracy(est, X, y)

    def macro(est, X, y):
        return f1_score(y, est.predict(X), average="macro", zero_division=0)

    scoring = {"top3_acc": top3, "macro_f1": macro}
    if args.final and models.released("roles"):
        raise SystemExit("The role test sets were already used. They may be used only once.")

    conn = connect()
    df = roles.role_rows(load_vacancies(conn))
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    vocab = roles.skill_vocabulary(train["skills"].map(lambda s: json.loads(s or "[]")))
    print(f"{len(df)} vacancies with a role: {len(train)} train / {len(test)} test; "
          f"{len(vocab)} skills in the skill list")
    results = cross_validate_all(roles.role_candidates(vocab), train["text"], train["role"], scoring)
    print_table("ROLES (top-3 accuracy and macro F1, higher is better)", results)
    if args.cv_only:
        return

    name = args.level or max(results, key=lambda n: (results[n]["top3_acc"], results[n]["macro_f1"]))
    pipe = roles.role_candidates(vocab)[name].fit(train["text"], train["role"])
    finder = pipe.named_steps["skills"]
    # the skills employers ask for most in each role ("you could add ..."), from train vacancies
    top_skills = {r: [s for s, _ in Counter(sk for t in g["text"] for sk in finder.find(t)).most_common(12)]
                  for r, g in train.groupby("role")}
    test_scores = None
    if args.final:
        # score only what the app would answer: texts with at least MIN_SKILLS known skills
        from jobtracker.service import MIN_SKILLS
        answerable = lambda d: d[[len(finder.find(t)) >= MIN_SKILLS for t in d["text"]]]
        all_seekers = roles.load_seekers(conn)
        seekers, all_test, test = answerable(all_seekers), test, answerable(test)
        print(f"left out (fewer than {MIN_SKILLS} skills, the app refuses them): "
              f"{len(all_test) - len(test)} test vacancies, {len(all_seekers) - len(seekers)} job seekers")
        test_scores = {
            "vacancies": {"rows": len(test), "top3_acc": round(top3(pipe, test["text"], test["role"]), 4),
                          "macro_f1": round(macro(pipe, test["text"], test["role"]), 4)},
            "job_seekers": {"rows": len(seekers),
                            "top3_acc": round(top3(pipe, seekers["text"], seekers["role"]), 4),
                            "macro_f1": round(macro(pipe, seekers["text"], seekers["role"]), 4)},
        }
        print(f"TEST (computed once): {test_scores}")
    version = models.next_version("roles")
    models.save(version, pipe, {
        "created": tashkent_now(), "model": name,
        "data": {"train": len(train), "test": len(test), "skills": len(vocab), "test_start": TEST_START,
                 "role_counts": train["role"].value_counts().to_dict()},
        "cv": results, "top_skills": top_skills, "test": test_scores,
    }, kind="roles")
    print(f"saving roles_{version}: {name} -> models/roles_{version}.joblib and .json")


def print_table(title, results):
    metrics = list(next(iter(results.values())))
    print(f"\n{title}\n  {'model':24}" + "".join(f"{m:>10}" for m in metrics))
    for name, scores in results.items():
        print(f"  {name:24}" + "".join(f"{scores[m]:>10}" for m in metrics))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", help="e.g. v1 (default: next free number)")
    parser.add_argument("--level", help="level model to save (default: best macro F1)")
    parser.add_argument("--salary", help="salary model to save (default: lowest MAE)")
    parser.add_argument("--final", action="store_true", help="score the test set (release only)")
    parser.add_argument("--cv-only", action="store_true", help="compare models, save nothing")
    parser.add_argument("--roles", action="store_true", help="train the CV role finder instead")
    parser.add_argument("--original", action="store_true",
                        help="train on the original text instead of the English translations")
    args = parser.parse_args(argv)
    if args.roles:
        return train_roles(args)

    version = args.version or models.next_version()
    if models.exists(version):
        raise SystemExit(f"model_{version} already exists: versions are never overwritten.")
    if args.final and models.released():
        raise SystemExit(f"The test set was already used in {models.released()}. "
                         "It may be used only once (handbook rule).")

    # 1. data
    df = load_vacancies(connect(), english=not args.original)
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    lv, sal = level_rows(train), salary_rows(train)
    print(f"{len(df)} IT vacancies: {len(train)} train / {len(test)} test (test from {TEST_START})")
    print(f"train rows with level: {len(lv)}, with salary: {len(sal)}")

    # 2. cross-validation on train only
    level_cv = cross_validate_all(models.level_candidates(), lv["text"], lv["level"], LEVEL_SCORING)
    salary_cv = cross_validate_all(models.salary_candidates(), sal["text"], sal["salary_usd"],
                                   SALARY_SCORING)
    print_table("LEVEL (macro F1, higher is better)", level_cv)
    print_table("SALARY (MAE in USD and share overestimated >30%, lower is better)", salary_cv)
    if args.cv_only:
        return

    # 3. choose and refit on all train rows
    level_name = args.level or max(level_cv, key=lambda n: level_cv[n]["macro_f1"])
    salary_name = args.salary or min(salary_cv, key=lambda n: salary_cv[n]["mae"])
    level_model = models.level_candidates()[level_name].fit(lv["text"], lv["level"])
    salary_model = models.salary_candidates()[salary_name].fit(sal["text"], sal["salary_usd"])
    print(f"\nsaving {version}: level = {level_name}, salary = {salary_name}")

    # 4. (release only) the one and only test evaluation, then save
    test_scores = evaluate(level_model, salary_model, test) if args.final else None
    if test_scores:
        print(f"TEST (computed once): {test_scores}")
    models.save(version, {"level": level_model, "salary": salary_model}, {
        "created": tashkent_now(),
        "level_model": level_name,
        "salary_model": salary_name,
        "data": {"vacancies": len(df), "train": len(train), "test": len(test),
                 "train_level_rows": len(lv), "train_salary_rows": len(sal),
                 "test_start": TEST_START, "extraction_prompt": PROMPT_VERSION,
                 "text": "original" if args.original else "english translation"},
        "cv": {"level": level_cv, "salary": salary_cv},
        "salary_cv_mae": salary_cv[salary_name]["mae"],
        "salary_range_ratio": salary_spread(models.salary_candidates()[salary_name],
                                            sal["text"], sal["salary_usd"]),
        "test": test_scores,
    })
    print(f"wrote models/model_{version}.joblib and .json")
    if args.final:                      # the release becomes the model users get
        models.set_live(version)
        print(f"models/LIVE -> {version}")


if __name__ == "__main__":
    main()
