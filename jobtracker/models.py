"""All models: every candidate is ONE scikit-learn Pipeline that takes the raw post text.

    raw text -> clean (lower-case, salary numbers removed: leakage guard) -> TF-IDF -> model

Level  (classification): dummy, keyword rule (smart baseline), Naive Bayes, Logistic Regression
Salary (regression):     dummy, title-keyword median (smart baseline), Linear Regression,
                         Ridge (linear regression with a penalty), kNN, Decision Tree
The same Pipeline object is cross-validated, saved, and used by the app, so training and serving
prepare the text the same way.

The bottom of the file is the model registry: models/model_vN.joblib + .json, and models/LIVE.
(Saved model files refer to clean_texts, KeywordLevelRule and KeywordSalaryMedian by name: keep
those names, or old model versions can no longer be loaded.)
"""
import json
import re
import shutil

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeRegressor

from jobtracker.clean import strip_salary
from jobtracker.config import MODEL_VERSION, MODELS_DIR, REPO_MODELS_DIR


def clean_texts(texts):
    """Lower-case and remove salary amounts/currencies (leakage guard, see clean.py)."""
    return [strip_salary(str(t)).lower() for t in texts]


# --- smart baselines: simple rules, written as estimators so they fit in a Pipeline ----------

# The level label rule (the LLM was told the same): a level word wins, else the years asked for.
LEVEL_WORDS = {
    "senior": r"\b(senior|сеньор|синьор|lead|лид|team ?lead|head of)\b",
    "middle": r"\b(middle|мидл)\b",
    "junior": r"\b(junior|джун\w*|intern|стажер\w*|стажёр\w*|amaliyotchi|trainee)\b",
}
YEARS = re.compile(r"(\d+(?:[.,]\d)?)\s*\+?\s*(?:years?|yrs?|год\w*|лет|yil)", re.IGNORECASE)
# a range like "1–3 years", "1 to 3 years" (hh.uz writes "Work experience: 1–3 years" on every vacancy)
YEARS_RANGE = re.compile(r"(\d+(?:[.,]\d)?)\s*(?:[-–—]|to|до)\s*\d+(?:[.,]\d)?\s*\+?\s*(?:years?|yrs?|год\w*|лет|yil)",
                         re.IGNORECASE)


def level_word(text):
    """The first level named in the text ("senior", "junior", ...), or None."""
    return next((lvl for lvl, pattern in LEVEL_WORDS.items() if re.search(pattern, text)), None)


def years_required(text, lowest_in_range=False):
    """Years of experience asked for ("3+ years" -> 3.0), or None.
    For a range ("1–3 years") v1 reads the upper number (3, a bug found at the v1 release);
    lowest_in_range=True reads the lower one (1), like the label rule (minimum years)."""
    match = YEARS.search(text)
    if not match:
        return None
    number = match.group(1)
    if lowest_in_range:
        whole = YEARS_RANGE.search(text[:match.end()])
        if whole and whole.end() == match.end():          # this number ends a range
            number = whole.group(1)
    return float(number.replace(",", "."))


def level_from_years(years):
    return "junior" if years < 1 else "middle" if years < 3 else "senior"


class KeywordLevelRule(BaseEstimator, ClassifierMixin):
    """A level word wins, else the years of experience, else the most frequent training level.
    lowest_in_range=True (v2 candidate): "1–3 years" counts as 1 year, not 3. Saved v1 files have no
    such setting, so getattr() below keeps them exactly as released."""

    def __init__(self, lowest_in_range=False):
        self.lowest_in_range = lowest_in_range

    def fit(self, X, y):
        self.classes_, counts = np.unique(y, return_counts=True)
        self.fallback_ = self.classes_[np.argmax(counts)]
        return self

    def _one(self, text):
        years = years_required(text, getattr(self, "lowest_in_range", False))
        return level_word(text) or (level_from_years(years) if years is not None else self.fallback_)

    def predict(self, X):
        return np.array([self._one(t) for t in X])


SALARY_KEYWORDS = [
    "data scien", "machine learning", "devops", "android", "ios", "flutter", "react native",
    "golang", "go developer", "java ", "kotlin", "python", "php", "laravel", ".net", "c#",
    "node", "react", "vue", "angular", "frontend", "front-end", "backend", "back-end",
    "fullstack", "full stack", "qa", "tester", "ui/ux", "designer", "1c", "analyst",
    "project manager", "product manager", "sysadmin", "системный администратор",
]


class KeywordSalaryMedian(BaseEstimator, RegressorMixin):
    """Smart baseline from the brief: median salary of posts with the same job-title keyword
    (e.g. "python"). Searched in the title lines (first 3 non-empty lines) first, then in the
    whole text; no keyword, or fewer than 5 posts with it -> the overall median."""

    @staticmethod
    def _keyword(text):
        title = " ".join([line for line in text.splitlines() if line.strip()][:3])
        for part in (title, text):
            found = next((k for k in SALARY_KEYWORDS if k in part), None)
            if found:
                return found
        return None

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        keys = np.array([self._keyword(t) for t in X], dtype=object)
        self.overall_ = float(np.median(y))
        # a keyword gets its own median only with at least 5 posts; fewer would be one lucky
        # salary, so those posts use the overall median instead
        self.medians_ = {k: float(np.median(y[keys == k])) for k in set(keys) - {None}
                         if (keys == k).sum() >= 5}
        return self

    def predict(self, X):
        return np.array([self.medians_.get(self._keyword(t), self.overall_) for t in X])


# --- the candidates --------------------------------------------------------------------------

def tfidf():
    """Words and word pairs, ignoring words in fewer than 3 posts. token_pattern keeps
    1-character tokens, so "3 years" keeps its "3"."""
    return TfidfVectorizer(
        # single words AND word pairs: pairs keep meaning, e.g. "3 years", "team lead"
        ngram_range=(1, 2),
        # drop words seen in fewer than 3 posts: typos and one-off words can't generalise
        min_df=3,
        # keep at most the 20,000 most frequent words/pairs (log row 12: 50k was worse)
        max_features=20_000,
        # count -> 1 + log(count): a word said 10 times is not 10x more important
        sublinear_tf=True,
        # the default pattern drops 1-character tokens; this one keeps the "3" in "3 years"
        # (log row 11: level F1 0.556 -> 0.576)
        token_pattern=r"(?u)\b\w+\b")


def make(model, features=None):
    """clean -> [TF-IDF] -> model, as one Pipeline."""
    steps = [("clean", FunctionTransformer(clean_texts))]
    if features is not None:
        steps.append(("features", features))
    return Pipeline(steps + [("model", model)])


def level_candidates():
    return {
        # always answers the most common level (middle): the lowest bar
        "dummy_most_frequent": make(DummyClassifier(strategy="most_frequent")),
        "smart_keyword_rule": make(KeywordLevelRule()),
        # lowest_in_range: "1-3 years" is read as 1 (middle), like the label rule (log row 44)
        "keyword_rule_ranges": make(KeywordLevelRule(lowest_in_range=True)),   # v2 candidate
        # alpha = smoothing: adds a small count to every word, so a word never seen with a level
        # doesn't give probability 0. tune.py: alpha 0.03 is best (0.53), still below LogReg (0.72)
        "naive_bayes": make(MultinomialNB(alpha=0.5), tfidf()),
        "logistic_regression": make(LogisticRegression(
            # C = how free the model is (bigger C = weaker penalty on large weights).
            # CV on train: score rises up to C=30, then stays flat (log row 45, tune.py)
            C=30,
            # more steps for the solver, so it finishes learning 3 x 20,000 weights
            max_iter=5000,
            # mistakes on rare levels cost more (junior ~2.2x, middle ~0.6x), so all 3 levels
            # count the same, like macro F1. Without it: always worse (log row 45)
            class_weight="balanced"), tfidf()),
    }


def salary_candidates():
    return {
        # always answers the median salary: the lowest bar (median, not mean: a few $9,000
        # posts would pull a mean up)
        "dummy_median": make(DummyRegressor(strategy="median")),
        "smart_keyword_median": make(KeywordSalaryMedian()),
        # no settings: plain least squares (overfits: more word features than posts)
        "linear_regression": make(LinearRegression(), tfidf()),
        # Ridge = linear regression with a penalty that keeps weights small: with thousands of
        # word features and a few thousand posts, plain linear regression overfits.
        # alpha = penalty strength; CV: 0.3 and 1 are within $1, 3+ is worse (tune.py)
        "ridge": make(Ridge(alpha=1.0), tfidf()),
        "knn": make(KNeighborsRegressor(
            # average the salaries of the 10 most similar posts (tune.py: 25 is $5 better)
            n_neighbors=10,
            # cosine = compare which words are used, not how long the post is
            metric="cosine",
            # closer posts count more in the average
            weights="distance"), tfidf()),
        "decision_tree": make(DecisionTreeRegressor(
            # at most 8 yes/no questions deep; deeper trees overfit (tune.py: depth 4 is best)
            max_depth=8,
            # every leaf (final answer) is a median of at least 10 posts, not 1 lucky post
            min_samples_leaf=10,
            # fixed seed: the same tree every run
            random_state=0), tfidf()),
    }


# --- model registry -----------------------------------------------------------------------
#   models/model_vN.joblib   level + salary pipelines: {"level": ..., "salary": ...}
#   models/model_vN.json     metrics + data info (the test score only in the v1 release)
#   models/LIVE              one line, e.g. "v3": the level/salary version the app serves
#   models/roles_vN.joblib   the CV role finder pipeline (roles.py); the newest one is served
#   models/roles_vN.json     its metrics (the test scores only in roles_v1)
# kind = "model" (level + salary) or "roles". Versions are never overwritten.
# Roll back level/salary: `echo v2 > models/LIVE` (or MODEL_VERSION=v2).

LIVE_FILE = MODELS_DIR / "LIVE"
KINDS = ("model", "roles")


def _paths(version, kind="model"):
    return MODELS_DIR / f"{kind}_{version}.joblib", MODELS_DIR / f"{kind}_{version}.json"


def versions(kind="model"):
    """The version numbers saved, oldest first, e.g. [0, 1, 2, 3]."""
    return sorted(int(p.stem.split("_v")[1]) for p in MODELS_DIR.glob(f"{kind}_v*.json"))


def next_version(kind="model"):
    numbers = versions(kind)
    return f"v{numbers[-1] + 1 if numbers else 0}"


def newest(kind="model"):
    if not versions(kind):
        raise FileNotFoundError(f"No {kind} file in models/. Run: python train.py"
                                + (" --roles" if kind == "roles" else ""))
    return f"v{versions(kind)[-1]}"


def live_version():
    """MODEL_VERSION env var > models/LIVE > the newest version."""
    if MODEL_VERSION:
        return MODEL_VERSION
    if LIVE_FILE.exists():
        return LIVE_FILE.read_text().strip()
    return newest()


def set_live(version):
    LIVE_FILE.write_text(version + "\n")


def exists(version, kind="model"):
    return any(p.exists() for p in _paths(version, kind))


def released(kind="model"):
    """File name of the version whose metrics hold the test score (= released), else None.
    The test set may be scored only once, so this guards train.py --final and retraining."""
    for path in MODELS_DIR.glob(f"{kind}_v*.json"):
        if json.loads(path.read_text()).get("test") is not None:
            return path.name
    return None


def save(version, obj, meta: dict, kind="model"):
    if exists(version, kind):
        raise FileExistsError(f"{kind}_{version} already exists: versions are never overwritten.")
    model_path, meta_path = _paths(version, kind)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(obj, model_path)
    name = version if kind == "model" else f"{kind}_{version}"     # e.g. "v3", "roles_v1"
    meta_path.write_text(json.dumps({"version": name, **meta}, indent=2, ensure_ascii=False))


def load(version, kind="model"):
    """(saved object, meta dict) of one version."""
    model_path, meta_path = _paths(version, kind)
    return joblib.load(model_path), json.loads(meta_path.read_text())


def sync_from_repo():
    """When models live outside the repo (on the Railway volume): copy model files from git that
    the volume does not have yet (e.g. a new v1 release), and serve the git LIVE version if it is
    newer than the one on the volume. Files already on the volume are never overwritten."""
    if MODELS_DIR.resolve() == REPO_MODELS_DIR.resolve():
        return
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for src in [p for kind in KINDS for p in REPO_MODELS_DIR.glob(f"{kind}_v*")]:
        if not (MODELS_DIR / src.name).exists():
            shutil.copy2(src, MODELS_DIR / src.name)
    repo_live = REPO_MODELS_DIR / "LIVE"
    if repo_live.exists():
        number = lambda v: int(v.strip().lstrip("v"))
        repo_v = repo_live.read_text().strip()
        if not LIVE_FILE.exists() or number(repo_v) > number(LIVE_FILE.read_text()):
            set_live(repo_v)
