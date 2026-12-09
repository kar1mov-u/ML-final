"""CV role finder: which IT roles fit the skills in a CV?

    CV text -> SkillFinder (skills from our skill list) -> TF-IDF over skills -> classifier
            -> top 3 roles with probabilities, plus the skills employers ask for that the CV lacks

1. role_from_title()   the role LABEL of a vacancy, from its job title (one documented rule)
2. skill_vocabulary()  the skill list: skills Gemini found in at least 3 train vacancies
3. SkillFinder         finds those skills in any text (CV or vacancy); the same step at training
                       and serving, so the model always sees the same kind of input
4. SkillVoteRole       smart baseline: each skill votes for the roles it appears with
5. role_candidates()   dummy, smart baseline, Naive Bayes, Logistic Regression, kNN
6. registry            models/roles_vN.joblib + .json (the newest version is served)

No LLM at serving time. The CV text is never stored: the log keeps only the skills found.
"""
import json
import re
from collections import Counter

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from jobtracker.config import MODELS_DIR

# --- 1. role labels ------------------------------------------------------------------------

# First match wins, so the order matters (a "QA automation engineer" is QA, not backend).
# Titles are Gemini's short English job titles ("Python Developer"). Seekers' roles are mapped
# to the same names by Gemini (llm.py, SEEKER_ROLE task).
ROLE_RULES = [
    ("teaching", r"mentor|teacher|instructor|tutor|o.qituvchi|преподав|teaching"),
    ("1c", r"\b1[cс]\b"),
    ("qa", r"\bqa\b|test|tester"),
    ("ui/ux design", r"design|ui/ux|ux/ui|\bux\b|\bui\b"),
    ("business analyst", r"business analy|system analy|systems analy"),
    ("data / ml", r"data|machine learning|\bml\b|\bai\b|analyst|scien|\bbi\b|\bllm\b"),
    ("devops / sysadmin", r"devops|\bsre\b|system admin|sysadmin|network|administrator|infrastructure|cloud"),
    ("security", r"secur|pentest|\bsoc\b"),
    ("project / product manager", r"manager|product owner|scrum|team lead|head of"),
    ("mobile", r"flutter|android|\bios\b|swift|kotlin|mobile|react native"),
    ("fullstack", r"full[ -]?stack"),
    ("frontend", r"front|react\b|vue|angular|next\.?js|wordpress|web designer|layout"),
    ("backend", r"back|python|java\b|php|golang|\bgo\b|node|\.net|c#|laravel|django|ruby|rust|"
                r"c\+\+|developer|programmer|software engineer"),
    ("support", r"support|helpdesk|help desk|technician|operator"),
]
ROLES = sorted({name for name, _ in ROLE_RULES} - {"teaching"})   # the 12 roles we suggest


def role_from_title(title):
    """The role label of a job title, or None (left out of training): teaching jobs, and titles
    that fit no rule ("IT specialist", "CTO")."""
    t = (title or "").lower()
    for name, pattern in ROLE_RULES:
        if re.search(pattern, t):
            return None if name == "teaching" else name
    return None


def role_rows(df):
    """Vacancies (from data.load_vacancies) with a role label; others are left out."""
    df = df.assign(role=df["title"].map(role_from_title))
    return df.dropna(subset=["role"])


def load_seekers(conn):
    """Job seekers with a mapped role (the CV-like test set): `text` = their skills line only
    (the role line would give the answer away), `role` = the role they ask for."""
    import pandas as pd
    df = pd.read_sql("""SELECT s.id, s.posted_at, s.text AS post, r.role FROM seeker_posts s
                        JOIN seeker_roles r ON r.seeker_id = s.id""", conn)
    df = df[df["role"].isin(ROLES)]
    return df.assign(text=df["post"].str.split("\n").str[0]).drop(columns="post")


# --- 2./3. skills ----------------------------------------------------------------------------

# skills that are also ordinary words or single letters: they would be "found" in any text
NOT_SKILLS = {"go", "c", "r", "rest", "english", "russian", "uzbek", "communication", "teamwork",
              "responsibility", "office", "internet", "web", "it", "mobile", "design", "testing",
              "management", "analytics", "sales", "marketing", "support", "security", "networks"}


def skill_vocabulary(skill_lists, min_posts=3):
    """Skills (lower-case) found by Gemini in at least `min_posts` vacancies, most common first."""
    counts = Counter(s.strip().lower() for skills in skill_lists for s in set(skills))
    return [s for s, n in counts.most_common()
            if n >= min_posts and len(s) > 1 and s not in NOT_SKILLS]


def split_skills(text):
    """The tokenizer of the TF-IDF step: SkillFinder joins the skills with '|'."""
    return [s for s in text.split("|") if s]


class SkillFinder(BaseEstimator, TransformerMixin):
    """Text -> "python|django|docker": the skills of our list that appear in the text as whole
    words (case ignored). Longer skills are tried first, so "react native" is not read as "react"."""

    def __init__(self, vocabulary=()):
        self.vocabulary = vocabulary

    def fit(self, X, y=None):
        return self

    def _pattern(self):
        if not hasattr(self, "pattern_"):
            words = sorted(self.vocabulary, key=len, reverse=True)
            self.pattern_ = re.compile(r"(?<![\w.#+])(" + "|".join(map(re.escape, words)) +
                                       r")(?![\w#+])", re.IGNORECASE)
        return self.pattern_

    def find(self, text):
        """The skills in one text, each once, in order of appearance."""
        return list(dict.fromkeys(m.lower() for m in self._pattern().findall(str(text))))

    def transform(self, X):
        return ["|".join(self.find(t)) for t in X]


# --- 4. smart baseline ---------------------------------------------------------------------

class SkillVoteRole(BaseEstimator, ClassifierMixin):
    """Each skill found votes with the roles it appeared with in training (its role shares);
    the votes are averaged. No skill found -> the role shares of all training vacancies."""

    def fit(self, X, y):
        self.classes_ = np.array(sorted(set(y)))
        index = {c: i for i, c in enumerate(self.classes_)}
        prior = np.zeros(len(self.classes_))
        per_skill = {}
        for skills, role in zip(X, y):
            prior[index[role]] += 1
            for s in split_skills(skills):
                per_skill.setdefault(s, np.zeros(len(self.classes_)))[index[role]] += 1
        self.prior_ = prior / prior.sum()
        self.skill_shares_ = {s: v / v.sum() for s, v in per_skill.items()}
        return self

    def predict_proba(self, X):
        rows = []
        for skills in X:
            votes = [self.skill_shares_[s] for s in split_skills(skills) if s in self.skill_shares_]
            rows.append(np.mean(votes, axis=0) if votes else self.prior_)
        return np.array(rows)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# --- 5. candidates ---------------------------------------------------------------------------

def skill_tfidf():
    """One feature per skill (weighted by how rare it is), not per word."""
    return TfidfVectorizer(tokenizer=split_skills, token_pattern=None, lowercase=False,
                           sublinear_tf=True)


def role_candidates(vocabulary):
    def make(model, features=True):
        steps = [("skills", SkillFinder(vocabulary))]
        if features:
            steps.append(("features", skill_tfidf()))
        return Pipeline(steps + [("model", model)])
    return {
        "dummy_most_frequent": make(DummyClassifier(strategy="prior")),
        "smart_skill_vote": make(SkillVoteRole(), features=False),
        "naive_bayes": make(MultinomialNB(alpha=0.1)),
        "logistic_regression": make(LogisticRegression(C=3, max_iter=5000, class_weight="balanced")),   # C by CV, log row 48
        "knn": make(KNeighborsClassifier(n_neighbors=25, metric="cosine", weights="distance")),
    }


def top_roles(pipe, texts, n=3):
    """[[(role, probability), ...] per text], best first."""
    proba = pipe.predict_proba(texts)
    classes = pipe.classes_
    return [[(str(classes[i]), float(p[i])) for i in np.argsort(p)[::-1][:n]] for p in proba]


def top3_accuracy(pipe, texts, roles):
    """Share of texts whose true role is among the 3 roles we show."""
    best = top_roles(pipe, texts)
    return float(np.mean([r in [role for role, _ in top] for r, top in zip(roles, best)]))


# --- 6. registry: models/roles_vN.joblib + .json ---------------------------------------------

def _role_paths(version):
    return MODELS_DIR / f"roles_{version}.joblib", MODELS_DIR / f"roles_{version}.json"


def role_versions():
    return sorted(int(p.stem.split("_v")[1]) for p in MODELS_DIR.glob("roles_v*.json"))


def next_role_version():
    numbers = role_versions()
    return f"v{numbers[-1] + 1 if numbers else 1}"


def save_roles(version, pipe, meta):
    model_path, meta_path = _role_paths(version)
    if model_path.exists() or meta_path.exists():
        raise FileExistsError(f"roles_{version} already exists: versions are never overwritten.")
    joblib.dump(pipe, model_path)
    meta_path.write_text(json.dumps({"version": f"roles_{version}", **meta}, indent=2, ensure_ascii=False))


def load_roles(version=None):
    """(pipeline, meta) of a version, by default the newest one."""
    if version is None:
        if not role_versions():
            raise FileNotFoundError("No role model. Run: python train.py --roles")
        version = f"v{role_versions()[-1]}"
    model_path, meta_path = _role_paths(version)
    return joblib.load(model_path), json.loads(meta_path.read_text())
