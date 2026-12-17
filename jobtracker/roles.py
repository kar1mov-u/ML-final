"""CV role finder: which IT roles fit the skills in a CV?

    CV text -> SkillFinder (skills from our skill list) -> TF-IDF over skills -> classifier
            -> top 3 roles with probabilities, plus the skills employers ask for that the CV lacks

1. role_from_title()   the role LABEL of a vacancy, from its job title (one documented rule)
2. skill_vocabulary()  the skill list: skills Gemini found in at least 3 train vacancies
3. SkillFinder         finds those skills in any text (CV or vacancy); the same step at training
                       and serving, so the model always sees the same kind of input
4. SkillVoteRole       smart baseline: each skill votes for the roles it appears with
5. role_candidates()   dummy, smart baseline, Naive Bayes, Logistic Regression, kNN
Saved as models/roles_vN.joblib + .json through the registry in models.py (kind="roles").

No LLM at serving time. The CV text is never stored: the log keeps only the skills found.
"""
import re
from collections import Counter

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline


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
    # min_posts=3: a skill in only 1-2 posts is usually a typo or a one-off; the model can't
    # learn a role from it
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
    return TfidfVectorizer(
        # split on '|' (how SkillFinder joins skills), so "machine learning" stays one feature
        tokenizer=split_skills,
        # off, because the tokenizer above does the splitting
        token_pattern=None,
        # SkillFinder already returns lower-case skills
        lowercase=False,
        # a skill named 5 times is not 5x more important
        sublinear_tf=True)


def role_candidates(vocabulary):
    def make(model, features=True):
        steps = [("skills", SkillFinder(vocabulary))]
        if features:
            steps.append(("features", skill_tfidf()))
        return Pipeline(steps + [("model", model)])
    return {
        # "prior": always the most common roles, with probabilities = their share of posts,
        # so the dummy can also give a top 3
        "dummy_most_frequent": make(DummyClassifier(strategy="prior")),
        "smart_skill_vote": make(SkillVoteRole(), features=False),
        # alpha = smoothing for skills never seen with a role; 0.1 is best by CV (log row 48)
        "naive_bayes": make(MultinomialNB(alpha=0.1)),
        "logistic_regression": make(LogisticRegression(
            # C=3 best top-3 accuracy by CV (log row 48). Smaller than level's C=30: a short
            # skill list has fewer features, so a stronger penalty is enough
            C=3,
            # more steps for the solver: 12 roles x every skill
            max_iter=5000,
            # rare roles (e.g. security) count as much as backend while learning
            class_weight="balanced")),
        "knn": make(KNeighborsClassifier(
            # vote of the 25 most similar vacancies; best by CV (log row 48)
            n_neighbors=25,
            # compare which skills are listed, not how many
            metric="cosine",
            # closer vacancies get a bigger vote
            weights="distance")),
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
