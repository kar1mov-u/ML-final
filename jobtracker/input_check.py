"""Learned input check: is the pasted text a vacancy, and an IT vacancy? Is it like our data?

Replaces hand-written word lists. Three parts, all learned from our labelled posts:
1. vacancy model  : logistic regression on TF-IDF, trained on job posts vs not-job posts
                    (ads, meetups, channel promos, surveys), labels from the extraction step
2. IT model       : the same, trained on IT vacancies vs non-IT vacancies (sales, accounting ...)
3. word overlap   : share of the input's words that occur in real vacancies; very low means
                    "unlike anything we trained on" (handbook: inputs unlike the training data)
The cut-offs are chosen on cross-validation (scripts/train_input_check.py) and stored with the
model. Vacancy check, two steps: below "vacancy_reject" (99.9% of real vacancies are above it) the
text is refused; between that and "vacancy" (99% above) the estimate is shown with a warning.
Refusing a real vacancy is the costly mistake (the user gets nothing), so refusing needs a very
low score.
"""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from jobtracker.models import make

WORDS = re.compile(r"\w+")


def text_model():
    """clean (salary removed, lower-case) -> TF-IDF words + word pairs -> logistic regression."""
    return make(LogisticRegression(max_iter=3000, class_weight="balanced"),
                TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                token_pattern=r"(?u)\b\w+\b"))


def word_overlap(text, vocabulary):
    """Share of the text's words that appear in real vacancies (0..1)."""
    words = WORDS.findall(text.lower())
    return sum(w in vocabulary for w in words) / len(words) if words else 0.0


class InputCheck:
    """The three learned checks with their cut-offs (built by scripts/train_input_check.py)."""

    def __init__(self, vacancy_model, it_model, vocabulary, cutoffs, version):
        self.vacancy_model, self.it_model = vacancy_model, it_model
        self.vocabulary, self.cutoffs, self.version = vocabulary, cutoffs, version

    def scores(self, text):
        return {
            "vacancy": float(self.vacancy_model.predict_proba([text])[0][1]),
            "it": float(self.it_model.predict_proba([text])[0][1]),
            "overlap": word_overlap(text, self.vocabulary),
        }

    def check(self, text):
        """(error, warning, scores). error = do not predict; warning = predict but tell the user."""
        s = self.scores(text)
        if s["overlap"] < self.cutoffs["overlap"]:
            return ("This text is not like the job vacancies the model learned from. Paste a job "
                    "post from an employer: role, requirements, experience.", None, s)
        if s["vacancy"] < self.cutoffs["vacancy_reject"]:
            return ("This does not look like a job vacancy (it may be a message from someone "
                    "looking for work, an ad or an announcement). Paste a job post from an "
                    "employer: role, requirements, experience.", None, s)
        if s["vacancy"] < self.cutoffs["vacancy"]:
            return (None, "This may not be a job vacancy, or it is missing details (level, "
                          "experience, requirements), so the estimate may be off.", s)
        if s["it"] < self.cutoffs["it"]:
            return (None, "This looks like a non-IT job. The model was trained on IT jobs, so the "
                          "estimate may be far off.", s)
        return None, None, s
