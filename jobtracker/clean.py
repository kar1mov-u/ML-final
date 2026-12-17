"""Text cleaning rules.

1. scrub_pii(text)     -> applied BEFORE anything is stored. Removes phone numbers, e-mails,
                          @usernames and links (handbook: never store personal data we don't need).
2. normalize(text)     -> lower-case, collapse spaces; used for duplicate detection.
3. strip_salary(text)  -> applied to the MODEL INPUT at training AND serving time, so the salary
                          model cannot read the answer from the text (leakage guard).
4. assign_dup_groups() -> reposts get one group id, so copies never sit on both sides of the split.
5. to_usd_month()      -> the one rule that turns a posted salary into USD per month (the label).
6. cyrillic_share()    -> share of Cyrillic letters: checks Gemini's translations (llm.py)
   is_english(text)    -> input check of the English-only app (the model is trained on English
                          translations, see experiment log rows 40-41).
"""
import gc
import hashlib
import re
from typing import Optional

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

# --- 1. personal data --------------------------------------------------------

# Uzbek phones: +998 90 123 45 67, 998901234567, (90) 123-45-67, 90 123 45 67
_PHONE = re.compile(
    r"(?:\+?998[\s\-()]*)?\(?\d{2}\)?[\s\-]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)"
)
# catch-all for malformed/truncated numbers that still start with +998 ("+998 99 491 28")
_PHONE_LOOSE = re.compile(r"\+\s?998[\d\s\-()]*\d")
# also catches "name@gmail. com" (space before/after the dot)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\s?\.\s?[\w-]+)+")
_URL = re.compile(r"(?:https?://|www\.|t\.me/)\S+", re.IGNORECASE)
_HANDLE = re.compile(r"(?<![\w.])@[A-Za-z][\w]{3,}")
# Contact-person names: "Mas'ul: Azizbek", "Контактное лицо: Анна", "HR: Dilnoza"
# (the name may be on the same line or the next one).
_NAME_LINE = re.compile(
    r"(?im)^(\W*(?:mas['ʻ’`]?ul|xodim|aloqa uchun|контактное лицо|контакт|contact person|hr manager|hr)\s*:)[ \t]*\n?[ \t]*[^\n]+"
)

# Self-introductions typed into the app: "my name is Ali", "меня зовут Анна", "mening ismim Ali"
_SELF_NAME = re.compile(r"(?i)\b(my name is|меня зовут|mening ismim|ismim)\s+[\w'’-]+")


def scrub_pii(text: str) -> str:
    """Replace contacts with placeholders. Order matters: e-mails before @handles."""
    text = _NAME_LINE.sub(r"\1 [name]", text)
    text = _SELF_NAME.sub(r"\1 [name]", text)
    text = _EMAIL.sub("[email]", text)
    text = _URL.sub("[link]", text)
    text = _HANDLE.sub("[contact]", text)
    text = _PHONE.sub("[phone]", text)
    text = _PHONE_LOOSE.sub("[phone]", text)
    return text


# --- 2. normalisation for duplicate detection --------------------------------

def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"#\w+", " ", text)          # hashtags differ between channels
    text = re.sub(r"[^\w\s]", " ", text)       # punctuation / emoji
    return re.sub(r"\s+", " ", text).strip()


def text_hash(text: str) -> str:
    return hashlib.sha1(normalize(text).encode("utf-8")).hexdigest()


# --- 3. salary stripping (leakage guard) -------------------------------------

# Currency words, matched as WHOLE words only (an earlier version without word boundaries also cut
# normal words: "Ruby" -> "y", "programming" -> "program", "work" -> "wor", "разработчик" -> "разработчи").
# "k" / "к" ("2k") count only right after a number, see _NUM_WITH_MULT.
_CURRENCY_WORDS = (
    r"usd|у\.?е|долл\w*|dollar\w*|eur|euros?|евро|"
    r"uzs|сум|сума|сумов|сумах|сўм\w*|so['ʻ’‘`]?m(?:dan|gacha|ga|lik)?|soums?|sum|"
    r"руб\w*|rub|rubl\w*|млн|mln|million\w*|миллион\w*|тыс\w*|thousand\w*|ming"
)
# a number followed by a multiplier ("1.5 mln", "2k", "500 тыс")
_NUM_WITH_MULT = re.compile(r"\d+(?:[.,]\d+)?\s*(?:k|к|млн|mln|тыс\.?|thousand\w*|ming|million\w*|миллион\w*)\b",
                            re.IGNORECASE)
# any number with 3+ digits, allowing thousand separators: 800, 1500, 1 500 000, 1,500.00
_BIG_NUM = re.compile(r"\d{1,3}(?:[  .,]\d{3})+(?:[.,]\d+)?|\d{3,}(?:[.,]\d+)?")
# currency symbols anywhere, currency words only as whole words
_CURRENCY_RE = re.compile(rf"[$€₽]|(?<!\w)(?:{_CURRENCY_WORDS})(?!\w)\.?", re.IGNORECASE)


def strip_salary(text: str) -> str:
    """Remove salary amounts and currency words. Small numbers (e.g. '3 years') are kept,
    because years of experience are a legitimate signal for level."""
    text = _NUM_WITH_MULT.sub(" ", text)
    text = _BIG_NUM.sub(" ", text)
    text = _CURRENCY_RE.sub(" ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


# --- 4. duplicate groups ------------------------------------------------------------------
# Duplicate detection. The same vacancy is often reposted (same channel weeks later,
# or another channel). Copies must stay on the same side of the train/test split, and we
# must not pay the LLM twice for them.
#
# Every post gets dup_group = id of the first (oldest) post of its group:
# 1. exact duplicates   -> same normalised-text hash
# 2. near duplicates    -> TF-IDF cosine similarity >= THRESHOLD with an earlier post

# 0.90 = almost the same text (a repost with a changed date or emoji); lower would also
# merge different vacancies from one company that share a template
THRESHOLD = 0.90
CHUNK = 200          # posts compared per step (keeps memory low on the server)


def assign_dup_groups(conn, threshold: float = THRESHOLD) -> pd.Series:
    """Recompute dup_group for all posts (cheap at our scale: a few thousand rows)."""
    df = pd.read_sql("SELECT id, text, text_hash, posted_at FROM raw_posts ORDER BY posted_at, id", conn)
    if df.empty:
        return pd.Series(dtype=int)

    group = {}
    # 1. exact: the earliest post with the same hash is the group leader
    first_by_hash = df.groupby("text_hash")["id"].transform("first")
    df["group"] = first_by_hash

    # 2. near duplicates among the remaining leaders
    leaders = df[df["id"] == df["group"]].reset_index(drop=True)
    if len(leaders) > 1:
        # fit_transform without keeping the vectorizer: its word table (~400k word pairs,
        # ~250 MB) is freed right away; only the sparse matrix X is needed
        X = TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2),
                            min_df=1).fit_transform(leaders["text"])
        gc.collect()
        # TF-IDF rows have length 1, so cosine similarity = plain dot product X @ X.T.
        # Done CHUNK rows at a time: the full post x post matrix would need ~1 GB of RAM.
        XT = X.T.tocsc()
        leader_of = {}
        for start in range(0, len(leaders), CHUNK):
            block = (X[start:start + CHUNK] @ XT).tocsr()
            for k in range(block.shape[0]):
                i = start + k
                row = block.getrow(k)
                # earlier leaders (lower index = earlier, rows are sorted by time) that are similar
                earlier = [j for j, s in zip(row.indices, row.data) if j < i and s >= threshold]
                if earlier:
                    root = leader_of.get(min(earlier), leaders.at[min(earlier), "id"])
                    leader_of[i] = root
        for i, root in leader_of.items():
            group[leaders.at[i, "id"]] = root
        df["group"] = df["group"].map(lambda g: group.get(g, g))

    conn.executemany("UPDATE raw_posts SET dup_group = ? WHERE id = ?",
                     list(zip(df["group"].astype(int), df["id"].astype(int))))
    conn.commit()
    return df.set_index("id")["group"]


# --- 5. salary -> USD per month -----------------------------------------------------------
# One documented rule for turning a posted salary into the regression target: USD per month.
#
# Rules (write these into the report, section 2 "Data"):
# - Range "X - Y"       -> midpoint (X + Y) / 2
# - "from X" (только от) -> X            (the lower bound is the only number we have)
# - "up to Y"           -> Y
# - Currency            -> fixed rates below (one rate for the whole project, so labels don't drift)
# - Period              -> year / 12, hour * 168 (21 working days x 8 h)
# - Sanity range        -> anything outside 100..20 000 USD/month is treated as an error -> None

# Fixed conversion rates (units of currency per 1 USD). Set once; change only with a new
# PROMPT/label version and a note in the experiment log.
RATES_PER_USD = {
    "USD": 1.0,
    "UZS": 12_500.0,
    "RUB": 90.0,
    "EUR": 0.92,
}
HOURS_PER_MONTH = 168
MIN_USD, MAX_USD = 100, 20_000


def to_usd_month(salary_min: Optional[float], salary_max: Optional[float],
                 currency: Optional[str], period: Optional[str] = "month") -> Optional[float]:
    """Return monthly salary in USD, or None when the post gives no usable salary."""
    if salary_min is None and salary_max is None:
        return None
    rate = RATES_PER_USD.get((currency or "").upper())
    if rate is None:
        return None

    if salary_min is not None and salary_max is not None:
        value = (salary_min + salary_max) / 2
    else:
        value = salary_min if salary_min is not None else salary_max

    value = value / rate
    period = (period or "month").lower()
    if period == "year":
        value /= 12
    elif period == "hour":
        value *= HOURS_PER_MONTH

    if not MIN_USD <= value <= MAX_USD:
        return None
    return round(value, 2)


# --- 6. English checks ---------------------------------------------------------------------

def cyrillic_share(text: str) -> float:
    """Share of the letters that are Cyrillic (Russian, Uzbek Cyrillic); 0 when there are none."""
    letters = re.findall(r"[^\W\d_]", text)
    return sum("\u0400" <= ch <= "\u04FF" for ch in letters) / len(letters) if letters else 0.0


def is_english(text: str) -> bool:
    """Simple rule: at most 10% of the letters are Cyrillic (Russian, Uzbek Cyrillic) AND at least
    10% of the words are common English words ("the", "and", "with", "we", ...; Uzbek Latin has
    almost none). Measured on our posts: rejects 0.8% of the English translations and accepts
    0.2% of the Uzbek originals."""
    words = re.findall(r"[^\W\d_]+", text.lower())
    if not words or cyrillic_share(text) > 0.10:
        return False
    return sum(w in ENGLISH_STOP_WORDS for w in words) / len(words) >= 0.10
