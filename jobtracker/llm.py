"""Run the LLM extraction (Google Gemini, free tier) and store results in the `vacancies` table.

How it works
- Several posts go in ONE request (default 10): the free tier limits requests per day, not posts.
- Gemini returns a JSON list (structured output); each item carries the post id we sent, so
  answers are matched to posts by id, never by position. Every item is validated with Pydantic;
  bad items are skipped and retried on the next run.
- Only one post per duplicate group is extracted, and never twice (posts already in `vacancies`
  are skipped), so the script can be stopped and re-run any time.
- Rate limits: a pause between requests (rpm) and back-off on HTTP 429. When the daily quota is
  used up we stop cleanly; the next run continues where this one stopped.

Privacy: free-tier requests may be used by Google. We only send posts that were already scrubbed
of phone numbers, e-mails, @usernames, links and names.

The LLM is a DATA-CLEANING step only: it never makes the prediction users see.

Translation (`python extract.py --translate`): the same machinery translates every IT vacancy into
English (`translations` table); the models are trained on that English text. Offline only: the app
asks users for English text instead of calling Gemini.

Seeker roles (`python extract.py --seeker-roles`): maps the role each job seeker asks for to one of
our 12 roles (`seeker_roles` table): the CV-like test set of the role finder. Gemini sees only the
role and goal lines, never the skills line, because the skills are the model's input.
"""
import json
import time
from datetime import datetime
from dataclasses import dataclass
from typing import Callable, List, Literal, Optional

import httpx2 as httpx   # the HTTP library google-genai uses
from google import genai
from google.genai import errors, types
import re

from pydantic import BaseModel, Field, ValidationError

from jobtracker.clean import to_usd_month
from jobtracker.config import (EXTRACT_MODEL, FALLBACK_MODEL, PROMPT_VERSION, SEEKER_ROLE_VERSION,
                               TRANSLATE_VERSION)
from jobtracker.db import utc_now


# ==========================================================================================
# What Gemini must return, and the prompt (change -> bump PROMPT_VERSION)
# ==========================================================================================

Level = Literal["intern", "junior", "middle", "senior", "lead", "unknown"]
Currency = Literal["USD", "UZS", "RUB", "EUR"]
Period = Literal["month", "year", "hour"]


class Extraction(BaseModel):
    is_job_post: bool                 # an employer looking for a worker (not ads, courses, job seekers)
    is_it_job: bool                   # software, data, QA, DevOps, design of digital products, IT PM ...
    title: Optional[str]              # job title in English, short ("Python Developer")
    level: Level
    level_evidence: Literal["title", "experience", "none"]
    years_experience_min: Optional[float]
    salary_min: Optional[float]       # numbers exactly as stated, expanded ("1.5 mln" -> 1500000)
    salary_max: Optional[float]
    currency: Optional[Currency]
    salary_period: Optional[Period]
    skills: List[str]                 # normalised tech names ("Python", "PostgreSQL", "React")
    work_format: Literal["office", "remote", "hybrid", "unknown"]
    city: Optional[str]
    language: Literal["uz", "ru", "en", "mixed"]


class PostExtraction(Extraction):
    """One item of the list Gemini returns: the fields above plus the id of the post they
    belong to (several posts are sent in one request)."""
    post_id: int


SYSTEM_PROMPT = """You extract structured data from job posts published in Uzbek Telegram channels.
Posts are in Uzbek (Latin or Cyrillic), Russian or English and are often informal.
Return only the fields of the schema. Extract what the post states; never guess numbers.

is_job_post: true only when an employer is looking for someone to hire. False for ads, courses,
events, internships programs without a job, news, and people looking for work.
is_it_job: true for software development, data/ML, QA, DevOps/SRE, security, UI/UX for digital
products, IT project/product management, IT support/sysadmin. False for sales, accounting,
teaching (unless teaching programming), call centres, marketing without a tech role.

title: the role in short English, e.g. "Python Developer", "QA Engineer", "Data Analyst".

level (one fixed rule, apply in this order):
1. If the title or text names the level, use it: intern/стажер/amaliyotchi -> intern;
   junior -> junior; middle -> middle; senior -> senior; lead/team lead/head/CTO -> lead.
   Set level_evidence = "title".
2. Otherwise use the required experience: under 1 year or "no experience" -> junior;
   1 to under 3 years -> middle; 3 or more years -> senior. Set level_evidence = "experience".
3. Otherwise level = "unknown", level_evidence = "none".
years_experience_min: the minimum years of experience required, if stated. Use 0 when the post
says no experience is needed or targets students/fresh graduates. null when nothing is said.

salary:
- Copy amounts as numbers, expanding shorthand: "1.5 mln so'm" -> 1500000, "2k$" -> 2000,
  "5 000 000" -> 5000000.
- Range "X-Y" -> salary_min X, salary_max Y. "from X"/"от X"/"X dan" -> salary_min X only.
  "up to Y"/"до Y"/"Y gacha" -> salary_max Y only.
- currency: $/USD/dollar -> USD; so'm/сум/sum/UZS -> UZS; руб/RUB -> RUB; €/EUR -> EUR.
- salary_period: "month" unless the post says per year or per hour.
- "negotiable", "по договоренности", "kelishiladi", or no amount -> all salary fields null.
- Ignore amounts that are not the salary (prices, course fees, bonuses only).

skills: concrete technologies and tools, normalised names ("Postgres" -> "PostgreSQL",
"JS" -> "JavaScript", "DRF" -> "Django REST Framework"). No soft skills.
city: the city if stated (e.g. "Tashkent"), else null.
language: main language of the post; "mixed" if two languages carry the content."""


class PostTranslation(BaseModel):
    """One item of the translation answer: the post id we sent and the post in English."""
    post_id: int
    text_en: str = Field(description="The whole post translated into English. Never the original "
                                     "Russian or Uzbek text.")


TRANSLATE_PROMPT = """You translate job posts from Uzbek Telegram channels and hh.uz into English.
Posts are in Uzbek (Latin or Cyrillic), Russian, English or a mix of them.

- Translate the whole post faithfully into plain English. Do not summarise, shorten, add,
  explain or correct anything. Keep the line breaks.
- Keep technology and tool names as written (Python, 1C, PostgreSQL, Laravel, Figma).
- Keep every number exactly as written, including salary amounts and their currency
  ("5 000 000 so'm" stays "5 000 000 so'm", "от 2 лет" -> "from 2 years").
- Translate level and experience words literally ("опыт не требуется" -> "no experience required",
  "tajriba 3 yildan" -> "experience from 3 years", "старший" -> "senior").
- Keep placeholders such as [phone], [email], [link], [contact], [name] unchanged.
- The answer must be in English: never copy the Russian or Uzbek text. Only a post that is
  already fully in English is returned as it is."""


SeekerRoleName = Literal["1c", "backend", "business analyst", "data / ml", "devops / sysadmin",
                         "frontend", "fullstack", "mobile", "project / product manager", "qa",
                         "security", "support", "ui/ux design", "other", "none"]


class SeekerRole(BaseModel):
    """One item of the seeker-role answer."""
    post_id: int
    role: SeekerRoleName


SEEKER_ROLE_PROMPT = """You read short posts by job seekers in Uzbekistan (Uzbek, Russian or English).
Each post gives the job the person wants and their goal. Map the WANTED JOB to exactly one role:
1c (1C programmer), backend (server-side developer: Python, Java, PHP, Go, Node.js, .NET...),
business analyst (business / system analyst), data / ml (data analyst, data scientist, data engineer,
ML / AI engineer), devops / sysadmin (DevOps, system or network administrator, cloud), frontend,
fullstack, mobile (Android, iOS, Flutter, React Native), project / product manager, qa (tester),
security, support (technical support, helpdesk), ui/ux design.
- Use only what the post says about the wanted job or the person's profession.
  "dasturchi" = developer, "dizayner" = designer, "tizim administratori" = system administrator.
- A general "developer" or "programmer" with no hint of front/back/mobile -> backend.
- "other" = a real job outside this list (teacher, mentor, SMM, sales, video editor...).
- "none" = the post names no job at all (only "any job", "remote work", a student's wish to grow)."""

SEEKER_ROLE_CONFIG = types.GenerateContentConfig(
    system_instruction=SEEKER_ROLE_PROMPT, response_mime_type="application/json",
    response_schema=list[SeekerRole], temperature=0)


def pending_seekers(conn, limit: Optional[int] = None):
    """Seeker posts without a role yet. Only the role and goal lines are sent (not the skills)."""
    rows = conn.execute("""SELECT s.id, s.text FROM seeker_posts s
                           LEFT JOIN seeker_roles r ON r.seeker_id = s.id
                           WHERE r.seeker_id IS NULL ORDER BY s.posted_at"""
                        + (f" LIMIT {int(limit)}" if limit else "")).fetchall()
    return [{"id": r["id"], "text": "\n".join(r["text"].split("\n")[1:]) or "(no text)"} for r in rows]


def save_seeker_role(conn, ans: SeekerRole, model: str) -> bool:
    conn.execute("INSERT OR REPLACE INTO seeker_roles (seeker_id, role, llm_model, prompt_version,"
                 " labelled_at) VALUES (?,?,?,?,?)",
                 (ans.post_id, ans.role, model, SEEKER_ROLE_VERSION, utc_now()))
    return True


# ==========================================================================================
# Running a task (extraction or translation): batches, retries, resumable
# ==========================================================================================

POSTS_PER_REQUEST = 10
MAX_RETRIES = 4           # per request, on 429 / 5xx
TIMEOUT_MS = 120_000      # give up on a request after 2 minutes (e.g. after the laptop slept)
CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    response_mime_type="application/json",
    response_schema=list[PostExtraction],   # the SDK turns the Pydantic model into a JSON schema
    temperature=0,                           # same post -> same labels
)
TRANSLATE_CONFIG = types.GenerateContentConfig(
    system_instruction=TRANSLATE_PROMPT,
    response_mime_type="application/json",
    response_schema=list[PostTranslation],
    temperature=0,
)


class QuotaExhausted(Exception):
    """Still rate-limited after all retries: most likely the daily free quota is used up."""


class ServerBusy(Exception):
    """Gemini kept failing (overloaded / network); these posts are retried on the next run."""


def pending_posts(conn, limit: Optional[int] = None):
    """Group leaders that have not been extracted yet, oldest first."""
    sql = """SELECT r.id, r.text FROM raw_posts r
             LEFT JOIN vacancies v ON v.raw_id = r.id
             WHERE v.raw_id IS NULL AND (r.dup_group IS NULL OR r.dup_group = r.id)
             ORDER BY r.posted_at"""
    return conn.execute(sql + (f" LIMIT {int(limit)}" if limit else "")).fetchall()


def final_level(ex: Extraction) -> str:
    """The level label rule, applied in code so it is the same for every post:
    1. a level named in the post (found by the LLM) wins;
    2. otherwise the required years: <1 junior, 1 to <3 middle, 3+ senior;
    3. otherwise unknown (left out of level training)."""
    if ex.level_evidence == "title" and ex.level != "unknown":
        return ex.level
    years = ex.years_experience_min
    if years is None:
        return "unknown"
    return "junior" if years < 1 else "middle" if years < 3 else "senior"


def save(conn, ex: PostExtraction, model: str) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO vacancies
           (raw_id, is_job_post, is_it_job, title, level, salary_min, salary_max, currency,
            salary_period, salary_usd, skills, language, extracted_json, llm_model,
            prompt_version, extracted_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (ex.post_id, int(ex.is_job_post), int(ex.is_it_job), ex.title, final_level(ex),
         ex.salary_min, ex.salary_max, ex.currency, ex.salary_period,
         to_usd_month(ex.salary_min, ex.salary_max, ex.currency, ex.salary_period),
         json.dumps(ex.skills), ex.language, ex.model_dump_json(exclude={"post_id"}),
         model, PROMPT_VERSION, utc_now()),
    )


def pending_translations(conn, limit: Optional[int] = None):
    """Unique IT vacancies (train AND test) without an English translation yet, oldest first."""
    sql = """SELECT r.id, r.text FROM raw_posts r
             JOIN vacancies v ON v.raw_id = r.id
             LEFT JOIN translations t ON t.raw_id = r.id
             WHERE t.raw_id IS NULL AND v.is_job_post = 1 AND v.is_it_job = 1
               AND (r.dup_group IS NULL OR r.dup_group = r.id)
             ORDER BY r.posted_at"""
    return conn.execute(sql + (f" LIMIT {int(limit)}" if limit else "")).fetchall()


def looks_english(text: str) -> bool:
    """Check on Gemini's answer: at most 10% of the letters may be Cyrillic (the model sometimes
    copies the post instead of translating it). Uzbek Latin cannot be told apart this way, so
    those posts are also compared with the original (see save_translation)."""
    letters = re.findall(r"[^\W\d_]", text)
    cyrillic = sum("\u0400" <= ch <= "\u04FF" for ch in letters)
    return not letters or cyrillic / len(letters) <= 0.10


def save_translation(conn, tr: PostTranslation, model: str) -> None:
    """Store a translation, unless it is not English or just a copy of a non-English post
    (then nothing is saved and the post is tried again on the next run)."""
    original = conn.execute("SELECT v.language FROM vacancies v WHERE v.raw_id = ?",
                            (tr.post_id,)).fetchone()
    copied = conn.execute("SELECT 1 FROM raw_posts WHERE id = ? AND trim(text) = trim(?)",
                          (tr.post_id, tr.text_en)).fetchone()
    if not looks_english(tr.text_en) or (copied and original and original[0] != "en"):
        return False
    conn.execute(
        """INSERT OR REPLACE INTO translations (raw_id, text_en, llm_model, prompt_version, translated_at)
           VALUES (?,?,?,?,?)""",
        (tr.post_id, tr.text_en, model, TRANSLATE_VERSION, utc_now()),
    )


@dataclass
class Task:
    """What one batch request asks for and where the answers go."""
    instruction: str          # first line of the prompt, {n} = number of posts
    item: type                # Pydantic model of one answer (has post_id)
    config: types.GenerateContentConfig
    save: Callable            # save(conn, answer, model)


EXTRACT = Task("Extract the fields for each of the {n} posts below.", PostExtraction, CONFIG, save)
TRANSLATE = Task("Translate each of the {n} posts below into English.", PostTranslation,
                 TRANSLATE_CONFIG, save_translation)
SEEKER_ROLES = Task("Map the wanted job of each of the {n} job seekers below to one role.", SeekerRole,
                    SEEKER_ROLE_CONFIG, save_seeker_role)


def _call(client, model: str, rows, task: Task, retries: int = MAX_RETRIES) -> list:
    """One request with retries (longer waits each time). Returns the valid answers."""
    posts = "\n\n".join(f'<post id="{r["id"]}">\n{r["text"]}\n</post>' for r in rows)
    prompt = (task.instruction.format(n=len(rows)) +
              f" Return one item per post, with post_id equal to the post's id.\n\n{posts}")
    for attempt in range(retries + 1):
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=task.config)
            return _parse(response.text, {r["id"] for r in rows}, task.item)
        except httpx.TransportError as exc:          # timeout / lost connection
            if attempt == retries:
                raise ServerBusy(str(exc)) from exc
            wait, why = 30, type(exc).__name__
        except errors.APIError as exc:
            if exc.code != 429 and (exc.code or 0) < 500:
                raise
            if attempt == retries:
                raise (QuotaExhausted if exc.code == 429 else ServerBusy)(str(exc)) from exc
            wait, why = 30 * (attempt + 1), f"HTTP {exc.code}"
        print(f"  {model}: {why}, waiting {wait}s (attempt {attempt + 1}/{retries})")
        time.sleep(wait)


def _parse(text: Optional[str], wanted_ids: set, item=PostExtraction) -> list:
    """Valid items that answer a post we actually sent."""
    try:
        items = json.loads(text or "[]")
    except json.JSONDecodeError:
        return []
    found = {}
    for raw in items if isinstance(items, list) else []:
        try:
            ex = item.model_validate(raw)
        except ValidationError:
            continue
        if ex.post_id in wanted_ids:
            found[ex.post_id] = ex
    return list(found.values())


def _ask(client, model: str, rows, task: Task):
    """(answers, model used). If the main model stays overloaded, the fallback model answers
    (every row stores which model labelled it, so this stays traceable)."""
    try:
        return _call(client, model, rows, task, retries=1), model
    except ServerBusy:
        if not FALLBACK_MODEL or FALLBACK_MODEL == model:
            raise
        print(f"  {model} overloaded, using {FALLBACK_MODEL}")
        return _call(client, FALLBACK_MODEL, rows, task), FALLBACK_MODEL


def extract(conn, limit: Optional[int] = None, model: str = EXTRACT_MODEL,
            per_request: int = POSTS_PER_REQUEST, rpm: int = 10) -> dict:
    """Extract all pending posts (labels into `vacancies`)."""
    return run(conn, pending_posts(conn, limit), EXTRACT, model, per_request, rpm)


def translate(conn, limit: Optional[int] = None, model: str = EXTRACT_MODEL,
              per_request: int = POSTS_PER_REQUEST, rpm: int = 10) -> dict:
    """Translate all pending IT vacancies into English (into `translations`)."""
    return run(conn, pending_translations(conn, limit), TRANSLATE, model, per_request, rpm)


def seeker_roles(conn, limit: Optional[int] = None, model: str = EXTRACT_MODEL,
                 per_request: int = 25, rpm: int = 10) -> dict:
    """Map every pending job seeker's wanted role to our roles (into `seeker_roles`).
    The posts are short, so 25 go in one request."""
    return run(conn, pending_seekers(conn, limit), SEEKER_ROLES, model, per_request, rpm)


def run(conn, rows, task: Task, model: str, per_request: int, rpm: int) -> dict:
    """Send the rows in batches. Commits after every request, so progress is never lost."""
    client = genai.Client(http_options=types.HttpOptions(timeout=TIMEOUT_MS))  # GEMINI_API_KEY
    chunks = [rows[i:i + per_request] for i in range(0, len(rows), per_request)]
    stats = {"ok": 0, "failed": 0, "requests": 0}
    busy_in_a_row = 0

    for n, chunk in enumerate(chunks, 1):
        started = time.monotonic()
        try:
            found, used = _ask(client, model, chunk, task)
        except QuotaExhausted:
            print("Rate limit still hit after retries (daily free quota used up?). "
                  "Progress is saved: run the same command again later.")
            break
        except ServerBusy:
            stats["failed"] += len(chunk)
            busy_in_a_row += 1
            print(f"request {n}/{len(chunks)}: Gemini overloaded, skipped (retried on the next run)")
            if busy_in_a_row >= 5:
                print("Gemini overloaded 5 requests in a row: stopping. Run the same command later.")
                break
            continue
        busy_in_a_row = 0
        saved = sum(task.save(conn, answer, used) is not False for answer in found)  # False = rejected
        conn.commit()
        stats["requests"] += 1
        stats["ok"] += saved
        stats["failed"] += len(chunk) - saved
        print(f"{datetime.now():%H:%M:%S} request {n}/{len(chunks)}: {saved}/{len(chunk)} posts ok ({used})")
        time.sleep(max(0.0, 60 / rpm - (time.monotonic() - started)))
    return stats
