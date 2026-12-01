"""Collect IT vacancies from hh.uz (instructor-approved source; hh's written permission for the
search pages: docs/hh_permission.md).

Where the vacancy ids come from
- search_ids():  hh's vacancy search for the 21 IT professional roles in Uzbekistan. This is the
                 ONLY query-string URL we request (robots.txt disallows '*?*' for crawlers in
                 general; hh allowed it for this project). For logged-out visitors hh shows only
                 ACTIVE vacancies (archived=true and date filters are ignored, tested 2026-11-22).
- wayback_ids(): past vacancy ids from the Internet Archive's public index. Archived vacancies
                 stay viewable at /vacancy/<id>.

How we fetch (Client)
- one request at a time, a delay between requests, honest User-Agent, robots.txt checked
- 403 / 429 / captcha / repeated slow answers -> Blocked: the run stops, we never work around it
  (a 403 "restricted vacancy" page is not a block: it is skipped like a 404)
- incremental: ids already stored (raw_posts) or rejected as non-IT (hh_skipped) are skipped

What we store
- raw_posts (via db.insert_post, which removes personal data): source='hh', msg_id=<vacancy id>
- hh_meta: hh's structured fields (salary, experience, skills), used to check the LLM's labels

Page parsing (no network): parse_vacancy() reads the schema.org JobPosting JSON-LD block first,
then hh's data-qa attributes as a fallback.
"""
import html
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Iterator, Optional
from urllib import robotparser

import requests
from bs4 import BeautifulSoup

from jobtracker.db import insert_post, utc_now


# ==========================================================================================
# Parsing one vacancy page (no network, easy to test)
# ==========================================================================================

# The search lists all vacancies of a role; we keep a page only when its title or key skills look
# like IT. Loose on purpose: the LLM's is_it_job flag makes the final decision.
IT_PATTERN = re.compile(
    r"develop|разработ|программист|dasturchi|engineer|инженер-программист|software|"
    r"devops|\bsre\b|\bqa\b|тестировщ|tester|analyst|аналитик|\bdata\b|\bml\b|"
    r"machine learning|\bai\b|python|java|kotlin|swift|golang|\bgo\b|php|laravel|\.net|c#|c\+\+|"
    r"node|react|vue|angular|frontend|front-end|backend|back-end|full.?stack|фронтенд|бэкенд|"
    r"\b1c\b|\b1с\b|android|\bios\b|flutter|mobile|web|веб|верстальщик|\bui\b|\bux\b|"
    r"системн\w* администратор|sysadmin|system administrator|network|сетев|security|"
    r"безопасност|архитектор|architect|\bdba\b|database|sql|bitrix|битрикс|\bit\b|айти|"
    r"product manager|project manager|scrum|team ?lead|тимлид|cto|техническ\w* директор|"
    r"help ?desk|техподдерж|technical support|computer vision|nlp|unity|game|"
    r"jira|confluence|\bsap\b|dynamics 365|системн\w* инженер|system engineer|tizim administrator|"
    r"менеджер продукта|продакт|\bmdm\b|anti-?fraud",
    re.IGNORECASE,
)


@dataclass
class Vacancy:
    title: str
    description: str
    salary: dict                      # from / to / currency / period / text / gross
    experience: Optional[str] = None
    skills: list = field(default_factory=list)
    posted_at: Optional[str] = None   # ISO, as on the page

    def looks_it(self) -> bool:
        return bool(IT_PATTERN.search(self.title) or IT_PATTERN.search(" ".join(self.skills)))

    def post_text(self) -> str:
        """One text shaped like a Telegram vacancy post (what users paste into the app), so the
        same extraction, label rule, dedupe and leakage guard work for both sources."""
        lines = [self.title]
        if self.experience:
            lines.append(f"Опыт работы: {self.experience}")
        if self.salary["text"]:
            lines.append(f"Зарплата: {self.salary['text']}")   # removed from model input by strip_salary
        if self.skills:
            lines.append("Навыки: " + ", ".join(self.skills))
        return "\n".join(lines + ["", self.description]).strip()


# --- salary line -----------------------------------------------------------------------------
# e.g. "от 3 000 000 до 10 000 000 so'm за месяц до вычета налогов", "от 300 до 400 $ на руки",
# "до 1 500 $", "2 000 $" (Uzbek pages: "dan" / "gacha").
_CURRENCIES = [("USD", r"\$|usd|долл"), ("UZS", r"so['ʻ’‘`]?m|сум|сўм|uzs"),
               ("RUB", r"₽|руб|rub"), ("EUR", r"€|eur|евро")]
_NUM = r"(\d[\d\s]*\d|\d)"


def _first_number(text, *patterns):
    for pattern in patterns:
        m = re.search(pattern, text)
        if m:
            return float(re.sub(r"\s", "", m.group(1)))
    return None


def parse_salary_text(text: str) -> dict:
    """from / to / currency / period from hh's salary line (None where it does not say)."""
    low = (text or "").lower().replace("\xa0", " ")
    lo = _first_number(low, r"(?:от|from)\s*" + _NUM, _NUM + r"\s*dan\b")
    hi = _first_number(low, r"(?:до|to|up to)\s*" + _NUM, _NUM + r"\s*gacha")
    if lo is None and hi is None:                       # a single number: "2 000 $"
        lo = _first_number(low, _NUM)
    currency = next((code for code, pat in _CURRENCIES if re.search(pat, low)), None)
    period = ("hour" if re.search(r"за час|soat", low) else "year" if re.search(r"за год|yil", low)
              else "month" if (lo or hi) else None)
    return {"from": lo, "to": hi, "currency": currency, "period": period}


def _is_gross(text: str) -> Optional[bool]:
    low = text.lower()
    if "на руки" in low or "after tax" in low:
        return False
    return ("до вычета" in low or "before tax" in low or ("soliq" in low and "oldin" in low)) or None


# --- page parts ------------------------------------------------------------------------------

def _html_to_text(node) -> str:
    """Description HTML -> plain text with line breaks for paragraphs and list items."""
    if isinstance(node, str):
        node = BeautifulSoup(node, "html.parser")
    for br in node.find_all("br"):
        br.replace_with("\n")
    for tag in node.find_all(["p", "li", "div", "h1", "h2", "h3", "h4"]):
        tag.insert_before("\n")
        if tag.name == "li":
            tag.insert(0, "- ")
    text = re.sub(r"[ \t\xa0]+", " ", node.get_text(""))
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def _json_ld_job(soup) -> dict:
    """The schema.org JobPosting block, if the page has one."""
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(tag.string or "")
        except json.JSONDecodeError:
            continue
        for item in data if isinstance(data, list) else [data]:
            if isinstance(item, dict) and item.get("@type") == "JobPosting":
                return item
    return {}


def _number(x) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _salary(ld: dict, line: Optional[str]) -> dict:
    """JSON-LD baseSalary first ({currency, value: {minValue, maxValue, unitText}}),
    else the numbers in the visible salary line."""
    sal = {"from": None, "to": None, "currency": None, "period": None, "text": line,
           "gross": _is_gross(line) if line else None}
    base = ld.get("baseSalary")
    if isinstance(base, dict) and base:
        value = base.get("value") or {}
        sal.update({"from": _number(value.get("minValue")) or _number(value.get("value")),
                    "to": _number(value.get("maxValue")), "currency": base.get("currency"),
                    "period": (value.get("unitText") or "").lower() or None})
    if line and sal["from"] is None and sal["to"] is None:
        sal.update(parse_salary_text(line))
    return sal


def _experience(soup, ld: dict) -> Optional[str]:
    node = soup.select_one('[data-qa="vacancy-experience"]')
    if node:
        return node.get_text(" ", strip=True)
    er = ld.get("experienceRequirements")
    if not er:
        return None
    months = er.get("monthsOfExperience") if isinstance(er, dict) else None
    return f"{int(months) // 12}+ years" if months else str(er)


def parse_vacancy(page: str) -> Vacancy:
    soup = BeautifulSoup(page, "html.parser")
    ld = _json_ld_job(soup)
    qa = lambda name: soup.select_one(f'[data-qa="{name}"]')

    title = html.unescape(ld.get("title") or "").strip()          # JSON-LD keeps &#x27; etc.
    if not title and qa("vacancy-title"):
        title = qa("vacancy-title").get_text(" ", strip=True)
    description = _html_to_text(ld["description"]) if ld.get("description") else ""
    if not description and qa("vacancy-description"):
        description = _html_to_text(qa("vacancy-description"))
    line = qa("vacancy-salary").get_text(" ", strip=True).replace("\xa0", " ") if qa("vacancy-salary") else None
    skills = [s.get_text(" ", strip=True) for s in soup.select('[data-qa="skills-element"]')]
    if not skills and ld.get("skills"):
        skills = [s.strip() for s in re.split(r",|\n", str(ld["skills"])) if s.strip()]

    return Vacancy(title=title, description=description, salary=_salary(ld, line),
                   experience=_experience(soup, ld), skills=skills, posted_at=ld.get("datePosted"))


def to_utc(iso: Optional[str]) -> Optional[str]:
    try:
        dt = datetime.fromisoformat((iso or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.replace(tzinfo=dt.tzinfo or timezone.utc).astimezone(timezone.utc).isoformat(timespec="seconds")


# ==========================================================================================
# Collecting: which ids, polite fetching, storing
# ==========================================================================================

SITE = "https://hh.uz"
USER_AGENT = "jobtracker-student-ml-project/0.1 (university course project, polite crawler)"
HEADERS = {"User-Agent": USER_AGENT, "Accept-Language": "ru,uz;q=0.8,en;q=0.5"}
DELAY_SECONDS = 3.0
RESTRICTED_MARK = "недоступна эта вакансия"   # text of hh's "restricted vacancy" page (HTTP 403)
SLOW_SECONDS = 10                             # 3 answers slower than this in a row = soft block
SOURCE, CHANNEL = "hh", "hh.uz"

SEARCH_URL = f"{SITE}/search/vacancy?"
AREA_UZBEKISTAN = 97
# hh professional roles in "Информационные технологии" (api.hh.ru/professional_roles),
# without the design/art roles (12, 25, 34) and methodologist (155).
IT_ROLES = [96, 104, 124, 160, 113, 114, 112, 116, 121, 10, 148, 150, 156, 157, 164, 165,
            73, 107, 125, 36, 126]
MAX_PAGES_PER_ROLE = 40                       # hh never shows more than ~2,000 results


class Blocked(RuntimeError):
    """hh.uz is blocking or slowing us down. The run stops; we never work around it."""


class Client:
    """requests.Session + robots.txt check + delay + stop on blocks."""

    def __init__(self, delay: float = DELAY_SECONDS):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.delay = delay
        self._last = 0.0
        self._slow = 0
        self._robots = {}

    def get(self, url: str) -> Optional[requests.Response]:
        """The response, or None when the vacancy is gone (404/410) or restricted."""
        if not self._allowed(url):
            raise PermissionError(f"robots.txt does not allow {url}")
        return self._request(url)

    def _allowed(self, url: str) -> bool:
        if url.startswith(SEARCH_URL):       # allowed by hh in writing (see module docstring)
            return True
        if "?" in url:                       # hh.uz robots.txt: 'Disallow: *?*'
            return False
        host = re.match(r"https?://[^/]+", url).group(0)
        if host not in self._robots:
            resp = self._request(f"{host}/robots.txt")
            if resp is None:
                raise RuntimeError(f"{host}/robots.txt not found; not crawling")
            self._robots[host] = robotparser.RobotFileParser()
            self._robots[host].parse(resp.text.splitlines())
        return self._robots[host].can_fetch(USER_AGENT, url)

    def _fetch(self, url: str) -> requests.Response:
        """One GET; a network hiccup is retried once after a minute, a second one stops the run."""
        try:
            return self.session.get(url, timeout=30)
        except (requests.Timeout, requests.ConnectionError) as exc:
            print(f"  network hiccup at {url} ({type(exc).__name__}); retrying in 60 s", flush=True)
        time.sleep(60)
        try:
            return self.session.get(url, timeout=30)
        except (requests.Timeout, requests.ConnectionError) as exc:
            raise Blocked(f"hh.uz is not answering ({type(exc).__name__} twice at {url})")

    def _request(self, url: str) -> Optional[requests.Response]:
        time.sleep(max(0.0, self.delay - (time.monotonic() - self._last)))
        started = time.monotonic()
        resp = self._fetch(url)
        self._last = time.monotonic()
        self._slow = self._slow + 1 if self._last - started > SLOW_SECONDS else 0
        if self._slow >= 3:
            raise Blocked(f"hh.uz answers slowly ({SLOW_SECONDS}+ s, 3 times in a row)")

        if resp.status_code in (404, 410):
            return None
        # some vacancies are visible only to logged-in users: hh answers 403 with this text
        if resp.status_code == 403 and RESTRICTED_MARK in resp.text:
            return None
        if resp.status_code in (403, 429) or "captcha" in resp.url.lower():
            raise Blocked(f"hh.uz blocked us ({resp.status_code} at {resp.url})")
        resp.raise_for_status()
        return resp


# --- where the ids come from -----------------------------------------------------------------

def _vacancy_ids(text: str) -> set:
    return set(map(int, re.findall(r"/vacancy/(\d+)", text)))


def search_url(role: int, page: int) -> str:
    return (f"{SEARCH_URL}area={AREA_UZBEKISTAN}&professional_role={role}"
            f"&items_on_page=100&page={page}")


def search_ids(client: Client, roles=IT_ROLES, log=print) -> Iterator[int]:
    """Every vacancy id hh's search shows for our IT roles; paging stops when no new ids come."""
    seen = set()
    for i, role in enumerate(roles, 1):
        for page in range(MAX_PAGES_PER_ROLE):
            resp = client.get(search_url(role, page))
            new = (_vacancy_ids(resp.text) if resp is not None else set()) - seen
            if not new:
                break
            seen |= new
            yield from sorted(new)
        log(f"  search: role {role} done ({i}/{len(roles)}), {len(seen)} ids so far")


def wayback_ids(since: str = "20260801", log=print) -> list:
    """hh.uz vacancy ids the Wayback Machine captured since `since` (YYYYMMDD), newest first."""
    found = set()
    for host in ("hh.uz", "tashkent.hh.uz"):
        url = (f"https://web.archive.org/cdx/search/cdx?url={host}/vacancy/*&from={since}"
               f"&collapse=urlkey&fl=original&limit=50000")
        try:
            resp = requests.get(url, headers=HEADERS, timeout=240)
            resp.raise_for_status()
            found |= _vacancy_ids(resp.text)
        except requests.RequestException as exc:
            log(f"  wayback index for {host} failed ({type(exc).__name__}); try again later")
    return sorted(found, reverse=True)


# --- the collection run ----------------------------------------------------------------------

def known_ids(conn) -> set:
    stored = conn.execute("SELECT msg_id FROM raw_posts WHERE source = ?", (SOURCE,))
    skipped = conn.execute("SELECT vacancy_id FROM hh_skipped")
    return {r[0] for r in stored} | {r[0] for r in skipped}


def store(conn, vid: int, v: Vacancy) -> str:
    """Save one parsed vacancy. Returns what happened: stored / duplicate / not_it."""
    if not v.looks_it():
        conn.execute("INSERT OR IGNORE INTO hh_skipped (vacancy_id, title, checked_at) VALUES (?, ?, ?)",
                     (vid, v.title[:200], utc_now()))
        return "not_it"
    new = insert_post(conn, SOURCE, CHANNEL, vid, to_utc(v.posted_at) or utc_now(), v.post_text())
    s = v.salary
    conn.execute(
        """INSERT OR REPLACE INTO hh_meta (vacancy_id, salary_from, salary_to, currency,
           salary_period, gross, salary_text, experience, skills, collected_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (vid, s["from"], s["to"], s["currency"], s["period"],
         None if s["gross"] is None else int(s["gross"]), s["text"], v.experience,
         json.dumps(v.skills, ensure_ascii=False), utc_now()),
    )
    return "stored" if new else "duplicate"


def collect_hh(conn, ids: Iterable[int], client: Optional[Client] = None,
               limit: Optional[int] = None, log=print) -> dict:
    """Fetch the vacancy pages of the new ids (newest first) and store the IT ones.
    Commits every 25 pages, so it is safe to stop and re-run. Blocked propagates: stop the run."""
    client = client or Client()
    seen = known_ids(conn)
    todo = sorted({vid for vid in ids if vid not in seen}, reverse=True)[:limit]
    log(f"hh.uz: {len(seen)} ids already known, {len(todo)} new vacancy pages to check")

    stats = {"stored": 0, "duplicate": 0, "not_it": 0, "gone": 0, "no_text": 0}
    for i, vid in enumerate(todo, 1):
        resp = client.get(f"{SITE}/vacancy/{vid}")
        v = parse_vacancy(resp.text) if resp is not None else None
        if v is None:
            stats["gone"] += 1
        elif not v.title or len(v.description) < 40:
            stats["no_text"] += 1                        # page layout changed? run --probe
        else:
            stats[store(conn, vid, v)] += 1
        if i % 25 == 0:
            conn.commit()
            log(f"  {i}/{len(todo)}  {stats}")
    conn.commit()
    return stats
