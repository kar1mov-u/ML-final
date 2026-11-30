"""Job-seeker posts from UstozShogird, as "not a vacancy" examples for the input check only.

Each seeker post is a fixed form: "Ish joyi kerak:" then Xodim (name), Yosh (age), Texnologiya,
Telegram, Aloqa (phone), Hudud (region), Narxi, Kasbi, Murojaat vaqti, Maqsad.
We keep ONLY the values of Texnologiya (skills), Kasbi (profession) and Maqsad (goal), without
the header and field names (otherwise a model would just learn the form, not what a seeker
writes), and scrub any contact left in them. Name, age, phone, Telegram, region: never stored.
"""
import re
import time

from jobtracker.clean import scrub_pii
from jobtracker.collect.telegram_web import DELAY_SECONDS, fetch_page
from jobtracker.db import utc_now

CHANNEL = "UstozShogird"
SEEKER_HEADER = re.compile(r"^\W*Ish joyi kerak", re.IGNORECASE)
KEEP_FIELDS = re.compile(r"^\W*(Texnologiya|Kasbi|Maqsad)\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)


def seeker_text(raw):
    """The kept fields' values, one per line, contacts scrubbed. '' if none."""
    values = [m.group(2).strip() for m in KEEP_FIELDS.finditer(raw)]
    return scrub_pii("\n".join(v for v in values if v))


def collect_seekers(conn, max_pages=60):
    """Walk UstozShogird back max_pages pages; store new seeker posts. Returns how many."""
    new, before = 0, None
    for _ in range(max_pages):
        page = fetch_page(CHANNEL, before)
        if not page:
            break
        for m in page:
            if not SEEKER_HEADER.match(m["text"]):
                continue
            text = seeker_text(m["text"])
            if len(text.split()) < 3:                 # nothing useful left
                continue
            cur = conn.execute(
                "INSERT OR IGNORE INTO seeker_posts (channel, msg_id, posted_at, text, collected_at)"
                " VALUES (?, ?, ?, ?, ?)", (CHANNEL, m["msg_id"], m["posted_at"], text, utc_now()))
            new += cur.rowcount
        conn.commit()
        before = min(m["msg_id"] for m in page)
        time.sleep(DELAY_SECONDS)
    return new
