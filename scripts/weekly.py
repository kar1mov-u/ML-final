"""The weekly job (cron, every Monday 06:00 on the server; see deploy/crontab.txt).

    python -m scripts.weekly

0. backup:  a compressed copy of the database (data/backups/, the last 4 weeks are kept)
1. collect: new Telegram posts + new hh.uz IT vacancies (personal data removed, dedupe refreshed)
2. extract: Gemini labels the new unique posts (resumable, never pays twice)
3. retrain: only after the v1 release (before it, the newest weeks are the frozen test set).
            The promotion gate decides; the app picks up a changed models/LIVE by itself.
"""
import gzip
import shutil
import sqlite3
from datetime import datetime

import retrain
from jobtracker.config import DB_PATH
from jobtracker.db import connect
from jobtracker.extract.llm_extract import extract
from jobtracker.registry import released
from scripts import collect, collect_hh


KEEP_BACKUPS = 4


def backup_db():
    """Consistent copy of the live database (SQLite backup API, safe while the app runs),
    gzipped to ~6 MB. Restore: gunzip it and put it in place of data/jobs.db."""
    folder = DB_PATH.parent / "backups"
    folder.mkdir(exist_ok=True)
    tmp = folder / "tmp.db"
    src, dst = sqlite3.connect(DB_PATH), sqlite3.connect(tmp)
    src.backup(dst)
    dst.close(); src.close()
    target = folder / f"jobs-{datetime.now():%Y-%m-%d}.db.gz"
    with open(tmp, "rb") as f, gzip.open(target, "wb") as g:
        shutil.copyfileobj(f, g)
    tmp.unlink()
    for old in sorted(folder.glob("jobs-*.db.gz"))[:-KEEP_BACKUPS]:
        old.unlink()
    print(f"backup: {target.name}")


def main():
    print(f"=== weekly run {datetime.now():%Y-%m-%d %H:%M} ===")
    backup_db()
    collect.main([])
    collect_hh.main([])                              # stops by itself if hh blocks us
    print(extract(connect()))
    if not released():
        print("retrain: skipped (v1 not released yet; newest weeks are the frozen test set)")
        return
    try:
        retrain.main([])
    except SystemExit as exc:                        # retrain.py exits with a message when it can't run
        print(f"retrain: not run ({exc})")


if __name__ == "__main__":
    main()
