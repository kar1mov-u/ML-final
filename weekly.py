"""The weekly job: backup -> collect -> label -> translate to English -> retrain (promotion gate).

    python weekly.py            # run it now

On Railway the web app starts it itself every Monday after 06:00 Tashkent time (WEEKLY_JOB=on):
start_timer() checks every 30 minutes; the week is marked as done BEFORE the job starts, so a
crash can never make it start again and again. The job runs as a separate process, so if it ever
runs out of memory only the job dies, never the website.
"""
import gzip
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime

import collect
import retrain
from jobtracker.config import DB_PATH, ROOT, TASHKENT
from jobtracker.db import connect
from jobtracker.llm import extract, translate
from jobtracker.models import released

KEEP_BACKUPS = 4
MARKER = DB_PATH.parent / "weekly_last_run.txt"      # e.g. "2026-W49"


def backup_db():
    """Consistent gzipped copy of the database (safe while the app runs); keeps the last 4."""
    folder = DB_PATH.parent / "backups"
    folder.mkdir(exist_ok=True)
    tmp = folder / "tmp.db"
    src, dst = sqlite3.connect(DB_PATH), sqlite3.connect(tmp)
    src.backup(dst)
    dst.close(), src.close()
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
    print(extract(connect()))
    print(translate(connect()))                     # the models read English text
    if not released():
        print("retrain: skipped (v1 not released yet; the newest weeks are the frozen test set)")
        return
    try:
        retrain.main([])
    except SystemExit as exc:                        # retrain.py exits with a message when it can't run
        print(f"retrain: not run ({exc})")


# --- the Monday timer inside the web app ------------------------------------------------------

def due(now, last_run):
    """(run now?, this ISO week). Monday after 06:00, and this week not done yet."""
    week = now.strftime("%G-W%V")
    return now.weekday() == 0 and now.hour >= 6 and last_run != week, week


def run_job(week):
    """Claim the week first (so a crash never restarts it), then run this file as a process."""
    MARKER.write_text(week)
    print(f"[weekly-job] {week}: starting", flush=True)
    code = subprocess.run([sys.executable, "-u", "weekly.py"], cwd=ROOT).returncode
    print(f"[weekly-job] {week}: {'finished' if code == 0 else f'FAILED (exit {code})'}", flush=True)


def _timer():
    while True:
        last = MARKER.read_text().strip() if MARKER.exists() else ""
        run_now, week = due(datetime.now(TASHKENT), last)
        if run_now:
            run_job(week)
        time.sleep(30 * 60)


def start_timer():
    if os.getenv("WEEKLY_JOB") == "on":
        threading.Thread(target=_timer, daemon=True, name="weekly-job").start()


if __name__ == "__main__":
    main()
