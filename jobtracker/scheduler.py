"""Runs the weekly job from inside the web app (used on Railway, where a separate cron service
cannot reach the app's volume). Turned on with WEEKLY_JOB=on; off by default (laptop, VM with cron).

Every 30 minutes a background thread checks: is it Monday after 06:00 Tashkent time, and has this
week not been claimed yet? Then it:
1. writes the week into a marker file on the volume FIRST ("claimed"), so a restart, or a crash of
   the job, never starts it again the same week (no crash loop);
2. runs scripts/weekly.py as a SEPARATE PROCESS, so if the job runs out of memory only that
   process dies, never the website. Its output goes to the app's log (Railway logs).
A failed week shows up in the log; re-run it by hand:  python -m scripts.weekly
"""
import os
import subprocess
import sys
import threading
import time

from jobtracker.config import DB_PATH, ROOT, TASHKENT

MARKER = DB_PATH.parent / "weekly_last_run.txt"      # e.g. "2026-W49"


def due(now, last_run):
    week = now.strftime("%G-W%V")
    return now.weekday() == 0 and now.hour >= 6 and last_run != week, week


def run_weekly_job(week):
    MARKER.write_text(week)                          # claim the week before anything can fail
    print(f"[weekly-job] {week}: starting scripts/weekly.py", flush=True)
    result = subprocess.run([sys.executable, "-u", "-m", "scripts.weekly"], cwd=ROOT)
    status = "finished" if result.returncode == 0 else f"FAILED (exit code {result.returncode})"
    print(f"[weekly-job] {week}: {status}", flush=True)


def _loop():
    from datetime import datetime
    while True:
        last = MARKER.read_text().strip() if MARKER.exists() else ""
        run_now, week = due(datetime.now(TASHKENT), last)
        if run_now:
            run_weekly_job(week)
        time.sleep(30 * 60)


def start():
    if os.getenv("WEEKLY_JOB") == "on":
        threading.Thread(target=_loop, daemon=True, name="weekly-job").start()
