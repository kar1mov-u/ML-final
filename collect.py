"""Collect new job posts into the database (personal data is removed before anything is stored).

    python collect.py                      # weekly: new Telegram posts + active hh.uz IT vacancies
    python collect.py --telegram-only      # skip hh.uz
    python collect.py --full --pages 150   # first backfill: page further back in Telegram
    python collect.py --wayback 20260801   # past hh.uz vacancies found in the Wayback Machine
Afterwards: python extract.py (Gemini labels). Safe to stop and re-run: stored posts are skipped.
"""
import argparse

from jobtracker.clean import assign_dup_groups
from jobtracker.config import CHANNELS
from jobtracker.db import connect
from jobtracker.hh import DELAY_SECONDS, Blocked, Client, collect_hh, search_ids, wayback_ids
from jobtracker.telegram import collect_channel


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="Telegram: page back past known posts")
    parser.add_argument("--pages", type=int, default=50, help="Telegram: max pages per channel")
    parser.add_argument("--telegram-only", action="store_true")
    parser.add_argument("--wayback", metavar="YYYYMMDD", help="hh.uz: past vacancies since this date")
    args = parser.parse_args(argv)
    conn = connect()

    # 1. Telegram channels (public t.me/s pages)
    for channel in CHANNELS:
        try:
            print(f"{channel:25s} +{collect_channel(conn, channel, args.pages, args.full)} new posts")
        except Exception as exc:                    # one broken channel must not stop the run
            print(f"{channel:25s} FAILED: {exc}")

    # 2. hh.uz (rules in jobtracker/hh.py: >=3 s delay, stop if blocked, never work around it)
    if not args.telegram_only:
        try:
            client = Client(DELAY_SECONDS)          # one client: the delay covers every request
            ids = wayback_ids(args.wayback) if args.wayback else search_ids(client)
            print(f"hh.uz: {collect_hh(conn, ids, client)}")
        except Blocked as exc:
            print(f"hh.uz STOPPED: {exc}. Wait a day before trying again; do not lower the delay.")
        conn.commit()

    # 3. reposts -> one duplicate group (copies never sit on both sides of the split)
    groups = assign_dup_groups(conn)
    total = conn.execute("SELECT COUNT(*) FROM raw_posts").fetchone()[0]
    print(f"total posts: {total}, unique vacancies (dup groups): {groups.nunique()}")


if __name__ == "__main__":
    main()
