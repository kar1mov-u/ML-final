"""Turn collected posts into labelled rows with Gemini (needs GEMINI_API_KEY in .env).

    python extract.py --limit 20      # small test first, then check the rows
    python extract.py                 # everything pending (stops cleanly at the daily free quota)
    python extract.py --dry-run       # only count pending posts
The LLM is a data-cleaning step only (level, salary, skills, is it an IT job?); it never makes the
prediction users see. Each post is extracted once; re-running continues where it stopped.
"""
import argparse

from jobtracker.config import EXTRACT_MODEL
from jobtracker.db import connect
from jobtracker.llm import POSTS_PER_REQUEST, extract, pending_posts


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default=EXTRACT_MODEL)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    conn = connect()
    pending = len(pending_posts(conn, args.limit))
    print(f"{pending} posts to extract with {args.model} (~{-(-pending // POSTS_PER_REQUEST)} requests)")
    if not args.dry_run and pending:
        print(extract(conn, args.limit, args.model))


if __name__ == "__main__":
    main()
