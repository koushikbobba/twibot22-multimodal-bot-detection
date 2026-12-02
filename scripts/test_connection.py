"""Confirm Postgres is reachable, pgvector is enabled, and all 6 tables exist."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import text

from db.connection import engine

EXPECTED_TABLES = ["accounts", "conversations", "detections", "edges", "messages", "tweets"]


def main():
    with engine.connect() as conn:
        version = conn.execute(text("SELECT version()")).scalar()
        print(f"Connected: {version.split(',')[0]}")

        has_vector = conn.execute(
            text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
        ).scalar()
        print(f"pgvector enabled: {has_vector}")

        found = set(
            conn.scalars(
                text(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'public'"
                )
            )
        )

    missing = [t for t in EXPECTED_TABLES if t not in found]
    for table in EXPECTED_TABLES:
        print(f"  {'OK  ' if table in found else 'MISS'} {table}")

    if missing or not has_vector:
        print("\nSchema incomplete — run db/schema.sql in the Supabase SQL editor.")
        return 1

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
