"""Delete all replayed demo data so a re-run shows fresh results on the dashboard."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from db import repository


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true", help="really delete; without this only counts are shown")
    args = parser.parse_args()

    print("Rows now:", repository.count_rows())
    if not args.yes:
        print("Nothing deleted. Pass --yes to delete all demo accounts and everything linked to them.")
        return 0

    deleted = repository.reset_demo_data()
    (ROOT / "runtime" / "conversation_details.jsonl").unlink(missing_ok=True)
    print(f"Deleted {deleted} accounts and their linked rows.")
    print("Rows now:", repository.count_rows())
    return 0


if __name__ == "__main__":
    sys.exit(main())
