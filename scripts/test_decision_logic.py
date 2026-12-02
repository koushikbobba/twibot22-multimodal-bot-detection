"""Unit-test the fusion + NLI verdict logic. No database required."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.decision import FUSION_THRESHOLD, NLI_THRESHOLD, decide_verdict

CASES = [
    # (fusion, nli, expected)
    (None, None, None),
    (FUSION_THRESHOLD + 0.1, None, 1),
    (FUSION_THRESHOLD - 0.1, None, 0),
    (None, NLI_THRESHOLD + 0.1, 1),
    (None, NLI_THRESHOLD - 0.1, 0),
    (FUSION_THRESHOLD - 0.1, NLI_THRESHOLD - 0.1, 0),
    (FUSION_THRESHOLD + 0.1, NLI_THRESHOLD - 0.1, 1),  # OR logic: fusion alone flags
    (FUSION_THRESHOLD - 0.1, NLI_THRESHOLD + 0.1, 1),  # OR logic: NLI alone flags
    (FUSION_THRESHOLD + 0.1, NLI_THRESHOLD + 0.1, 1),
    (FUSION_THRESHOLD, NLI_THRESHOLD, 1),  # threshold is inclusive
]


def main():
    print(f"FUSION_THRESHOLD={FUSION_THRESHOLD}  NLI_THRESHOLD={NLI_THRESHOLD}\n")
    failures = 0
    for fusion, nli, expected in CASES:
        actual = decide_verdict(fusion, nli)
        ok = actual == expected
        failures += not ok
        print(f"  {'PASS' if ok else 'FAIL'} fusion={fusion} nli={nli} -> {actual} (expected {expected})")

    print(f"\n{len(CASES) - failures}/{len(CASES)} passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
