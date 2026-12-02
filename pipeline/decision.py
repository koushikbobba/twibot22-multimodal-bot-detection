"""Fusion + NLI verdict logic.

NLI is trained on a different dataset than RGCN/AI-text and is deliberately
never folded into fusion_score — the two signals are combined with OR logic at
the verdict step instead.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# The 0.5 defaults are placeholders. Replace via env vars with the thresholds
# tuned on the validation split once evaluation is done.
FUSION_THRESHOLD = float(os.getenv("FUSION_THRESHOLD", "0.5"))
NLI_THRESHOLD = float(os.getenv("NLI_THRESHOLD", "0.5"))


def decide_verdict(fusion_score, nli_score, fusion_threshold=None, nli_threshold=None):
    """Return 1 (bot), 0 (human), or None when neither score is available."""
    fusion_threshold = FUSION_THRESHOLD if fusion_threshold is None else fusion_threshold
    nli_threshold = NLI_THRESHOLD if nli_threshold is None else nli_threshold
    fusion_flag = None if fusion_score is None else int(fusion_score >= fusion_threshold)
    nli_flag = None if nli_score is None else int(nli_score >= nli_threshold)

    flags = [f for f in (fusion_flag, nli_flag) if f is not None]
    if not flags:
        return None
    return 1 if any(flags) else 0
