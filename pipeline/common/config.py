"""Paths and thresholds shared by every pipeline process."""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

# Lets workers import the top-level db package when run as `python pipeline/x.py`.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BUNDLE_DIR = Path(os.getenv("BUNDLE_DIR", str(ROOT)))
DATA_DIR = BUNDLE_DIR / "data"
MODELS_DIR = BUNDLE_DIR / "models"
RESULTS_DIR = BUNDLE_DIR / "results"

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
JOIN_TIMEOUT_S = float(os.getenv("JOIN_TIMEOUT_S", "15"))


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fused_threshold():
    default = _read_json(MODELS_DIR / "fusion_config.json")["FUSION_THRESHOLD"]
    return float(os.getenv("FUSED_THRESHOLD", default))


def nli_threshold():
    """Return (threshold, source); training metrics win over the env var."""
    path = RESULTS_DIR / "nli_overall_metrics" / "overall_model_metrics.json"
    if path.exists():
        value = _read_json(path).get("threshold")
        if value is not None:
            return float(value), str(path.relative_to(BUNDLE_DIR))
    return float(os.getenv("NLI_THRESHOLD", "0.94")), "NLI_THRESHOLD env var"


def tweet_ensemble_weight():
    return float(_read_json(MODELS_DIR / "v13_summary.json")["ensemble_weight_lgb"])


TOPIC_PREFIX = os.getenv("TOPIC_PREFIX", "")
TOPIC_ACCOUNTS = f"{TOPIC_PREFIX}accounts"
TOPIC_CONVERSATIONS = f"{TOPIC_PREFIX}conversations"
TOPIC_MODULE_SCORES = f"{TOPIC_PREFIX}module_scores"
TOPIC_NLI_SCORES = f"{TOPIC_PREFIX}nli_scores"
ALL_TOPICS = (TOPIC_ACCOUNTS, TOPIC_CONVERSATIONS, TOPIC_MODULE_SCORES, TOPIC_NLI_SCORES)
TOPIC_PARTITIONS = 3

RUNTIME_DIR = Path(os.getenv("RUNTIME_DIR", str(ROOT / "runtime")))
CONVERSATION_DETAILS_FILE = RUNTIME_DIR / "conversation_details.jsonl"

CONTEXT_COLUMNS = ("isolated_follow", "following_in", "following_out", "followers_in", "has_desc")
MAX_TWEETS_PER_ACCOUNT = 24
