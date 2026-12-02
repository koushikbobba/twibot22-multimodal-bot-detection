"""Publishes RGCN graph scores from a batch-refreshed store.

The RGCN is transductive: it scores all accounts in one pass over the full graph and
cannot score a single new node, so production would refresh these scores in batch.
"""

import argparse
import sys

import pandas as pd

from common.config import CONTEXT_COLUMNS, DATA_DIR, TOPIC_ACCOUNTS, TOPIC_MODULE_SCORES
from common.kafka_io import (
    MessageError,
    Publisher,
    StopSignal,
    configure_logging,
    make_consumer,
    require_uid,
    run_stateless_worker,
)


def load_store():
    scores = pd.read_parquet(DATA_DIR / "demo_accounts.parquet", columns=["uid", "rgcn_proba"])
    return dict(zip(scores.uid, scores.rgcn_proba.astype(float)))


def handle(message, store, logger):
    """Return the score message, or None if this account cannot be scored."""
    try:
        uid = require_uid(message)
        context = message["context"]
        if any(context.get(column) is None for column in CONTEXT_COLUMNS):
            raise MessageError(f"incomplete context for {uid}")
        has_tweets = bool(message["has_tweets"])
    except (MessageError, KeyError, AttributeError) as error:
        logger.error("skipping account message: %s", error)
        return None

    score = store.get(uid)
    if score is None:
        logger.warning("no graph score for %s", uid)
        return None
    return {"uid": uid, "module": "rgcn", "score": score, "has_tweets": has_tweets, "context": context}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="use a fresh consumer group and reprocess from the start")
    args = parser.parse_args()

    logger = configure_logging("graph_worker")
    stop = StopSignal()
    store = load_store()

    def handle_batch(messages):
        outputs = (handle(message, store, logger) for message in messages)
        return [(TOPIC_MODULE_SCORES, output["uid"], output) for output in outputs if output]

    consumer = make_consumer("graph-worker", [TOPIC_ACCOUNTS], args.reset)
    logger.info("READY with graph scores for %d accounts (batch-refreshed store)", len(store))
    run_stateless_worker(consumer, Publisher(), handle_batch, stop, logger)
    return 0


if __name__ == "__main__":
    sys.exit(main())
