"""Joins module and NLI scores, applies Stage-1 fusion and the final rule, writes the DB."""

import argparse
import sys
import time

import numpy as np

from common.config import (
    CONTEXT_COLUMNS,
    JOIN_TIMEOUT_S,
    TOPIC_MODULE_SCORES,
    TOPIC_NLI_SCORES,
    fused_threshold,
    nli_threshold,
)
from common.db_adapter import TRANSIENT_ERRORS, DetectionWriter, append_conversation_details, lookup_stored_scores
from common.join import JoinState, OffsetTracker
from common.kafka_io import (
    MessageError,
    StopSignal,
    commit_offsets,
    configure_logging,
    decode,
    make_consumer,
    require_uid,
    split_errors,
)
from common.models import fusion_row, load_fusion, predict_fused

# The fusion model was trained with this input at 0 for every account; real counts
# would be out of distribution.
TRAINED_N_TWEETS_IN_SHARD = 0
MAX_BACKLOG = 5000
LOOKUP_INTERVAL_S = 1.0


def validate_module(message):
    require_uid(message)
    module = message.get("module")
    if module == "rgcn":
        fields = ("score", "has_tweets", "context")
    elif module == "tweet":
        fields = ("score", "tweet_lgb", "tweet_nn")
    else:
        raise MessageError(f"unknown module {module!r}")
    if any(message.get(f) is None for f in fields):
        raise MessageError(f"{module} message for {message['uid']} is missing a field")


def validate_nli(message):
    require_uid(message, "linked_uid")
    require_uid(message, "partner_uid")
    if message.get("nli_score") is None or not message.get("conversation_id"):
        raise MessageError("NLI message is missing its score or conversation_id")


def make_scorer(model, feature_names, context_names):
    def score(items):
        rows = []
        for item in items:
            tweet = item["tweet"]
            rows.append(
                fusion_row(
                    item["rgcn"],
                    item["has_tweets"],
                    tweet["score"] if tweet else np.nan,
                    tweet["tweet_lgb"] if tweet else np.nan,
                    tweet["tweet_nn"] if tweet else np.nan,
                    TRAINED_N_TWEETS_IN_SHARD,
                    item["context"],
                    context_names,
                )
            )
        return predict_fused(model, feature_names, np.array(rows))

    return score


def consume_batch(consumer, join, tracker, logger, now):
    """Feed one poll's messages into the join state."""
    for message in split_errors(consumer.consume(500, timeout=0.2), logger):
        ref = (message.topic(), message.partition(), message.offset())
        tracker.add(ref)
        try:
            payload = decode(message.value())
            if message.topic() == TOPIC_MODULE_SCORES:
                validate_module(payload)
                already_settled = join.on_module(payload, ref, now)
            else:
                validate_nli(payload)
                already_settled = join.on_nli(payload, ref, now)
        except MessageError as error:
            logger.error("skipping malformed message at %s: %s", ref, error)
            already_settled = True
        if already_settled:
            tracker.settle(ref)


def settle_rows(rows, tracker):
    for row in rows:
        for ref in row["refs"]:
            tracker.settle(ref)


def seed_from_database(join, repository, logger, now):
    candidates = join.lookup_candidates(now)
    if not candidates:
        return
    try:
        stored = lookup_stored_scores(repository, candidates)
    except TRANSIENT_ERRORS as error:
        logger.warning("could not look up stored scores: %s", str(error).splitlines()[0])
        return
    for uid, scores in stored.items():
        join.seed(uid, scores, now)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="use a fresh consumer group and reprocess from the start")
    args = parser.parse_args()

    logger = configure_logging("decision_worker")
    stop = StopSignal()

    from db import repository

    model, feature_names, context_names = load_fusion()
    if tuple(context_names) != CONTEXT_COLUMNS:
        raise RuntimeError(f"Fusion context columns changed: {context_names}")
    fused_cut = fused_threshold()
    nli_cut, nli_source = nli_threshold()

    join = JoinState(make_scorer(model, feature_names, context_names), fused_cut, nli_cut, JOIN_TIMEOUT_S)
    tracker = OffsetTracker()
    writer = DetectionWriter(repository, on_saved=append_conversation_details)
    consumer = make_consumer("decision-worker", [TOPIC_MODULE_SCORES, TOPIC_NLI_SCORES], args.reset)
    logger.info(
        "READY fused threshold %s, NLI threshold %s from %s, join timeout %ss", fused_cut, nli_cut, nli_source, JOIN_TIMEOUT_S
    )

    paused = False
    last_lookup = 0.0
    last_report = time.monotonic()
    try:
        while not stop():
            now = time.monotonic()
            consume_batch(consumer, join, tracker, logger, now)

            if now - last_lookup >= LOOKUP_INTERVAL_S:
                last_lookup = now
                seed_from_database(join, repository, logger, now)

            rows, settled = join.tick(now)
            for ref in settled:
                tracker.settle(ref)
            writer.add(rows)

            if writer.due():
                settle_rows(writer.flush(), tracker)
                commit_offsets(consumer, tracker.committable(), logger)
            elif settled:
                commit_offsets(consumer, tracker.committable(), logger)

            # Keep polling during an outage so the group keeps us; stop taking new work.
            if writer.backlog >= MAX_BACKLOG and not paused:
                consumer.pause(consumer.assignment())
                paused = True
                logger.warning("paused intake with %d rows buffered", writer.backlog)
            elif paused and writer.backlog < MAX_BACKLOG / 2:
                consumer.resume(consumer.assignment())
                paused = False
                logger.info("resumed intake")

            if now - last_report >= 10:
                last_report = now
                logger.info(
                    "inserted=%d duplicates_skipped=%d rejected=%d buffered=%d waiting=%d",
                    writer.inserted, writer.skipped, writer.rejected, writer.backlog, join.waiting_count(),
                )
    finally:
        # Undecided accounts stay uncommitted and are redelivered on the next start.
        for _ in range(5):
            if not writer.backlog:
                break
            settle_rows(writer.flush(), tracker)
            if writer.backlog:
                time.sleep(1)
        commit_offsets(consumer, tracker.committable(), logger)
        consumer.close()
        logger.info(
            "stopped: inserted=%d duplicates_skipped=%d rejected=%d unsaved=%d",
            writer.inserted, writer.skipped, writer.rejected, writer.backlog,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
