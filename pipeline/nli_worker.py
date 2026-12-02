"""Scores conversations for self-contradiction with the NLI model, live (Stage 2)."""

import argparse
import sys

from common.config import TOPIC_CONVERSATIONS, TOPIC_NLI_SCORES, nli_threshold
from common.kafka_io import (
    MessageError,
    Publisher,
    StopSignal,
    configure_logging,
    make_consumer,
    require_uid,
    run_stateless_worker,
)
from common.models import load_nli, score_nli

PAIR_BATCH_SIZE = 32


def validate(message):
    require_uid(message, "linked_uid")
    require_uid(message, "partner_uid")
    if not message.get("conversation_id"):
        raise MessageError("missing conversation_id")
    pairs = message.get("pairs")
    if not pairs or any(not isinstance(p.get("premise"), str) or not isinstance(p.get("hypothesis"), str) for p in pairs):
        raise MessageError(f"conversation {message['conversation_id']} has no usable pairs")


def score_conversations(messages, score_pairs, logger):
    """Score every pair in one pass; a conversation's score is its maximum pair probability."""
    valid = []
    for message in messages:
        try:
            validate(message)
            valid.append(message)
        except (MessageError, AttributeError) as error:
            logger.error("skipping conversation: %s", error)

    pairs = [pair for message in valid for pair in message["pairs"]]
    scores = []
    for start in range(0, len(pairs), PAIR_BATCH_SIZE):
        batch = pairs[start : start + PAIR_BATCH_SIZE]
        scores.extend(score_pairs([p["premise"] for p in batch], [p["hypothesis"] for p in batch]))

    outputs = []
    position = 0
    for message in valid:
        n_pairs = len(message["pairs"])
        pair_scores = [float(score) for score in scores[position : position + n_pairs]]
        position += n_pairs
        outputs.append(
            {
                "conversation_id": message["conversation_id"],
                "record_id": message.get("record_id"),
                "linked_uid": message["linked_uid"],
                "partner_uid": message["partner_uid"],
                "nli_score": max(pair_scores),
                "n_pairs": n_pairs,
                "pairs": [{**pair, "score": score} for pair, score in zip(message["pairs"], pair_scores)],
            }
        )
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="use a fresh consumer group and reprocess from the start")
    args = parser.parse_args()

    logger = configure_logging("nli_worker")
    stop = StopSignal()
    tokenizer, model, device = load_nli()
    threshold, source = nli_threshold()

    def score_pairs(premises, hypotheses):
        return score_nli(tokenizer, model, device, premises, hypotheses)

    def handle_batch(messages):
        outputs = score_conversations(messages, score_pairs, logger)
        return [(TOPIC_NLI_SCORES, output["linked_uid"], output) for output in outputs]

    consumer = make_consumer("nli-worker", [TOPIC_CONVERSATIONS], args.reset)
    logger.info("READY on %s; NLI threshold %s from %s", device, threshold, source)
    run_stateless_worker(consumer, Publisher(), handle_batch, stop, logger, batch_size=8)
    return 0


if __name__ == "__main__":
    sys.exit(main())
