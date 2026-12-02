"""Replays the demo accounts and DECODE conversations to Kafka at a watchable rate."""

import argparse
import math
import sys
import time

import numpy as np
import pandas as pd

from common.config import (
    CONTEXT_COLUMNS,
    DATA_DIR,
    MAX_TWEETS_PER_ACCOUNT,
    TOPIC_ACCOUNTS,
    TOPIC_CONVERSATIONS,
)
from common.db_adapter import TRANSIENT_ERRORS, account_row
from common.kafka_io import Publisher, StopSignal, configure_logging, create_topics, json_safe

SEED = 42
ACCOUNT_COLUMNS = ["uid", "label", "has_tweets", *CONTEXT_COLUMNS]
DB_BATCH_MAX = 100
DB_RETRIES = 6


def select_accounts(accounts, limit=2000, only_with_tweets=False):
    if only_with_tweets:
        accounts = accounts[accounts.has_tweets]
    accounts = accounts.sample(frac=1, random_state=SEED).reset_index(drop=True)
    return accounts.head(limit) if limit else accounts


def account_message(row, tweets):
    """What a real platform would expose: no label and no precomputed score."""
    return {
        "uid": row["uid"],
        "has_tweets": row["has_tweets"],
        "tweets": tweets[: MAX_TWEETS_PER_ACCOUNT],
        "context": {column: row[column] for column in CONTEXT_COLUMNS},
    }


def link_conversations(uids, n_conversations):
    """Assign (linked, partner) deterministically; every unordered pair is unique."""
    n = len(uids)
    if n < 2:
        return []
    count = min(n_conversations, n if n > 2 else 1)
    return [(uids[i], uids[(i + 1) % n]) for i in range(count)]


def default_conversation_count(n_accounts, rate, conv_rate):
    """Enough conversations to finish about when the accounts do."""
    return math.ceil(n_accounts / rate * conv_rate)


def conversation_messages(conversations, links):
    """Group DECODE pairs by record, shuffled with the seed, and attach the demo pairing."""
    groups = dict(tuple(conversations.groupby("record_id", sort=False)))
    records = list(groups)
    np.random.default_rng(SEED).shuffle(records)
    messages = []
    for record_id, (linked, partner) in zip(records, links):
        group = groups[record_id]
        messages.append(
            {
                "conversation_id": record_id,
                "record_id": record_id,
                "linked_uid": linked,
                "partner_uid": partner,
                "demo_pairing": True,
                "pairs": [
                    {"premise": p, "hypothesis": h}
                    for p, h in zip(group.premise.tolist(), group.hypothesis.tolist())
                ],
            }
        )
    return messages


def write_accounts_with_retry(repository, rows, stop, logger):
    delay = 1.0
    for attempt in range(1, DB_RETRIES + 1):
        try:
            return repository.upsert_accounts_bulk(rows)
        except TRANSIENT_ERRORS as error:
            if attempt == DB_RETRIES or stop():
                raise
            logger.warning("database unavailable, retry %d in %.0fs: %s", attempt, delay, str(error).splitlines()[0])
            time.sleep(delay)
            delay = min(delay * 2, 30)


def replay(publisher, repository, accounts, tweets_by_uid, conversations, rate, conv_rate, stop, logger):
    rows = accounts[ACCOUNT_COLUMNS].to_dict("records")
    chunk_size = max(1, min(DB_BATCH_MAX, math.ceil(rate)))
    next_account = next_conversation = 0
    written = 0
    last_logged = 0
    start = time.monotonic()

    while not stop() and (next_account < len(rows) or next_conversation < len(conversations)):
        now = time.monotonic() - start

        # Account rows reach the database before their messages reach Kafka.
        if next_account < len(rows) and next_account >= written and next_account / rate <= now:
            chunk = rows[written : written + chunk_size]
            write_accounts_with_retry(
                repository,
                [account_row(r["uid"], r["label"], r["has_tweets"], json_safe({c: r[c] for c in CONTEXT_COLUMNS})) for r in chunk],
                stop,
                logger,
            )
            written += len(chunk)

        while next_account < min(written, len(rows)) and next_account / rate <= now:
            row = rows[next_account]
            publisher.publish(TOPIC_ACCOUNTS, row["uid"], account_message(row, tweets_by_uid.get(row["uid"], [])))
            next_account += 1

        while next_conversation < len(conversations) and next_conversation / conv_rate <= now:
            message = conversations[next_conversation]
            publisher.publish(TOPIC_CONVERSATIONS, message["conversation_id"], message)
            next_conversation += 1

        publisher.producer.poll(0)
        if next_account - last_logged >= 200:
            last_logged = next_account
            logger.info("published %d/%d accounts, %d/%d conversations", next_account, len(rows), next_conversation, len(conversations))
        time.sleep(0.01)
    return next_account, next_conversation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate", type=float, default=20, help="accounts per second")
    parser.add_argument("--limit", type=int, default=2000, help="accounts to replay; 0 means all 100k")
    parser.add_argument("--only-with-tweets", action="store_true")
    parser.add_argument("--conv-rate", type=float, default=2, help="conversations per second")
    parser.add_argument("--conv-limit", type=int, default=None, help="default: finish about when the accounts do")
    args = parser.parse_args()
    if args.rate <= 0 or args.conv_rate <= 0 or args.limit < 0:
        parser.error("rates must be positive and --limit cannot be negative")

    logger = configure_logging("producer")
    stop = StopSignal()

    from db import repository

    create_topics()
    accounts = select_accounts(
        pd.read_parquet(DATA_DIR / "demo_accounts.parquet", columns=ACCOUNT_COLUMNS),
        args.limit,
        args.only_with_tweets,
    )
    tweets = pd.read_parquet(DATA_DIR / "demo_tweets.parquet")
    tweets = tweets[tweets.uid.isin(set(accounts.uid))]
    tweets_by_uid = tweets.groupby("uid", sort=False).text.apply(list).to_dict()

    n_conversations = args.conv_limit
    if n_conversations is None:
        n_conversations = default_conversation_count(len(accounts), args.rate, args.conv_rate)
    links = link_conversations(accounts.uid.tolist(), n_conversations)
    conversations = conversation_messages(pd.read_csv(DATA_DIR / "demo_conversations.csv"), links)

    logger.info(
        "replaying %d accounts at %g/s and %d conversations at %g/s (conversations are DECODE demo pairings)",
        len(accounts), args.rate, len(conversations), args.conv_rate,
    )
    publisher = Publisher()
    sent_accounts, sent_conversations = replay(
        publisher, repository, accounts, tweets_by_uid, conversations, args.rate, args.conv_rate, stop, logger
    )
    if not publisher.flush():
        logger.error("some messages were not delivered")
        return 1
    logger.info("REPLAY_DONE accounts=%d conversations=%d", sent_accounts, sent_conversations)
    return 0


if __name__ == "__main__":
    sys.exit(main())
