"""Scores accounts with the tweet attention networks, live, from a feature store."""

import argparse
import math
import sys

import numpy as np
import pandas as pd

from common.config import DATA_DIR, TOPIC_ACCOUNTS, TOPIC_MODULE_SCORES, tweet_ensemble_weight
from common.kafka_io import (
    MessageError,
    Publisher,
    StopSignal,
    configure_logging,
    make_consumer,
    require_uid,
    run_stateless_worker,
)
from common.models import load_mil_ensemble, score_mil, tweet_score


class FeatureStore:
    """Precomputed per-tweet embeddings and behaviour features, indexed by uid."""

    def __init__(self, uids, tweet_emb, mask, behaviour, lgb_by_uid):
        self.rows = {uid: i for i, uid in enumerate(uids)}
        self.tweet_emb = tweet_emb
        self.mask = mask
        self.behaviour = behaviour
        self.lgb_by_uid = lgb_by_uid

    @classmethod
    def load(cls):
        with np.load(DATA_DIR / "tweet_module_inputs.npz") as z:
            uids, tweet_emb, mask, behaviour = z["uid"].tolist(), z["tweet_emb"], z["mask"], z["behaviour"]
        # The LightGBM half's PCA preprocessing was not saved, so its scores are a batch lookup.
        lgb = pd.read_parquet(DATA_DIR / "demo_accounts.parquet", columns=["uid", "tweet_lgb_proba"]).dropna()
        return cls(uids, tweet_emb, mask, behaviour, dict(zip(lgb.uid, lgb.tweet_lgb_proba)))


def select_scorable(messages, store, logger):
    """Return uids to score; graph-only accounts publish nothing by design."""
    uids = []
    for message in messages:
        try:
            uid = require_uid(message)
        except MessageError as error:
            logger.error("skipping account message: %s", error)
            continue
        if not message.get("has_tweets"):
            continue
        lgb = store.lgb_by_uid.get(uid)
        if uid not in store.rows or lgb is None or math.isnan(lgb):
            logger.warning("no tweet features for %s; the decision worker will time out to graph-only", uid)
            continue
        uids.append(uid)
    return uids


def score_batch(uids, store, ensemble, weight_lgb):
    if not uids:
        return []
    rows = [store.rows[uid] for uid in uids]
    nn_live = score_mil(ensemble, store.tweet_emb[rows], store.mask[rows], store.behaviour[rows])
    outputs = []
    for uid, tweet_nn in zip(uids, nn_live):
        tweet_lgb = store.lgb_by_uid[uid]
        outputs.append(
            {
                "uid": uid,
                "module": "tweet",
                "score": tweet_score(weight_lgb, tweet_lgb, tweet_nn),
                "tweet_lgb": tweet_lgb,
                "tweet_nn": tweet_nn,
            }
        )
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="use a fresh consumer group and reprocess from the start")
    args = parser.parse_args()

    logger = configure_logging("text_worker")
    stop = StopSignal()
    store = FeatureStore.load()
    ensemble = load_mil_ensemble()
    weight_lgb = tweet_ensemble_weight()

    def handle_batch(messages):
        outputs = score_batch(select_scorable(messages, store, logger), store, ensemble, weight_lgb)
        return [(TOPIC_MODULE_SCORES, output["uid"], output) for output in outputs]

    consumer = make_consumer("text-worker", [TOPIC_ACCOUNTS], args.reset)
    logger.info("READY with %d networks, %d accounts in the feature store, lgb weight %.2f", len(ensemble), len(store.rows), weight_lgb)
    run_stateless_worker(consumer, Publisher(), handle_batch, stop, logger, batch_size=64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
