"""Verification gates G1-G5. Needs only the bundle: no Kafka, no database."""

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from common.config import DATA_DIR, MODELS_DIR, fused_threshold, nli_threshold, tweet_ensemble_weight
from common.models import (
    fusion_row,
    load_fusion,
    load_mil_ensemble,
    load_nli,
    predict_fused,
    score_mil,
    score_nli,
    tweet_score,
)

ACCOUNT_COLUMNS = {
    "uid", "label", "rgcn_proba", "tweet_proba", "has_tweets", "fused_proba_offline",
    "tweet_lgb_proba", "tweet_nn_proba", "n_tweets_in_shard", "isolated_follow",
    "following_in", "following_out", "followers_in", "has_desc",
}
DRIFT_LIMIT = 1e-2
results = {}


def gate(name, passed, detail):
    results[name] = {"passed": bool(passed), "detail": detail}
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)


def check_bundle(accounts, tweets, inputs, conversations):
    problems = []

    def expect(label, actual, wanted):
        if actual != wanted:
            problems.append(f"{label}: got {actual}, expected {wanted}")

    expect("accounts rows", len(accounts), 100_000)
    expect("accounts columns", set(accounts.columns), ACCOUNT_COLUMNS)
    expect("accounts with tweets", int(accounts.has_tweets.sum()), 22_450)
    expect("n_tweets_in_shard all zero", bool((accounts.n_tweets_in_shard == 0).all()), True)
    expect("tweet rows", len(tweets), 477_545)
    expect("tweet accounts", tweets.uid.nunique(), 22_450)
    expect("tweet_emb shape", inputs["tweet_emb"].shape, (22_450, 24, 384))
    expect("tweet_emb dtype", str(inputs["tweet_emb"].dtype), "float16")
    expect("mask shape", inputs["mask"].shape, (22_450, 24))
    expect("behaviour shape", inputs["behaviour"].shape, (22_450, 120))
    expect("conversation pairs", len(conversations), 14_441)
    expect("conversations", conversations.record_id.nunique(), 4_216)
    expect("mil models", len(list((MODELS_DIR / "tweet_mil").glob("*.pt"))), 15)
    expect("lgb models", len(list((MODELS_DIR / "tweet_lgb").glob("*.txt"))), 5)

    bot_rate = accounts.label.mean()
    if abs(bot_rate - 0.294) > 0.001:
        problems.append(f"bot rate: got {bot_rate:.4f}, expected about 0.294")

    _, names, ctx_names = load_fusion()
    missing = [c for c in ctx_names if c not in accounts.columns]
    if missing:
        problems.append(f"fusion context columns missing from accounts: {missing}")
    print(f"      fusion features: {names}")

    detail = f"bot rate {bot_rate:.2%}, all shapes and columns as expected" if not problems else "; ".join(problems)
    gate("G1 bundle", not problems, detail)


def score_tweet_accounts(inputs, batch_size=1024):
    """Return the live ensemble score per uid."""
    ensemble = load_mil_ensemble()
    n = len(inputs["uid"])
    live = np.empty(n, dtype=np.float64)
    started = time.time()
    for start in range(0, n, batch_size):
        stop = start + batch_size
        live[start:stop] = score_mil(
            ensemble, inputs["tweet_emb"][start:stop], inputs["mask"][start:stop], inputs["behaviour"][start:stop]
        )
    print(f"      scored {n} accounts x {len(ensemble)} models in {time.time() - started:.1f}s", flush=True)
    return pd.Series(live, index=inputs["uid"])


def run_tweet_nets(accounts, inputs):
    live_by_uid = score_tweet_accounts(inputs)
    stored = accounts.loc[accounts.has_tweets].set_index("uid").tweet_nn_proba
    diff = (live_by_uid.reindex(stored.index) - stored).abs()
    gate(
        "G2 tweet nets",
        diff.mean() < DRIFT_LIMIT,
        f"mean abs diff {diff.mean():.6f} (limit {DRIFT_LIMIT}), max {diff.max():.6f}",
    )
    return live_by_uid


def fusion_scores(accounts, nn_by_uid=None):
    """Score every account with the same fusion_row the decision worker uses."""
    model, names, ctx_names = load_fusion()
    weight = tweet_ensemble_weight()
    ctx_values = accounts[ctx_names].to_numpy(dtype=np.float64)
    rows = np.empty((len(accounts), 6 + len(ctx_names)), dtype=np.float64)
    for i, r in enumerate(accounts.itertuples(index=False)):
        if r.has_tweets:
            tweet_nn = r.tweet_nn_proba if nn_by_uid is None else nn_by_uid[r.uid]
            tweet = r.tweet_proba if nn_by_uid is None else tweet_score(weight, r.tweet_lgb_proba, tweet_nn)
        else:
            tweet = tweet_nn = np.nan
        rows[i] = fusion_row(
            r.rgcn_proba, r.has_tweets, tweet, r.tweet_lgb_proba, tweet_nn,
            r.n_tweets_in_shard, dict(zip(ctx_names, ctx_values[i])), ctx_names,
        )
    return predict_fused(model, names, rows)


def check_fusion(accounts, nn_by_uid):
    offline = accounts.fused_proba_offline.to_numpy()
    labels = accounts.label.to_numpy()

    stored_diff = np.abs(fusion_scores(accounts) - offline)
    print(f"      with stored module scores: mean abs diff {stored_diff.mean():.6f}, max {stored_diff.max():.6f}", flush=True)

    fused = fusion_scores(accounts, nn_by_uid)
    live_diff = np.abs(fused - offline)
    auc = roc_auc_score(labels, fused)
    rgcn_auc = roc_auc_score(labels, accounts.rgcn_proba)
    gate(
        "G3 fusion",
        live_diff.mean() < DRIFT_LIMIT and abs(auc - 0.778) < 0.005,
        f"mean abs diff {live_diff.mean():.6f} (limit {DRIFT_LIMIT}), max {live_diff.max():.6f}, "
        f"AUC {auc:.4f} (expected 0.778), RGCN alone {rgcn_auc:.4f} (expected 0.772)",
    )

    threshold = fused_threshold()
    predicted = (fused >= threshold).astype(int)
    macro_f1 = f1_score(labels, predicted, average="macro")
    accuracy = accuracy_score(labels, predicted)
    gate(
        "G4 fusion metrics",
        abs(macro_f1 - 0.704) < 0.005 and abs(accuracy - 0.751) < 0.005,
        f"threshold {threshold}: macro-F1 {macro_f1:.4f} (expected 0.704), accuracy {accuracy:.4f} (expected 0.751)",
    )


def check_nli(conversations, batch_size=32):
    threshold, source = nli_threshold()
    print(f"      NLI threshold {threshold} from {source}", flush=True)
    tokenizer, model, device = load_nli()

    # Length-sorted batches keep padding, and so CPU time, down. Order is restored below.
    order = np.argsort((conversations.premise.str.len() + conversations.hypothesis.str.len()).to_numpy())
    premises = conversations.premise.to_numpy()[order]
    hypotheses = conversations.hypothesis.to_numpy()[order]
    n = len(order)
    sorted_scores = np.empty(n, dtype=np.float64)
    started = time.time()
    for start in range(0, n, batch_size):
        stop = start + batch_size
        sorted_scores[start:stop] = score_nli(tokenizer, model, device, premises[start:stop], hypotheses[start:stop])
        if (start // batch_size) % 50 == 0:
            print(f"      NLI {min(stop, n)}/{n} pairs, {time.time() - started:.0f}s elapsed on {device}", flush=True)

    scores = np.empty(n, dtype=np.float64)
    scores[order] = sorted_scores
    predicted = (scores >= threshold).astype(int)
    macro_f1 = f1_score(conversations.label, predicted, average="macro")
    gate("G5 NLI", abs(macro_f1 - 0.88) < 0.01, f"threshold {threshold:.2f}: pair-level macro-F1 {macro_f1:.4f} (expected 0.88)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-nli", action="store_true", help="skip G5, the slow gate on CPU")
    args = parser.parse_args()

    accounts = pd.read_parquet(DATA_DIR / "demo_accounts.parquet")
    tweets = pd.read_parquet(DATA_DIR / "demo_tweets.parquet")
    conversations = pd.read_csv(DATA_DIR / "demo_conversations.csv")
    with np.load(DATA_DIR / "tweet_module_inputs.npz") as z:
        inputs = {k: z[k] for k in z.files}

    check_bundle(accounts, tweets, inputs, conversations)
    nn_by_uid = run_tweet_nets(accounts, inputs)
    check_fusion(accounts, nn_by_uid)
    if not args.skip_nli:
        check_nli(conversations)

    with open(DATA_DIR.parent / "verify_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    failed = [name for name, r in results.items() if not r["passed"]]
    print(f"\n{len(results) - len(failed)}/{len(results)} gates passed." + (f" Failed: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
