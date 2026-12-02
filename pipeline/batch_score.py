"""Scores all 100k test accounts offline with the live model code; writes the report metrics."""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.config import DATA_DIR, MODELS_DIR, RESULTS_DIR, fused_threshold
from common.metrics import metrics_from_confusion
from verify import fusion_scores, score_tweet_accounts


def split_metrics(labels, scores, threshold):
    predicted = scores >= threshold
    metrics = metrics_from_confusion(
        tp=int((predicted & (labels == 1)).sum()),
        fp=int((predicted & (labels == 0)).sum()),
        tn=int((~predicted & (labels == 0)).sum()),
        fn=int((~predicted & (labels == 1)).sum()),
    )
    metrics["auc"] = float(roc_auc_score(labels, scores))
    return metrics


def main():
    accounts = pd.read_parquet(DATA_DIR / "demo_accounts.parquet")
    with np.load(DATA_DIR / "tweet_module_inputs.npz") as z:
        inputs = {k: z[k] for k in z.files}

    fused = fusion_scores(accounts, score_tweet_accounts(inputs))
    threshold = fused_threshold()
    labels = accounts.label.to_numpy()
    has_tweets = accounts.has_tweets.to_numpy()

    splits = {
        "all": split_metrics(labels, fused, threshold),
        "with tweets": split_metrics(labels[has_tweets], fused[has_tweets], threshold),
        "graph-only": split_metrics(labels[~has_tweets], fused[~has_tweets], threshold),
    }
    with open(MODELS_DIR / "fusion_config.json", encoding="utf-8") as f:
        training = json.load(f)["test_chosen"]

    report = {
        "threshold": threshold,
        "scope": "Stage 1 only. NLI runs on DECODE dialogues, which TwiBot-22 accounts do not have.",
        "live_components": "tweet attention networks, fusion",
        "batch_components": "RGCN graph scores, LightGBM half of the tweet module",
        "splits": splits,
        "training_time": training,
    }
    output = RESULTS_DIR / "batch_metrics.json"
    with open(output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    for name, values in splits.items():
        print(
            f"{name:12s} n={values['n']:6d} AUC={values['auc']:.4f} accuracy={values['accuracy']:.4f} "
            f"macro-F1={values['macro_f1']:.4f} bot recall={values['bot_recall']:.4f} "
            f"human recall={values['human_recall']:.4f}"
        )
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
