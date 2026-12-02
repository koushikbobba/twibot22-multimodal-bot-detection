"""Evaluation metrics from label/verdict counts, shared by the dashboard and batch_score."""


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _f1(precision, recall):
    if not precision or not recall:
        return 0.0 if precision is not None and recall is not None else None
    return 2 * precision * recall / (precision + recall)


def metrics_from_confusion(tp, fp, tn, fn):
    """Bot is the positive class. A metric with no data is None, never a misleading 0."""
    n = tp + fp + tn + fn
    bot_precision = _ratio(tp, tp + fp)
    bot_recall = _ratio(tp, tp + fn)
    human_precision = _ratio(tn, tn + fn)
    human_recall = _ratio(tn, tn + fp)
    bot_f1 = _f1(bot_precision, bot_recall)
    human_f1 = _f1(human_precision, human_recall)
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": _ratio(tp + tn, n),
        "balanced_accuracy": None if bot_recall is None or human_recall is None else (bot_recall + human_recall) / 2,
        "macro_f1": None if bot_f1 is None or human_f1 is None else (bot_f1 + human_f1) / 2,
        "bot_precision": bot_precision,
        "bot_recall": bot_recall,
        "human_precision": human_precision,
        "human_recall": human_recall,
    }


def _confusion(rows, verdict_key="verdict"):
    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for row in rows:
        label, verdict = row["label"], row.get(verdict_key)
        if label is None or verdict is None:
            continue
        key = ("t" if label == verdict else "f") + ("p" if verdict == 1 else "n")
        counts[key] += row["n"]
    return counts


def summarize_outcomes(rows):
    """Turn get_outcome_counts() rows into dashboard counters and metrics."""
    return {
        "processed": sum(r["n"] for r in rows),
        "bots": sum(r["n"] for r in rows if r["verdict"] == 1),
        "humans": sum(r["n"] for r in rows if r["verdict"] == 0),
        "undecided": sum(r["n"] for r in rows if r["verdict"] is None),
        "degraded": sum(r["n"] for r in rows if r["degraded"]),
        "unlabelled": sum(r["n"] for r in rows if r["label"] is None),
        "all": metrics_from_confusion(**_confusion(rows)),
        "stage1": metrics_from_confusion(**_confusion(rows, "stage1_verdict")),
        "with_tweets": metrics_from_confusion(**_confusion([r for r in rows if r["with_tweets"]])),
        "graph_only": metrics_from_confusion(**_confusion([r for r in rows if not r["with_tweets"]])),
    }


def rule_fired(fusion_score, nli_score, verdict, fused_threshold, nli_threshold):
    """Explain a verdict in words for the dashboard."""
    if verdict is None:
        return "undecided: no score available"
    fusion_hit = fusion_score is not None and fusion_score >= fused_threshold
    nli_hit = nli_score is not None and nli_score >= nli_threshold
    if verdict == 0:
        return "no rule fired: human"
    if fusion_hit and nli_hit:
        return "both: fusion and NLI"
    if fusion_hit:
        return "Stage 1: fusion score"
    if nli_hit:
        return "Stage 2: NLI contradiction"
    return "Stage 2: contradiction in an earlier conversation"
