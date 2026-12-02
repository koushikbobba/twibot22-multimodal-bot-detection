"""Model loaders and scoring code, shared by the workers, verify.py and batch_score.py."""

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as transformers_logging

from common.config import MODELS_DIR

BASE_FEATURES = [
    "logit_rgcn",
    "logit_tweet",
    "logit_tweet_lgb",
    "logit_tweet_nn",
    "has_tweets",
    "log_n_tweets",
]
N_MIL_MODELS = 15
NLI_MAX_LENGTH = 192


# Copied verbatim from training; state_dicts depend on this exact structure.
class TweetMIL(nn.Module):
    def __init__(self, d_emb, d_beh, h=128, drop=0.3, use_beh=True):
        super().__init__()
        self.use_beh = use_beh
        self.tw = nn.Sequential(nn.Linear(d_emb, h), nn.GELU(), nn.Dropout(drop))
        self.att_v, self.att_u, self.att_w = nn.Linear(h, 64), nn.Linear(h, 64), nn.Linear(64, 1)
        self.beh = nn.Sequential(nn.Linear(d_beh, 128), nn.GELU(), nn.Dropout(drop), nn.Linear(128, 64), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(3 * h + (64 if use_beh else 0), 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, E, M, B):
        H = self.tw(E.float())
        a = self.att_w(torch.tanh(self.att_v(H)) * torch.sigmoid(self.att_u(H))).squeeze(-1)
        a = torch.softmax(a.masked_fill(~M, -1e4), 1)
        att = (a.unsqueeze(-1) * H).sum(1)
        mean = (H * M.unsqueeze(-1)).sum(1) / M.sum(1, keepdim=True).clamp(min=1)
        mx = H.masked_fill(~M.unsqueeze(-1), -1e4).max(1).values
        z = [att, mean, mx] + ([self.beh(B)] if self.use_beh else [])
        return self.head(torch.cat(z, 1))


def load_mil_ensemble():
    paths = sorted((MODELS_DIR / "tweet_mil").glob("mil_seed*_fold*.pt"))
    if len(paths) != N_MIL_MODELS:
        raise RuntimeError(f"Expected {N_MIL_MODELS} tweet MIL models, found {len(paths)}")
    ensemble = []
    for path in paths:
        model = TweetMIL(384, 120, h=128, drop=0.3, use_beh=True)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        ensemble.append(model)
    return ensemble


@torch.no_grad()
def score_mil(ensemble, tweet_emb, mask, behaviour):
    """Mean bot probability over the ensemble for one batch of accounts."""
    E = torch.from_numpy(tweet_emb)
    M = torch.from_numpy(mask)
    B = torch.from_numpy(behaviour)
    probs = [torch.softmax(model(E, M, B), 1)[:, 1] for model in ensemble]
    return torch.stack(probs).mean(0).numpy().astype(np.float64)


def tweet_score(weight_lgb, tweet_lgb, tweet_nn):
    return weight_lgb * tweet_lgb + (1 - weight_lgb) * tweet_nn


def load_fusion():
    """Return (fitted model, full feature names, context column names)."""
    bundle = joblib.load(MODELS_DIR / "fusion_model.joblib")
    names = list(bundle["gb_feature_names"])
    if names[: len(BASE_FEATURES)] != BASE_FEATURES:
        raise RuntimeError(f"Unexpected fusion feature order: {names}")
    return bundle["fitted"]["m"], names, names[len(BASE_FEATURES) :]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fusion_row(rgcn, has_tweets, tweet, tweet_lgb, tweet_nn, n_tweets_in_shard, ctx, ctx_names):
    # NaN marks the missing modality; the stacker was trained with it.
    t = [logit(x) if has_tweets else np.nan for x in (tweet, tweet_lgb, tweet_nn)]
    # Training took the RGCN logit in float32; float64 can land across a tree split.
    logit_rgcn = logit(np.float32(rgcn))
    return np.array(
        [logit_rgcn, *t, float(has_tweets), np.log1p(n_tweets_in_shard), *[ctx[c] for c in ctx_names]],
        dtype=np.float64,
    )


def predict_fused(model, feature_names, rows):
    return model.predict_proba(pd.DataFrame(rows, columns=feature_names))[:, 1]


def load_nli():
    transformers_logging.disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(MODELS_DIR / "nli")
    model = AutoModelForSequenceClassification.from_pretrained(MODELS_DIR / "nli")
    if model.config.id2label[1] not in ("contradiction", "LABEL_1"):
        raise RuntimeError(f"Unexpected NLI label map: {model.config.id2label}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return tokenizer, model, device


@torch.no_grad()
def score_nli(tokenizer, model, device, premises, hypotheses):
    """Contradiction probability per pair. Premise first, hypothesis second."""
    encoded = tokenizer(
        list(premises),
        list(hypotheses),
        truncation=True,
        max_length=NLI_MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    ).to(device)
    return torch.softmax(model(**encoded).logits, 1)[:, 1].cpu().numpy().astype(np.float64)
