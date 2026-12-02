# Real-time bot detection pipeline (Team 195)

A multi-modal Twitter bot detector trained on TwiBot-22, running as a Kafka streaming pipeline
that writes to Postgres (Supabase) and reports live in a Streamlit dashboard.

```
producer ──► [accounts] ──► graph_worker ─┐
         │              └─► text_worker ──┼─► [module_scores] ─┐
         └──► [conversations] ──► nli_worker ──► [nli_scores] ─┴─► decision_worker ──► Postgres ◄── Streamlit dashboard
```

**Final rule:** an account is a bot if `fused >= 0.35`, or if a linked conversation has `nli >= 0.94`.

## What runs live and what comes from a batch store

| Component | How it runs | Why |
|---|---|---|
| Tweet attention networks (15 models) | **Live** on each account | Inputs are precomputed embeddings and behaviour features, kept in a feature store |
| Fusion (LightGBM stacker) | **Live** on each account | |
| NLI contradiction model | **Live** on each conversation, and on typed text in the dashboard | |
| RGCN graph score | Batch store | The RGCN is transductive: it scores all 1M accounts in one pass over the whole graph and cannot score a single new node. In production this would be a batch-refreshed score |
| LightGBM half of the tweet module | Batch store | Its PCA preprocessing was not saved, so it cannot be recomputed live |

Labels and precomputed scores never travel through Kafka. Each worker looks up its own inputs by
`uid`, and labels are read only to evaluate results on the dashboard.

### Conversations are demo pairings

TwiBot-22 has no conversations, and DECODE dialogues were not written by TwiBot-22 accounts. To
demonstrate the Stage-2 rule, each replayed dialogue is assigned to one replayed account
(deterministic, seed 42). The dashboard labels these *DECODE dialogue (demo pairing)*. They are
never that account's real conversation, so **Stage-2 flags in the live demo show the mechanism
working and are not evidence about those accounts**. For the same reason the 100k evaluation
measures Stage 1 only.

## Run it

Needs Windows, macOS or Linux with Python 3.11 and Docker Desktop. The dataset files are not in the
repository, so get them from the team and put them in `data/` first.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        (then fill in your Supabase details)
```

Apply `db/schema.sql` once in the Supabase SQL editor, then:

```
python pipeline/verify.py     # gates G1-G5; about 10 minutes on CPU, --skip-nli for 1 minute
python pipeline/run_all.py    # Kafka, workers, replay and dashboard at http://localhost:8501
```

Press Ctrl+C to stop everything cleanly.

| Common options for `run_all.py` | |
|---|---|
| `--limit 200` | Replay fewer accounts (default 2000; `0` means all 100k) |
| `--rate 50 --conv-rate 5` | Replay faster |
| `--only-with-tweets` | Replay only accounts that have tweets |
| `--no-producer` | Start everything except the replay |
| `--reset` | Workers reprocess all of Kafka from the start |

**Before a repeat demo, clear the old results:**

```
python scripts/reset_demo_data.py --yes
```

Re-running without this is safe, but duplicates are skipped, so the dashboard will not change. That
is the dedup working, not a fault.

`python pipeline/batch_score.py` scores all 100k accounts offline with the same model code and
writes `results/batch_metrics.json`, which is the number to use in the report.

## Results

Verification gates (`python pipeline/verify.py`), all passing:

| Gate | Check | Result | Expected |
|---|---|---|---|
| G1 | Bundle shapes and columns | 29.44% bots | 29.4% |
| G2 | Live tweet networks vs training, 22,450 accounts | mean difference < 0.000001, max 0.00007 | mean < 0.01 |
| G3 | Fusion rebuilt for 100k accounts | AUC 0.7778, RGCN alone 0.7721, max difference 0.0033 | 0.778 and 0.772 |
| G4 | Fusion at threshold 0.35 | macro-F1 0.7039, accuracy 0.7513 | 0.704 and 0.751 |
| G5 | NLI, 14,441 DECODE test pairs at threshold 0.94 | pair-level macro-F1 0.8799 | 0.88 |

Full test set (`batch_score.py`, Stage 1):

| Accounts | n | AUC | Accuracy | Macro-F1 | Bot recall | Human recall |
|---|---|---|---|---|---|---|
| All | 100,000 | 0.7778 | 75.13% | 0.7039 | 59.64% | 81.59% |
| With tweets | 22,450 | 0.7493 | 78.39% | 0.6665 | 43.76% | 88.03% |
| Graph-only | 77,550 | 0.7803 | 74.19% | 0.7072 | 62.80% | 79.46% |

**Reading these honestly:**
- Fusion adds little over the graph alone: AUC 0.7778 against 0.7721 on all accounts, or a 0.0071
  gain (95% CI 0.0036 to 0.0105) on accounts with tweets. It is small but statistically real.
- G5's 0.88 measures contradiction detection on DECODE. On human-bot conversations, the closest
  thing to the real task, training measured macro-F1 0.64 and AUC 0.79.
- The live demo replays a subset, so its running metrics will wander around the full-set numbers.
- Stage-2 flags on demo pairings say nothing about the paired account, so they lower the dashboard's
  "All, final rule" accuracy. Compare the "All, Stage 1 only" row with the numbers above.

## Data integrity

The schema is unchanged. Kafka delivers at least once, so every write is safe to repeat:

| Situation | Protection |
|---|---|
| Message redelivered after a crash | Duplicate detections and messages are skipped by comparing all of an account's history |
| Full replay, or `--reset` | Same check, so row counts do not change and the latest result stays latest |
| A replay delivers less than the first run did | A row missing its NLI score, or a graph-only row when a tweet score exists, is treated as already covered and cannot become "latest" |
| Two writers at once | A Postgres advisory lock serialises detection and message batches |
| Conversation seen as (A,B) and (B,A) | The existing unique index on `pair_low, pair_high` |
| Detection overtakes its account row | Account, conversation, messages and detection are written in one transaction |
| Tweet score arrives after the timeout | A new row is appended and becomes the latest; the graph-only row stays in the history |
| Decision worker restarts | Offsets commit only after a row is stored; scores are restored from the database when needed |
| Database outage | Rows stay buffered with exponential backoff, intake pauses at 5000 rows, and nothing is committed |
| One bad row or message | Bad rows are isolated and logged; malformed messages are skipped and logged |

Things the schema cannot hold are handled like this:
- `tweets` needs a tweet id and timestamp that the demo data does not have, and no data is invented,
  so the table stays empty and the dashboard reads tweets from the parquet file.
- `tweets.content_vector` is 768-d and our embeddings are 384-d, so it is not written.
- `messages.timestamp` holds the replay time, because DECODE has no timestamps.
- Per-pair NLI scores have no column, so they are kept in `runtime/conversation_details.jsonl`.
- `degraded` has no column: it is derived as "has tweets, RGCN score present, tweet score missing".

## Tests

```
pip install -r requirements-dev.txt
python -m playwright install chromium

pytest -m "not db and not e2e and not browser"   # fast, needs nothing running
pytest -m db                                     # real database; uses negative ids and removes them
pytest -m e2e                                    # real Kafka, models and database; about 15 minutes
pytest -m browser                                # real dashboard in Chromium
```

The e2e tests kill workers mid-run, simulate a database outage, replay everything, inject malformed
messages, and check every result against the offline scores. They refuse to run if the demo accounts
are already in the database, so run `scripts/reset_demo_data.py --yes` first.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Cannot reach the database` or `tenant/user not found` | The free Supabase project pauses when idle. Restore it in the dashboard |
| Dashboard does not change on a re-run | Duplicates are being skipped. Run `scripts/reset_demo_data.py --yes` |
| `error getting credentials` during `docker compose` | The shell started before Docker was installed. Open a new terminal; `run_all.py` handles this itself |
| Workers receive nothing | Their consumer group already finished. Use `--reset`, or replay more |
| Many accounts marked degraded | `text_worker` is behind or down. They are corrected automatically when its scores arrive |
