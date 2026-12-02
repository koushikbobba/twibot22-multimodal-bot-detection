# Bot Detection Capstone (Team 195): Project Summary

Last updated 2026-11-02.

## Status

**The system works end to end and is ready to present.** Trained models run in a Kafka streaming
pipeline that writes results to Supabase Postgres and shows them live in a Streamlit dashboard.

- All 5 model verification gates pass, and the metrics match training.
- All 226 automated tests pass in their latest runs.
- The default 2000-account live replay passed with no errors, duplicate rows or degraded accounts.
- Detection quality is moderate: about 60% of bots are caught and about 18% of humans are wrongly
  flagged (see [Results](#results)).

The project is evaluated only on its own datasets (TwiBot-22 and DECODE). Scoring new real-world
accounts is out of scope.

## How the system works

```
producer ──► [accounts] ──► graph_worker ─┐
         │              └─► text_worker ──┼─► [module_scores] ─┐
         └──► [conversations] ──► nli_worker ──► [nli_scores] ─┴─► decision_worker ──► Postgres ◄── Streamlit dashboard
```

**Final rule:** an account is a bot if `fused >= 0.35`, or if a linked conversation has `nli >= 0.94`.

| Component | Role | How it runs |
|---|---|---|
| `producer.py` | Replays test accounts and DECODE conversations; labels and scores never enter Kafka | Live |
| `graph_worker.py` | RGCN graph score | Lookup, because the RGCN scores the whole graph in one pass |
| `text_worker.py` | Tweet score from 15 attention networks plus LightGBM | Networks live; LightGBM half is a lookup because its PCA step was not saved |
| `nli_worker.py` | Contradiction score: the highest probability across a conversation's pairs | Live |
| `decision_worker.py` | Joins scores, runs the LightGBM fusion model, applies the final rule, writes the database | Live |
| `dashboard.py` | Streamlit UI | Live |

**Technology:** Python 3.11, Apache Kafka 3.8.0 (KRaft mode, in Docker), Supabase Postgres 17 with
pgvector, SQLAlchemy, PyTorch (CPU), Transformers, LightGBM and Streamlit.

**Only Kafka is dockerised.** The workers and dashboard run directly on Windows from `.venv`.

## What was built

### Database (`db/`)
- A six-table schema: `accounts`, `edges`, `tweets`, `conversations`, `messages`, `detections`.
- `pgvector`, an HNSW index, CHECK constraints and a unique index on each unordered conversation pair.
- A data-access layer in `repository.py`, with batch writes because one query took about 365 ms to
  reach the Sydney-hosted database.
- The schema did not change when the pipeline was added.

### Pipeline (`pipeline/`)
- The producer, four workers and the decision logic.
- `run_all.py`, which starts Docker, Kafka, the workers, the replay and the dashboard with one command,
  restarts crashed workers and stops everything on Ctrl+C.
- `verify.py` for the model gates, and `batch_score.py` for offline scoring of all 100k accounts.

### Dashboard
| Tab | Shows |
|---|---|
| Live | Counters, latest detections, running metrics, confusion matrix |
| Account drill-down | Each module's score, which rule fired, detection history, tweets |
| Conversations | DECODE pairs and per-pair scores, always labelled as demo pairings |
| Try it | The NLI model running live on typed text |
| Offline evaluation | Full test-set metrics and training-time charts |

Streamlit was chosen over React + FastAPI because it runs the NLI model in-process, keeps the project
in one language, and adds no separate API layer.

### Data integrity
Kafka can deliver a message more than once, so every write is safe to repeat.

| Situation | Protection |
|---|---|
| Message redelivered after a crash | Rows already stored are skipped, compared against all of an account's history |
| Full replay or `--reset` | Row counts do not change, and the latest result stays latest |
| A replay delivers less than the first run did | A less complete row cannot replace a fuller one as the latest |
| Two writers at once | A Postgres advisory lock serialises detection and message batches |
| Detection arrives before its account row | Account, conversation, messages and detection are written in one transaction |
| Tweet score arrives after the 15-second timeout | A new row is appended and becomes the latest |
| Decision worker restarts | Offsets commit only after a row is stored; scores are restored from the database when needed |
| Database outage | Rows stay buffered with backoff, intake pauses at 5000 rows, and nothing is committed |
| Bad row or malformed message | It is isolated and logged, and the rest of the batch continues |

## Results

### Model verification (`verify.py`)
| Gate | Check | Result | Expected |
|---|---|---|---|
| G1 | Bundle shapes and columns | 29.44% bots | 29.4% |
| G2 | Live tweet networks vs training, 22,450 accounts | mean difference < 0.000001, max 0.00007 | mean < 0.01 |
| G3 | Fusion rebuilt for 100k accounts | AUC 0.7778, RGCN alone 0.7721 | 0.778 and 0.772 |
| G4 | Fusion at threshold 0.35 | macro-F1 0.7039, accuracy 0.7513 | 0.704 and 0.751 |
| G5 | NLI, 14,441 DECODE test pairs at threshold 0.94 | macro-F1 0.8799 | 0.88 |

### Full test set, Stage 1 (`results/batch_metrics.json`)
**These are the numbers to use in the report.**

| Accounts | n | AUC | Accuracy | Macro-F1 | Bot precision | Bot recall | Human recall |
|---|---|---|---|---|---|---|---|
| All | 100,000 | 0.7778 | 75.13% | 0.7039 | 57.48% | 59.64% | 81.59% |
| With tweets | 22,450 | 0.7493 | 78.39% | 0.6665 | 50.42% | 43.76% | 88.03% |
| Graph-only | 77,550 | 0.7803 | 74.19% | 0.7072 | 58.62% | 62.80% | 79.46% |

### How to read these results
- **Accuracy flatters the model.** Always answering "human" would score 70.56%, so macro-F1 and bot F1
  are better headline numbers. On accounts with tweets, 78.39% barely beats the 78.2% from always
  answering "human".
- **Against the benchmark file:** bot F1 is 0.585, slightly above the 0.575 listed for BotRGCN, while
  BotRGCN's accuracy of 79.7% is higher. These paper figures come from
  `results/rgcn_v3/comparison_with_benchmark.csv` and were not checked against the paper.
- **Tweets add little:** AUC is 0.7778 against 0.7721 for the graph alone. On accounts with tweets the
  gain is 0.0071 (95% CI 0.0036 to 0.0105), which is small but statistically real.
- **NLI's 0.88 measures contradiction detection on DECODE.** On human-bot conversations, training
  measured macro-F1 0.64 and AUC 0.79. It has no account-level result, because TwiBot-22 has no
  conversations.

### Live replay of 2000 accounts (2026-11-02)
| Check | Result |
|---|---|
| Accounts and conversations processed | 2000 of 2000, and 200 of 200 |
| Degraded accounts, pipeline errors, worker restarts | 0 |
| Duplicate rows in `detections`, `conversations`, `messages` | 0 |
| Fusion score vs offline, largest difference | 0.0000005 |
| Stage 1 accuracy and macro-F1 | 73.35% and 0.6875 |
| Final-rule accuracy and macro-F1 | 72.05% and 0.6795 |

The sample's Stage 1 result sits a little below the full-test numbers, which is normal for a subset.
The final-rule figures are lower because demo pairings flag unrelated accounts, so compare the "All,
Stage 1 only" dashboard row with the report.

**Timings on this machine (CPU only):**
- Startup from cold: about 1.5 minutes.
- Replay: about 2 min 45 s, averaging about 12 accounts per second instead of the configured 20.
  Each batch of account rows must reach the database first. Results are not affected.
- Dashboard: about 4 seconds to first load, then a refresh about every 2 to 3 seconds.

## Testing

| Tests | Count | File | Covers |
|---|---|---|---|
| Unit | 130 | `test_join.py`, `test_messages_and_workers.py`, `test_writer_and_metrics.py` | Score joining, verdict rule, encoding, data leakage, outage handling, metrics |
| Dashboard | 36 | `test_dashboard.py` | Every tab, bad input, database down |
| Real database | 39 | `test_repository_db.py` | Duplicates, concurrent writers, all-or-nothing batches |
| End to end | 9 | `test_e2e_pipeline.py` | Workers killed mid-run, database outage, full replay, malformed messages, Ctrl+C |
| Real browser | 12 | `test_browser.py` | The running dashboard in Chromium |
| **Total** | **226** | | |

```powershell
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m playwright install chromium
.venv\Scripts\python -m pytest -m "not db and not e2e and not browser"
.venv\Scripts\python -m pytest -m db
.venv\Scripts\python -m pytest -m e2e
.venv\Scripts\python -m pytest -m browser
```

The e2e tests refuse to run if the demo accounts are already in the database, so reset it first.

## Problems found and fixed

| Problem | Effect | Fix |
|---|---|---|
| Fusion used a `float64` RGCN logit; training used `float32` | One account's fusion score was 0.021 off | Compute it in `float32` |
| Supabase rounds doubles to 15 digits on read | Scores restored after a restart lost precision | Set `extra_float_digits = 3` on connect |
| A replay could store a less complete row | It could override a better "latest" result | Treat such rows as already covered |
| Windows console encoding could not print a progress bar | `run_all` never saw the NLI worker's `READY` and shut down | Tolerate any character, disable that bar |
| `run_all` restarted workers that were stopping normally | Stray restarts during shutdown | Check for a stop request first |
| `get_or_create_conversation` crashed on reversed pairs | Lookup failed for rows stored in the other order | Look up by `pair_low` and `pair_high` |
| `upsert_account` raced between writers | Possible insert failure | Use `ON CONFLICT` |
| Full-page refresh every 2 seconds | Would wipe "Try it" results and disturb a presenter | Refresh only the live panels |
| Demo pairings lowered the running accuracy | Live metrics looked worse than the model | Add an "All, Stage 1 only" row |
| `localhost` tried IPv6 first | 11-second Kafka connection delay and log noise | Force IPv4 in clients |

## Limits and decisions

- **Conversations are demo pairings.** TwiBot-22 has no conversations, so each DECODE dialogue is
  assigned to a replayed account. Stage-2 flags show the mechanism working and say nothing about that
  account.
- **`tweets` stays empty.** The demo data has no tweet ids or timestamps, and no data is invented, so
  the dashboard reads tweets from the parquet file.
- **`tweets.content_vector` is not written.** The column is 768-d and the embeddings are 384-d.
- **`messages.timestamp` holds replay time,** because DECODE has no timestamps.
- **Per-pair NLI scores have no column,** so they are kept in `runtime/conversation_details.jsonl`.
- **Dedup side effects:** an identical re-score adds no row, and repeated text from one sender in a
  conversation is stored once.
- **Not replayed live:** all 100k accounts, which would take well over an hour. `batch_score.py`
  covers the full set offline.
- **Settings:** the project keeps `POSTGRES_*` variables rather than `DATABASE_URL`, and `.env.example`
  is in the project root.
- **Docker Desktop's license was accepted automatically during install.** Check that its terms cover
  this project.

## How to run

**Before a demo:**
1. Open the Supabase project to make sure it is not paused.
2. If an earlier run left results, clear them, because replays skip duplicates and the dashboard would
   not change:
   ```powershell
   .venv\Scripts\python scripts\reset_demo_data.py --yes
   ```

**Start everything:**
```powershell
.venv\Scripts\python pipeline\run_all.py
```

Open http://localhost:8501, and press Ctrl+C in the terminal to stop.

| Purpose | Command |
|---|---|
| Quicker run | `.venv\Scripts\python pipeline\run_all.py --limit 200` |
| Model gates (about 10 minutes on CPU) | `.venv\Scripts\python pipeline\verify.py` |
| Score all 100k accounts offline | `.venv\Scripts\python pipeline\batch_score.py` |
| Check the database connection | `.venv\Scripts\python scripts\test_connection.py` |

More detail and troubleshooting are in [pipeline/README.md](pipeline/README.md).

## Folder map

| Path | Contents |
|---|---|
| `pipeline/` | Workers, dashboard, `run_all.py`, `verify.py`, `batch_score.py`, Kafka compose file, README |
| `pipeline/common/` | Shared config, Kafka I/O, join logic, DB adapter, model loaders, metrics |
| `db/` | Schema, connection, ORM models, repository |
| `tests/` | The automated test suite |
| `scripts/` | Connection and DB checks, demo data reset |
| `models/`, `results/` | The trained models, overall metrics and charts, including `results/batch_metrics.json` |
| `data/` | The dataset files (not tracked); per-account predictions in `results/` are also not tracked |
| `runtime/`, `test-artifacts/` | Generated logs, conversation details and screenshots (not tracked) |
| `.env` | Database credentials; never share or commit this file |
