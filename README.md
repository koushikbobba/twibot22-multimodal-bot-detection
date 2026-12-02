# Real-Time Multimodal Social Bot Detection System

An end-to-end multimodal bot detection framework combining **Relational Graph Neural Networks (RGCN)**, **Tweet Behavioral & Attention Modeling**, and **Dialogue Contradiction Detection (RoBERTa NLI)** on **TwiBot-22** and **DECODE**, deployed over an **Apache Kafka** streaming pipeline backed by **PostgreSQL (`pgvector`)** and a live **Streamlit** dashboard.

> **Note:** Datasets (`data/`) and the 476 MB NLI weights (`models/nli/model.safetensors`) are excluded from Git due to size constraints. See [Getting Started](#getting-started) and [`models/nli/README.md`](models/nli/README.md).

---

## System Architecture

```
producer ──► [accounts] ──────► graph_worker ─┐
         │                  └─► text_worker ──┼─► [module_scores] ─┐
         └──► [conversations] ► nli_worker ─────► [nli_scores] ─────┴─► decision_worker ──► Postgres ◄── Streamlit Dashboard
```

**Final Decision Rule:** An account is flagged as a bot if `fused >= 0.35`, or if any linked conversation has contradiction probability `nli >= 0.94`.

| Module | Architecture | Role in Pipeline |
| :--- | :--- | :--- |
| **Graph Modality** | 2-layer **RGCN** (3 relations: following, followers, co-list; logit-adjusted loss) | Captures social network topology across 1M TwiBot-22 nodes |
| **Tweet Modality** | 15 **Gated-Attention MIL** PyTorch networks (5 folds × 3 seeds) + 5 **LightGBM** models | Scores tweet semantics (MiniLM embeddings) & 120 behavioral features |
| **Dialogue NLI** | Fine-tuned **RoBERTa** cross-encoder on DECODE dialogues | Detects persona drift & self-contradictions in conversations |
| **Cross-Modal Fusion** | Context-aware monotone **LightGBM** stacker | Combines RGCN + Tweet logits and handles graph-only (zero-tweet) accounts |

---

## Benchmark Results

Evaluated on the full **TwiBot-22** test split (`n = 100,000` accounts; `22,450` with tweets, `77,550` graph-only):

| Subset | Accounts | ROC-AUC | Accuracy | Macro-F1 | Bot Precision | Bot Recall | Human Recall |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Test Accounts** | 100,000 | **0.7778** | 75.13% | **0.7039** | 57.48% | 59.64% | 81.59% |
| **With Tweets** | 22,450 | 0.7493 | 78.39% | 0.6665 | 50.42% | 43.76% | 88.03% |
| **Graph-Only** | 77,550 | 0.7803 | 74.19% | 0.7072 | 58.62% | 62.80% | 79.46% |

- **RGCN alone:** ROC-AUC `0.7721` (seed-averaged); fusion improves overall ROC-AUC to `0.7778` (+0.0071 on tweet-bearing accounts via paired bootstrap).
- **DECODE NLI Contradiction Detection:** `0.8799` Macro-F1 and `93.4%` pair accuracy across `14,441` DECODE test pairs (`threshold = 0.94`).

---

## Repository Structure

```
.
├── pipeline/                   # Real-time Kafka workers, producer, orchestrator & dashboard
│   ├── common/                 # Shared config, Kafka IO, model loaders, stream joiner, DB adapter
│   ├── docker-compose.yml      # Apache Kafka 3.8.0 (KRaft mode)
│   ├── producer.py             # Replays test accounts and conversations into Kafka topics
│   ├── graph_worker.py         # RGCN graph score worker
│   ├── text_worker.py          # Tweet MIL + LightGBM ensemble worker
│   ├── nli_worker.py           # Live RoBERTa NLI contradiction worker
│   ├── decision_worker.py      # Joins scores, runs LightGBM fusion, writes to Postgres
│   ├── dashboard.py            # 5-tab Streamlit monitoring & live inference dashboard
│   ├── run_all.py              # Single-command launcher (Kafka + workers + replay + UI)
│   ├── verify.py               # Model verification gates (G1–G5)
│   └── batch_score.py          # Offline scoring across all 100k test accounts
├── db/                         # PostgreSQL + pgvector schema, SQLAlchemy models & repository
├── scripts/                    # Connection tests, DB checks & demo data reset utility
├── tests/                      # 226 automated tests (unit, DB, E2E Kafka, Playwright browser)
├── notebooks/                  # Training, preprocessing & evaluation notebooks (Google Colab)
│   ├── 01_graph_rgcn/          # Full-graph TwiBot-22 preprocessing & RGCN training
│   ├── 02_tweet_module/        # Tweet behavioral features, MiniLM embeddings & MIL+LGBM training
│   ├── 03_dialogue_nli/        # DECODE inspection, preprocessing, training & encoder ablation
│   ├── 04_fusion/              # Context-aware stacker & paired bootstrap evaluation
│   └── 05_analysis/            # ROUGE/BLEU overlap analysis & paper evidence verification
├── models/                     # Saved RGCN, Tweet MIL (15), Tweet LGBM (5) & Fusion checkpoints
├── results/                    # Training curves, ablations, confusion matrices & recomputed metrics
├── docs/                       # Detailed technical summary & IEEE conference paper (PDF + LaTeX)
├── .env.example                # Environment variable template
├── requirements.txt            # Production dependencies
└── requirements-dev.txt        # Test & browser automation dependencies
```

---

## Getting Started

### Prerequisites
- **Python 3.11**
- **Docker Desktop** (for Apache Kafka)
- **PostgreSQL 17 with `pgvector`** (e.g., Supabase)
- Dataset bundle (`data/demo_accounts.parquet`, `data/demo_tweets.parquet`, `data/demo_conversations.csv`, `data/tweet_module_inputs.npz`) and NLI weights (`models/nli/model.safetensors`, see [`models/nli/README.md`](models/nli/README.md))

### 1. Clone & Install
```powershell
git clone https://github.com/koushikbobba/twibot22-multimodal-bot-detection.git
cd twibot22-multimodal-bot-detection

python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

### 2. Configure Database
Copy `.env.example` to `.env` and fill in your Postgres/Supabase credentials:
```powershell
copy .env.example .env
```
Execute [`db/schema.sql`](db/schema.sql) in your Postgres SQL editor, then verify connectivity:
```powershell
.venv\Scripts\python scripts\test_connection.py
```

### 3. Run the Streaming Pipeline & Dashboard
```powershell
.venv\Scripts\python pipeline\run_all.py --limit 200
```
Open `http://localhost:8501` to view the live Streamlit dashboard.

To reset stored demo detections before re-running:
```powershell
.venv\Scripts\python scripts\reset_demo_data.py --yes
```

---

## Testing & Verification

```powershell
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m playwright install chromium

# Unit tests (no Kafka or DB required)
.venv\Scripts\python -m pytest -m "not db and not e2e and not browser"

# Integration, end-to-end & browser tests
.venv\Scripts\python -m pytest -m db
.venv\Scripts\python -m pytest -m e2e
.venv\Scripts\python -m pytest -m browser

# Verify model predictions against training metrics (Gates G1–G5)
.venv\Scripts\python pipeline\verify.py
```

---

## Documentation & Paper
- **Full Technical Summary:** [`docs/PROJECT_SUMMARY.md`](docs/PROJECT_SUMMARY.md)
- **Pipeline Guide & Troubleshooting:** [`pipeline/README.md`](pipeline/README.md)
- **Research Paper (IEEE):** [`docs/paper/ICRCICN2027_paper_FINAL.pdf`](docs/paper/ICRCICN2027_paper_FINAL.pdf)
