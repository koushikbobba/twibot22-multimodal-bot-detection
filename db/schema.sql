-- Bot Detection System — PostgreSQL schema (Supabase)
-- Idempotent: safe to run more than once against the same database.

CREATE EXTENSION IF NOT EXISTS vector;

-- ---------------------------------------------------------------------------
-- accounts
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS accounts (
    id              BIGINT PRIMARY KEY,
    features        JSONB,                      -- account-level feature vector used by RGCN / AI-text model
    label           SMALLINT,                   -- ground truth if known: 0 = human, 1 = bot, NULL = unknown
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- edges — directed interaction graph, kept as a temporal log
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS edges (
    id              BIGSERIAL PRIMARY KEY,
    source_id       BIGINT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    target_id       BIGINT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    edge_type       TEXT NOT NULL,              -- 'follow', 'reply', 'retweet', 'mention'
    timestamp       TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);
CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);
CREATE INDEX IF NOT EXISTS idx_edges_type   ON edges(edge_type);

-- ---------------------------------------------------------------------------
-- tweets — text + 768-d embedding from the fine-tuned RoBERTa-base v11 classifier
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tweets (
    id              BIGINT PRIMARY KEY,
    account_id      BIGINT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    text            TEXT NOT NULL,
    timestamp       TIMESTAMPTZ NOT NULL,
    -- Pooled/CLS output of the AI-text classifier, reused as the embedding —
    -- no separate encoder. NULL until the LLM-detection module has scored it.
    content_vector  vector(768)
);

ALTER TABLE tweets ADD COLUMN IF NOT EXISTS content_vector vector(768);

CREATE INDEX IF NOT EXISTS idx_tweets_account   ON tweets(account_id);
CREATE INDEX IF NOT EXISTS idx_tweets_timestamp ON tweets(timestamp);
CREATE INDEX IF NOT EXISTS idx_tweets_content_vector ON tweets
    USING hnsw (content_vector vector_cosine_ops);

-- ---------------------------------------------------------------------------
-- conversations — unordered pair of accounts that exchanged messages
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS conversations (
    id              BIGSERIAL PRIMARY KEY,
    account_a_id    BIGINT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    account_b_id    BIGINT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (account_a_id <> account_b_id)
);

CREATE INDEX IF NOT EXISTS idx_conversations_a ON conversations(account_a_id);
CREATE INDEX IF NOT EXISTS idx_conversations_b ON conversations(account_b_id);

-- ---------------------------------------------------------------------------
-- messages
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS messages (
    id              BIGSERIAL PRIMARY KEY,
    conversation_id BIGINT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    sender_id       BIGINT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    text            TEXT NOT NULL,
    timestamp       TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id);
CREATE INDEX IF NOT EXISTS idx_messages_sender       ON messages(sender_id);

-- ---------------------------------------------------------------------------
-- detections — append-only score history, one row per scoring event
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS detections (
    id              BIGSERIAL PRIMARY KEY,
    account_id      BIGINT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    rgcn_score      DOUBLE PRECISION,
    ai_text_score   DOUBLE PRECISION,
    fusion_score    DOUBLE PRECISION,           -- combined RGCN + AI-text output
    nli_score       DOUBLE PRECISION,           -- independent NLI conversation-consistency score
    conversation_id BIGINT REFERENCES conversations(id) ON DELETE SET NULL,
    final_verdict   SMALLINT,                   -- 0 = human, 1 = bot
    timestamp       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_detections_account      ON detections(account_id);
CREATE INDEX IF NOT EXISTS idx_detections_timestamp    ON detections(timestamp);
CREATE INDEX IF NOT EXISTS idx_detections_conversation ON detections(conversation_id);

-- ---------------------------------------------------------------------------
-- Integrity hardening
-- ---------------------------------------------------------------------------

-- Constrain label / verdict to their only valid values (0 = human, 1 = bot).
-- Postgres has no ADD CONSTRAINT IF NOT EXISTS, so guard with a DO block.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'chk_accounts_label') THEN
        ALTER TABLE accounts ADD CONSTRAINT chk_accounts_label
            CHECK (label IS NULL OR label IN (0, 1));
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'chk_detections_verdict') THEN
        ALTER TABLE detections ADD CONSTRAINT chk_detections_verdict
            CHECK (final_verdict IS NULL OR final_verdict IN (0, 1));
    END IF;
END
$$;

-- One conversation row per unordered account pair, enforced at the DB level.
-- get_or_create_conversation() sorts (a,b) in Python, but that is not
-- concurrency-safe: two workers inserting the same pair at once would both
-- succeed. These generated columns make (A,B) and (B,A) collide on one row.
ALTER TABLE conversations
    ADD COLUMN IF NOT EXISTS pair_low  BIGINT GENERATED ALWAYS AS (LEAST(account_a_id, account_b_id))    STORED,
    ADD COLUMN IF NOT EXISTS pair_high BIGINT GENERATED ALWAYS AS (GREATEST(account_a_id, account_b_id)) STORED;

CREATE UNIQUE INDEX IF NOT EXISTS uq_conversations_pair
    ON conversations (pair_low, pair_high);

-- OPTIONAL: uncomment if edges should be a distinct set rather than a temporal
-- log (the current design allows the same edge to recur over time).
-- CREATE UNIQUE INDEX IF NOT EXISTS uq_edges_natural
--     ON edges (source_id, target_id, edge_type, timestamp);

-- OPTIONAL: uncomment to lock edge_type to the four documented relations.
-- Left off so new relation types can be added without a migration.
-- ALTER TABLE edges ADD CONSTRAINT chk_edges_type
--     CHECK (edge_type IN ('follow','reply','retweet','mention'));

-- Note: `detections` is intentionally append-only — never updated in place, so
-- an account's score history is preserved. Do not add an upsert/unique guard;
-- get_latest_detection() reads the newest row.
