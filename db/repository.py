"""Data-access layer.

Every SQL/ORM operation in the system goes through this module — Kafka
consumers, the API and the dashboard must not touch SQLAlchemy directly.
Returned objects are detached from their session, so they are safe to use
after the call returns.
"""

import json
import math
from datetime import datetime

from sqlalchemy import or_, select, text
from sqlalchemy.exc import IntegrityError, InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from db.connection import get_session
from db.models import Account, Conversation, Detection, Edge, Message, Tweet
from pipeline.decision import FUSION_THRESHOLD, decide_verdict

# What a caller can expect when the database is unreachable.
DATABASE_ERRORS = (OperationalError, InterfaceError, PoolTimeoutError)

# detections and messages have no natural unique index, so concurrent batch
# writers are serialised to keep their NOT EXISTS checks race-free.
_DETECTIONS_LOCK = 1950001
_MESSAGES_LOCK = 1950002


def _detach(session, obj):
    if obj is not None:
        session.refresh(obj)
        session.expunge(obj)
    return obj


def _detach_all(session, objs):
    session.expunge_all()
    return objs


def _optional_float(value):
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else value


def _optional_int(value):
    return None if value is None else int(value)


def _as_json(rows):
    return json.dumps(rows, allow_nan=False)


# ---------------------------------------------------------------------------
# accounts
# ---------------------------------------------------------------------------
def _upsert_accounts(session, accounts):
    """Insert or update accounts; a NULL field never erases a stored value."""
    merged = {}
    for account in accounts:
        account_id = int(account["id"])
        previous = merged.get(account_id, {})
        features = account.get("features")
        label = _optional_int(account.get("label"))
        merged[account_id] = {
            "id": account_id,
            "features": features if features is not None else previous.get("features"),
            "label": label if label is not None else previous.get("label"),
        }
    if not merged:
        return

    # Sorted ids give every writer the same row-lock order, so they cannot deadlock.
    rows = [merged[account_id] for account_id in sorted(merged)]
    session.execute(
        text(
            """
            INSERT INTO accounts (id, features, label)
            SELECT x.id, x.features, x.label
            FROM jsonb_to_recordset(CAST(:rows AS jsonb))
                AS x(id bigint, features jsonb, label smallint)
            ORDER BY x.id
            ON CONFLICT (id) DO UPDATE
            SET features = COALESCE(EXCLUDED.features, accounts.features),
                label = COALESCE(EXCLUDED.label, accounts.label)
            WHERE (accounts.features, accounts.label) IS DISTINCT FROM
                  (COALESCE(EXCLUDED.features, accounts.features),
                   COALESCE(EXCLUDED.label, accounts.label))
            """
        ),
        {"rows": _as_json(rows)},
    )


def upsert_account(account_id, features=None, label=None):
    with get_session() as session:
        _upsert_accounts(session, [{"id": account_id, "features": features, "label": label}])
        return _detach(session, session.get(Account, account_id))


def upsert_accounts_bulk(accounts):
    """accounts: iterable of {id, features, label}. Safe to replay."""
    accounts = list(accounts)
    with get_session() as session:
        _upsert_accounts(session, accounts)
    return len(accounts)


def get_account(account_id):
    with get_session() as session:
        return _detach(session, session.get(Account, account_id))


def get_accounts(account_ids):
    """Return {account_id: Account} in one query."""
    account_ids = [int(a) for a in account_ids]
    if not account_ids:
        return {}
    with get_session() as session:
        stmt = select(Account).where(Account.id.in_(account_ids))
        accounts = _detach_all(session, list(session.scalars(stmt)))
    return {a.id: a for a in accounts}


def delete_accounts(account_ids):
    """Delete accounts; foreign keys cascade to all their other rows."""
    account_ids = [int(a) for a in account_ids]
    if not account_ids:
        return 0
    with get_session() as session:
        result = session.execute(
            text("DELETE FROM accounts WHERE id = ANY(:ids)"), {"ids": account_ids}
        )
        return result.rowcount


def reset_demo_data():
    """Delete every replayed account (positive ids) and everything hanging off them."""
    with get_session() as session:
        return session.execute(text("DELETE FROM accounts WHERE id > 0")).rowcount


def count_rows():
    with get_session() as session:
        tables = ("accounts", "conversations", "messages", "detections", "tweets", "edges")
        return {t: session.execute(text(f"SELECT count(*) FROM {t}")).scalar() for t in tables}


# ---------------------------------------------------------------------------
# edges
# ---------------------------------------------------------------------------
def insert_edge(source_id, target_id, edge_type, timestamp):
    with get_session() as session:
        edge = Edge(
            source_id=source_id,
            target_id=target_id,
            edge_type=edge_type,
            timestamp=timestamp,
        )
        session.add(edge)
        session.flush()
        return _detach(session, edge)


def get_edges_for_account(account_id):
    with get_session() as session:
        stmt = select(Edge).where(
            or_(Edge.source_id == account_id, Edge.target_id == account_id)
        )
        return _detach_all(session, list(session.scalars(stmt)))


# ---------------------------------------------------------------------------
# tweets
# ---------------------------------------------------------------------------
def insert_tweet(tweet_id, account_id, text, timestamp):
    with get_session() as session:
        tweet = Tweet(id=tweet_id, account_id=account_id, text=text, timestamp=timestamp)
        session.add(tweet)
        session.flush()
        return _detach(session, tweet)


def get_tweets_for_account(account_id):
    with get_session() as session:
        stmt = select(Tweet).where(Tweet.account_id == account_id).order_by(Tweet.timestamp)
        return _detach_all(session, list(session.scalars(stmt)))


def set_tweet_embedding(tweet_id, content_vector):
    with get_session() as session:
        tweet = session.get(Tweet, tweet_id)
        if tweet is None:
            return None
        tweet.content_vector = content_vector
        session.flush()
        return _detach(session, tweet)


def get_similar_tweets(content_vector, limit=10):
    """Cosine-distance nearest neighbours, skipping unscored tweets."""
    with get_session() as session:
        stmt = (
            select(Tweet)
            .where(Tweet.content_vector.isnot(None))
            .order_by(Tweet.content_vector.cosine_distance(content_vector))
            .limit(limit)
        )
        return _detach_all(session, list(session.scalars(stmt)))


# ---------------------------------------------------------------------------
# conversations & messages
# ---------------------------------------------------------------------------
def _ordered_pair(a_id, b_id):
    a_id, b_id = int(a_id), int(b_id)
    if a_id == b_id:
        raise ValueError(f"A conversation needs two different accounts, got {a_id} twice")
    return min(a_id, b_id), max(a_id, b_id)


def get_or_create_conversation(a_id, b_id):
    """Order-independent: (A,B) and (B,A) resolve to the same row.

    The DB-level unique index on (pair_low, pair_high) is the real guard, and
    looking up by those columns also finds rows stored in either order.
    """
    low, high = _ordered_pair(a_id, b_id)
    stmt = select(Conversation).where(Conversation.pair_low == low, Conversation.pair_high == high)

    with get_session() as session:
        conversation = session.scalars(stmt).first()
        if conversation is not None:
            return _detach(session, conversation)

        conversation = Conversation(account_a_id=low, account_b_id=high)
        session.add(conversation)
        try:
            session.flush()
        except IntegrityError:
            session.rollback()
        else:
            return _detach(session, conversation)

    # Lost the race — the row now exists, read it back in a fresh session.
    with get_session() as session:
        return _detach(session, session.scalars(stmt).one())


def _get_or_create_conversations(session, pairs):
    """Return {(low, high): conversation id} for ordered account pairs."""
    pairs = sorted(set(pairs))
    if not pairs:
        return {}
    payload = _as_json([{"low": low, "high": high} for low, high in pairs])
    session.execute(
        text(
            """
            INSERT INTO conversations (account_a_id, account_b_id)
            SELECT x.low, x.high
            FROM jsonb_to_recordset(CAST(:rows AS jsonb)) AS x(low bigint, high bigint)
            ORDER BY x.low, x.high
            ON CONFLICT (pair_low, pair_high) DO NOTHING
            """
        ),
        {"rows": payload},
    )
    found = session.execute(
        text(
            """
            SELECT c.pair_low, c.pair_high, c.id
            FROM conversations c
            JOIN jsonb_to_recordset(CAST(:rows AS jsonb)) AS x(low bigint, high bigint)
              ON c.pair_low = x.low AND c.pair_high = x.high
            """
        ),
        {"rows": payload},
    )
    return {(low, high): conversation_id for low, high, conversation_id in found}


def _insert_messages(session, messages):
    """Insert messages, skipping any (conversation, sender, text) already stored."""
    unique = {}
    for message in messages:
        # Postgres text and jsonb cannot hold NUL characters.
        body = message["text"].replace("\x00", "")
        key = (message["conversation_id"], message["sender_id"], body)
        if key not in unique:
            timestamp = message["timestamp"]
            if isinstance(timestamp, datetime):
                timestamp = timestamp.isoformat()
            unique[key] = {
                "ord": len(unique),
                "conversation_id": message["conversation_id"],
                "sender_id": message["sender_id"],
                "text": body,
                "timestamp": timestamp,
            }
    if not unique:
        return 0

    session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _MESSAGES_LOCK})
    return session.execute(
        text(
            """
            INSERT INTO messages (conversation_id, sender_id, text, timestamp)
            SELECT x.conversation_id, x.sender_id, x.text, x.timestamp
            FROM jsonb_to_recordset(CAST(:rows AS jsonb)) AS x(
                ord int, conversation_id bigint, sender_id bigint, text text, timestamp timestamptz
            )
            WHERE NOT EXISTS (
                SELECT 1 FROM messages m
                WHERE m.conversation_id = x.conversation_id
                  AND m.sender_id = x.sender_id
                  AND m.text = x.text
            )
            ORDER BY x.ord
            """
        ),
        {"rows": _as_json(list(unique.values()))},
    ).rowcount


def insert_message(conversation_id, sender_id, text, timestamp):
    with get_session() as session:
        message = Message(
            conversation_id=conversation_id,
            sender_id=sender_id,
            text=text,
            timestamp=timestamp,
        )
        session.add(message)
        session.flush()
        return _detach(session, message)


def get_messages_for_conversation(conversation_id):
    with get_session() as session:
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.timestamp, Message.id)
        )
        return _detach_all(session, list(session.scalars(stmt)))


# ---------------------------------------------------------------------------
# detections — append-only
# ---------------------------------------------------------------------------
def insert_detection(
    account_id,
    rgcn_score=None,
    ai_text_score=None,
    fusion_score=None,
    nli_score=None,
    conversation_id=None,
    final_verdict=None,
):
    if final_verdict is None:
        final_verdict = decide_verdict(fusion_score, nli_score)

    with get_session() as session:
        detection = Detection(
            account_id=account_id,
            rgcn_score=rgcn_score,
            ai_text_score=ai_text_score,
            fusion_score=fusion_score,
            nli_score=nli_score,
            conversation_id=conversation_id,
            final_verdict=final_verdict,
        )
        session.add(detection)
        session.flush()
        return _detach(session, detection)


def _insert_detections(session, detections):
    """Append detections, skipping events already stored or covered by a fuller row.

    Comparing against all of an account's history, not only its latest row, stops a
    replay from re-appending an older or less complete event and making it "latest":
    a row missing its NLI score, or a graph-only row when the tweet score exists.
    """
    unique = {}
    for d in detections:
        row = {
            "account_id": int(d["account_id"]),
            "rgcn_score": _optional_float(d.get("rgcn_score")),
            "ai_text_score": _optional_float(d.get("ai_text_score")),
            "fusion_score": _optional_float(d.get("fusion_score")),
            "nli_score": _optional_float(d.get("nli_score")),
            "conversation_id": _optional_int(d.get("conversation_id")),
            "final_verdict": _optional_int(d.get("final_verdict")),
        }
        key = tuple(row.values())
        if key not in unique:
            unique[key] = {"ord": len(unique), **row}
    if not unique:
        return 0

    session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _DETECTIONS_LOCK})
    return session.execute(
        text(
            """
            INSERT INTO detections (account_id, rgcn_score, ai_text_score, fusion_score,
                                    nli_score, conversation_id, final_verdict)
            SELECT x.account_id, x.rgcn_score, x.ai_text_score, x.fusion_score,
                   x.nli_score, x.conversation_id, x.final_verdict
            FROM jsonb_to_recordset(CAST(:rows AS jsonb)) AS x(
                ord int, account_id bigint, rgcn_score double precision,
                ai_text_score double precision, fusion_score double precision,
                nli_score double precision, conversation_id bigint, final_verdict smallint
            )
            WHERE NOT EXISTS (
                SELECT 1 FROM detections d
                WHERE d.account_id = x.account_id
                  AND (
                    (
                      (x.rgcn_score IS NULL OR x.rgcn_score = d.rgcn_score)
                      AND (x.ai_text_score IS NULL OR x.ai_text_score = d.ai_text_score)
                      AND (x.fusion_score IS NULL OR x.fusion_score = d.fusion_score)
                      AND (x.nli_score IS NULL OR x.nli_score = d.nli_score)
                      AND (x.conversation_id IS NULL OR x.conversation_id = d.conversation_id)
                      AND (
                        d.final_verdict IS NOT DISTINCT FROM x.final_verdict
                        OR (x.rgcn_score IS NULL AND d.rgcn_score IS NOT NULL)
                        OR (x.ai_text_score IS NULL AND d.ai_text_score IS NOT NULL)
                        OR (x.fusion_score IS NULL AND d.fusion_score IS NOT NULL)
                        OR (x.nli_score IS NULL AND d.nli_score IS NOT NULL)
                      )
                    )
                    OR (
                      x.ai_text_score IS NULL
                      AND d.ai_text_score IS NOT NULL
                      AND x.rgcn_score = d.rgcn_score
                      AND (x.nli_score IS NULL OR x.nli_score = d.nli_score)
                    )
                  )
            )
            ORDER BY x.ord
            """
        ),
        {"rows": _as_json(list(unique.values()))},
    ).rowcount


def save_detection_batch(rows):
    """Atomically store a batch of scoring events. Safe to replay.

    Each row holds the detections columns plus an optional
    conversation = {partner_id, messages: [{text, timestamp}]}. Accounts are
    created if missing, so a detection can never fail its foreign key because it
    overtook the producer's account write. Returns inserted/skipped counts and
    the {(low, high): conversation id} map.
    """
    rows = list(rows)
    if not rows:
        return {"inserted": 0, "skipped": 0, "conversation_ids": {}}

    pair_by_row = []
    account_ids = set()
    for row in rows:
        account_ids.add(int(row["account_id"]))
        conversation = row.get("conversation")
        if conversation is None:
            pair_by_row.append(None)
        else:
            account_ids.add(int(conversation["partner_id"]))
            pair_by_row.append(_ordered_pair(row["account_id"], conversation["partner_id"]))

    with get_session() as session:
        _upsert_accounts(session, [{"id": account_id} for account_id in account_ids])
        conversation_ids = _get_or_create_conversations(session, [p for p in pair_by_row if p])

        messages = []
        detections = []
        for row, pair in zip(rows, pair_by_row):
            detection = dict(row)
            conversation = detection.pop("conversation", None)
            if pair is not None:
                detection["conversation_id"] = conversation_ids[pair]
                messages.extend(
                    {
                        "conversation_id": conversation_ids[pair],
                        "sender_id": int(row["account_id"]),
                        "text": message["text"],
                        "timestamp": message["timestamp"],
                    }
                    for message in conversation.get("messages", [])
                )
            detections.append(detection)

        _insert_messages(session, messages)
        inserted = _insert_detections(session, detections)

    return {
        "inserted": inserted,
        "skipped": len(rows) - inserted,
        "conversation_ids": conversation_ids,
    }


def get_latest_detection(account_id):
    with get_session() as session:
        stmt = (
            select(Detection)
            .where(Detection.account_id == account_id)
            .order_by(Detection.timestamp.desc(), Detection.id.desc())
            .limit(1)
        )
        return _detach(session, session.scalars(stmt).first())


def get_latest_detections(account_ids):
    """Return {account_id: newest Detection} in one query."""
    account_ids = [int(a) for a in account_ids]
    if not account_ids:
        return {}
    with get_session() as session:
        stmt = (
            select(Detection)
            .where(Detection.account_id.in_(account_ids))
            .distinct(Detection.account_id)
            .order_by(Detection.account_id, Detection.timestamp.desc(), Detection.id.desc())
        )
        detections = _detach_all(session, list(session.scalars(stmt)))
    return {d.account_id: d for d in detections}


def get_flagged_accounts(verdict=1):
    with get_session() as session:
        stmt = (
            select(Detection)
            .where(Detection.final_verdict == verdict)
            .order_by(Detection.timestamp.desc())
        )
        return _detach_all(session, list(session.scalars(stmt)))


# ---------------------------------------------------------------------------
# dashboard reads — aggregates and bounded lists, never whole tables
# ---------------------------------------------------------------------------
def _rows_as_dicts(result):
    return [dict(row) for row in result.mappings()]


_OUTCOME_COUNTS_SQL = text(
    """
    WITH latest AS (
        SELECT DISTINCT ON (d.account_id)
               d.account_id, d.final_verdict, d.rgcn_score, d.ai_text_score, d.fusion_score
        FROM detections d
        WHERE d.account_id > 0
        ORDER BY d.account_id, d.timestamp DESC, d.id DESC
    )
    SELECT a.label,
           l.final_verdict AS verdict,
           COALESCE(CAST(a.features->>'has_tweets' AS boolean), false) AS with_tweets,
           COALESCE(CAST(a.features->>'has_tweets' AS boolean), false)
               AND l.ai_text_score IS NULL
               AND l.rgcn_score IS NOT NULL AS degraded,
           CASE WHEN l.fusion_score IS NULL THEN NULL
                WHEN l.fusion_score >= :fused_threshold THEN 1
                ELSE 0 END AS stage1_verdict,
           count(*) AS n
    FROM latest l
    JOIN accounts a ON a.id = l.account_id
    GROUP BY 1, 2, 3, 4, 5
    """
)
_THROUGHPUT_SQL = text(
    """
    SELECT count(*) FROM detections
    WHERE timestamp > now() - make_interval(secs => :window) AND account_id > 0
    """
)
_RECENT_DETECTIONS_SQL = text(
    """
    SELECT d.id, d.account_id, d.rgcn_score, d.ai_text_score, d.fusion_score,
           d.nli_score, d.conversation_id, d.final_verdict, d.timestamp, a.label,
           COALESCE(CAST(a.features->>'has_tweets' AS boolean), false) AS with_tweets
    FROM detections d
    JOIN accounts a ON a.id = d.account_id
    WHERE d.account_id > 0
    ORDER BY d.timestamp DESC, d.id DESC
    LIMIT :limit
    """
)


def get_outcome_counts(fused_threshold=FUSION_THRESHOLD):
    """Latest verdict per account, grouped by label, verdict, modality and Stage-1 verdict."""
    with get_session() as session:
        return _rows_as_dicts(session.execute(_OUTCOME_COUNTS_SQL, {"fused_threshold": fused_threshold}))


def get_throughput(window_seconds=10):
    """Detection rows per second over the last window, by database time."""
    with get_session() as session:
        return session.execute(_THROUGHPUT_SQL, {"window": window_seconds}).scalar() / window_seconds


def get_live_snapshot(window_seconds=10, limit=25, fused_threshold=FUSION_THRESHOLD):
    """Everything the live panel needs, over one connection to limit round trips."""
    with get_session() as session:
        outcomes = _rows_as_dicts(session.execute(_OUTCOME_COUNTS_SQL, {"fused_threshold": fused_threshold}))
        count = session.execute(_THROUGHPUT_SQL, {"window": window_seconds}).scalar()
        recent = _rows_as_dicts(session.execute(_RECENT_DETECTIONS_SQL, {"limit": limit}))
    return {"outcomes": outcomes, "throughput": count / window_seconds, "recent": recent}


def get_recent_detections(limit=25):
    with get_session() as session:
        return _rows_as_dicts(session.execute(_RECENT_DETECTIONS_SQL, {"limit": limit}))


def get_detection_history(account_id, limit=50):
    with get_session() as session:
        return _rows_as_dicts(
            session.execute(
                text(
                    """
                    SELECT id, rgcn_score, ai_text_score, fusion_score, nli_score,
                           conversation_id, final_verdict, timestamp
                    FROM detections
                    WHERE account_id = :account_id
                    ORDER BY timestamp DESC, id DESC
                    LIMIT :limit
                    """
                ),
                {"account_id": int(account_id), "limit": limit},
            )
        )


def get_recent_conversations(limit=25):
    """Newest conversations with the NLI score recorded for each."""
    with get_session() as session:
        return _rows_as_dicts(
            session.execute(
                text(
                    """
                    SELECT c.id, c.pair_low, c.pair_high, c.started_at,
                           d.account_id AS linked_account_id, d.nli_score, d.final_verdict
                    FROM conversations c
                    LEFT JOIN LATERAL (
                        SELECT account_id, nli_score, final_verdict
                        FROM detections
                        WHERE conversation_id = c.id
                        ORDER BY timestamp DESC, id DESC
                        LIMIT 1
                    ) d ON true
                    WHERE c.pair_low > 0
                    ORDER BY c.started_at DESC, c.id DESC
                    LIMIT :limit
                    """
                ),
                {"limit": limit},
            )
        )
