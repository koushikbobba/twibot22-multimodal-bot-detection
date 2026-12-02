"""Adapts pipeline messages to the repository: id mapping, batching and retries."""

import json
import logging
import time
from datetime import datetime, timedelta, timezone

from sqlalchemy.exc import DataError, IntegrityError, InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from common.config import CONTEXT_COLUMNS, CONVERSATION_DETAILS_FILE

FLUSH_ROWS = 100
FLUSH_SECONDS = 1.0
MAX_ROWS_PER_FLUSH = 1000
TRANSIENT_ERRORS = (OperationalError, InterfaceError, PoolTimeoutError)
BAD_ROW_ERRORS = (IntegrityError, DataError, ValueError, TypeError, KeyError)

log = logging.getLogger("db_adapter")


def uid_to_id(uid):
    return int(uid[1:])


def id_to_uid(account_id):
    return f"u{account_id}"


def account_row(uid, label, has_tweets, context):
    """The accounts row the producer writes; label is only ever read for evaluation."""
    return {
        "id": uid_to_id(uid),
        "label": label,
        "features": {"has_tweets": bool(has_tweets), "source": "twibot22-test", **context},
    }


def message_texts(pairs):
    """Distinct utterances in speaking order: each premise, then the later hypothesis."""
    texts = []
    for pair in pairs:
        if pair["premise"] not in texts:
            texts.append(pair["premise"])
    for pair in pairs:
        if pair["hypothesis"] not in texts:
            texts.append(pair["hypothesis"])
    return texts


def repository_row(row):
    """Convert a join row to the shape save_detection_batch expects."""
    result = {
        "account_id": uid_to_id(row["uid"]),
        "rgcn_score": row["rgcn_score"],
        "ai_text_score": row["ai_text_score"],
        "fusion_score": row["fusion_score"],
        "nli_score": row["nli_score"],
        "final_verdict": row["final_verdict"],
    }
    if row.get("conversation_id") is not None:
        result["conversation_id"] = row["conversation_id"]
    conversation = row.get("conversation")
    if conversation is not None:
        # DECODE has no timestamps, so messages carry the replay time, spaced to keep order.
        base = datetime.now(timezone.utc)
        result["conversation"] = {
            "partner_id": uid_to_id(conversation["partner_uid"]),
            "messages": [
                {"text": body, "timestamp": base + timedelta(milliseconds=i)}
                for i, body in enumerate(message_texts(conversation["pairs"]))
            ],
        }
    return result


class DetectionWriter:
    """Buffers rows and writes them in batches, surviving database outages."""

    def __init__(self, repository, clock=time.monotonic, on_saved=None, max_backoff=30.0):
        self._repository = repository
        self._clock = clock
        self._on_saved = on_saved
        self._max_backoff = max_backoff
        self._rows = []
        self._oldest = None
        self._retry_at = 0.0
        self._backoff = 1.0
        self.inserted = 0
        self.skipped = 0
        self.rejected = 0

    def add(self, rows):
        if rows and not self._rows:
            self._oldest = self._clock()
        self._rows.extend(rows)

    @property
    def backlog(self):
        return len(self._rows)

    def due(self):
        if not self._rows or self._clock() < self._retry_at:
            return False
        return len(self._rows) >= FLUSH_ROWS or self._clock() - self._oldest >= FLUSH_SECONDS

    def flush(self):
        """Write up to one batch. Returns the rows now safely stored or finally rejected."""
        batch = self._rows[:MAX_ROWS_PER_FLUSH]
        if not batch:
            return []
        try:
            done = self._write(batch)
        except TRANSIENT_ERRORS as error:
            self._retry_at = self._clock() + self._backoff
            log.warning(
                "database unavailable, retrying in %.0fs with %d rows buffered: %s",
                self._backoff,
                len(self._rows),
                str(error).splitlines()[0],
            )
            self._backoff = min(self._backoff * 2, self._max_backoff)
            return []
        self._backoff = 1.0
        self._retry_at = 0.0
        self._rows = self._rows[len(batch) :]
        self._oldest = self._clock() if self._rows else None
        return done

    def _write(self, batch):
        try:
            result = self._repository.save_detection_batch([repository_row(row) for row in batch])
        except BAD_ROW_ERRORS as error:
            if len(batch) == 1:
                self.rejected += 1
                log.error("rejected row for %s: %s", batch[0].get("uid"), str(error).splitlines()[0])
                return batch
            # One bad row must not block the rest forever, so isolate it.
            done = []
            for row in batch:
                done.extend(self._write([row]))
            return done
        self.inserted += result["inserted"]
        self.skipped += result["skipped"]
        if self._on_saved:
            self._on_saved(batch, result["conversation_ids"])
        return batch


def lookup_stored_scores(repository, uids):
    """Return {uid: scores and context} for accounts already decided in the database."""
    ids = {uid_to_id(uid): uid for uid in uids}
    latest = repository.get_latest_detections(ids)
    accounts = repository.get_accounts(list(latest))
    stored = {uid: None for uid in uids}
    for account_id, detection in latest.items():
        features = accounts[account_id].features if account_id in accounts else None
        context = None
        has_tweets = None
        if features and all(column in features for column in CONTEXT_COLUMNS):
            context = {column: features[column] for column in CONTEXT_COLUMNS}
            has_tweets = bool(features.get("has_tweets"))
        stored[ids[account_id]] = {
            "rgcn_score": detection.rgcn_score,
            "ai_text_score": detection.ai_text_score,
            "fusion_score": detection.fusion_score,
            "nli_score": detection.nli_score,
            "conversation_id": detection.conversation_id,
            "has_tweets": has_tweets,
            "context": context,
        }
    return stored


def append_conversation_details(rows, conversation_ids, path=CONVERSATION_DETAILS_FILE):
    """Keep per-pair NLI scores, which have no database column, in a local file."""
    lines = []
    for row in rows:
        details = row.get("details")
        if not details or not row.get("conversation"):
            continue
        account_id = uid_to_id(row["uid"])
        partner_id = uid_to_id(row["conversation"]["partner_uid"])
        pair = (min(account_id, partner_id), max(account_id, partner_id))
        lines.append(
            json.dumps(
                {
                    "conversation_id": conversation_ids.get(pair),
                    "linked_uid": row["uid"],
                    "partner_uid": row["conversation"]["partner_uid"],
                    "nli_score": row["nli_score"],
                    "demo_pairing": True,
                    **details,
                },
                ensure_ascii=False,
            )
        )
    if lines:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def read_conversation_details(path=CONVERSATION_DETAILS_FILE):
    """Return {conversation id: details}; the last entry wins after a replay."""
    details = {}
    if not path.exists():
        return details
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if entry.get("conversation_id") is not None:
                details[entry["conversation_id"]] = entry
    return details
