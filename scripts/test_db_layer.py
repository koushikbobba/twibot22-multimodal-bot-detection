"""End-to-end check of db/repository.py.

Requires db/schema.sql to have been applied. Uses negative IDs so it cannot
collide with real data, and deletes everything it created on the way out.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import repository as repo
from db.connection import get_session
from db.models import Account, EMBEDDING_DIM

ACCOUNT_A = -9001
ACCOUNT_B = -9002
TWEET_ID = -9101

now = datetime.now(timezone.utc)


def cleanup():
    # accounts cascade to edges, tweets, conversations, messages and detections.
    with get_session() as session:
        for account_id in (ACCOUNT_A, ACCOUNT_B):
            account = session.get(Account, account_id)
            if account is not None:
                session.delete(account)


def main():
    cleanup()
    checks = []

    def check(name, condition):
        checks.append((name, bool(condition)))
        print(f"  {'PASS' if condition else 'FAIL'} {name}")

    try:
        a = repo.upsert_account(ACCOUNT_A, features={"followers": 12}, label=1)
        repo.upsert_account(ACCOUNT_B, features={"followers": 8000}, label=0)
        check("upsert_account inserts", a.id == ACCOUNT_A and a.label == 1)

        updated = repo.upsert_account(ACCOUNT_A, features={"followers": 15})
        check("upsert_account updates", updated.features["followers"] == 15)
        check("get_account", repo.get_account(ACCOUNT_A).id == ACCOUNT_A)

        repo.insert_edge(ACCOUNT_A, ACCOUNT_B, "follow", now)
        edges = repo.get_edges_for_account(ACCOUNT_A)
        check("insert_edge / get_edges_for_account", len(edges) == 1)

        repo.insert_tweet(TWEET_ID, ACCOUNT_A, "hello world", now)
        check("insert_tweet / get_tweets_for_account", len(repo.get_tweets_for_account(ACCOUNT_A)) == 1)

        vector = [0.01] * EMBEDDING_DIM
        repo.set_tweet_embedding(TWEET_ID, vector)
        similar = repo.get_similar_tweets(vector, limit=5)
        check("set_tweet_embedding / get_similar_tweets", any(t.id == TWEET_ID for t in similar))

        conv = repo.get_or_create_conversation(ACCOUNT_A, ACCOUNT_B)
        reversed_conv = repo.get_or_create_conversation(ACCOUNT_B, ACCOUNT_A)
        check("get_or_create_conversation is order-independent", conv.id == reversed_conv.id)

        repo.insert_message(conv.id, ACCOUNT_A, "first", now)
        check("insert_message / get_messages_for_conversation", len(repo.get_messages_for_conversation(conv.id)) == 1)

        repo.insert_detection(ACCOUNT_A, rgcn_score=0.2, ai_text_score=0.3, fusion_score=0.9)
        latest = repo.insert_detection(
            ACCOUNT_A, fusion_score=0.1, nli_score=0.95, conversation_id=conv.id
        )
        check("insert_detection computes verdict", latest.final_verdict == 1)
        check("get_latest_detection", repo.get_latest_detection(ACCOUNT_A).id == latest.id)
        check("get_flagged_accounts", any(d.account_id == ACCOUNT_A for d in repo.get_flagged_accounts(1)))
    finally:
        cleanup()

    failures = sum(1 for _, ok in checks if not ok)
    print(f"\n{len(checks) - failures}/{len(checks)} passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
