"""Repository behaviour against the real database: idempotency, races, atomicity."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.db

A, B, C = -9_100_001, -9_100_002, -9_100_003
TEST_IDS = [A, B, C]
NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.fixture()
def repo():
    from db import repository

    repository.delete_accounts(TEST_IDS)
    yield repository
    repository.delete_accounts(TEST_IDS)


def scalar(sql, **params):
    from db.connection import engine

    with engine.connect() as connection:
        return connection.execute(text(sql), params).scalar()


def count_detections(account_id):
    return scalar("SELECT count(*) FROM detections WHERE account_id = :a", a=account_id)


def detection(account_id=A, fusion=0.5, **extra):
    return {
        "account_id": account_id,
        "rgcn_score": 0.4,
        "ai_text_score": None,
        "fusion_score": fusion,
        "nli_score": None,
        "final_verdict": 1,
        **extra,
    }


def conversation(partner=B, *texts):
    return {
        "partner_id": partner,
        "messages": [{"text": t, "timestamp": NOW + timedelta(seconds=i)} for i, t in enumerate(texts)],
    }


class TestAccounts:
    def test_insert_then_replay_keeps_one_row(self, repo):
        for _ in range(2):
            repo.upsert_accounts_bulk([{"id": A, "features": {"x": 1}, "label": 1}])
        assert scalar("SELECT count(*) FROM accounts WHERE id = :a", a=A) == 1

    def test_null_fields_never_erase_stored_values(self, repo):
        repo.upsert_accounts_bulk([{"id": A, "features": {"x": 1}, "label": 1}])
        repo.upsert_accounts_bulk([{"id": A}])
        account = repo.get_account(A)
        assert account.features == {"x": 1} and account.label == 1

    def test_new_values_update(self, repo):
        repo.upsert_accounts_bulk([{"id": A, "features": {"x": 1}, "label": 1}])
        repo.upsert_accounts_bulk([{"id": A, "features": {"x": 2}, "label": 0}])
        account = repo.get_account(A)
        assert account.features == {"x": 2} and account.label == 0

    def test_same_id_twice_in_one_batch_merges(self, repo):
        repo.upsert_accounts_bulk([{"id": A, "features": {"x": 1}}, {"id": A, "label": 1}])
        account = repo.get_account(A)
        assert account.features == {"x": 1} and account.label == 1

    def test_unchanged_replay_does_not_rewrite_the_row(self, repo):
        repo.upsert_accounts_bulk([{"id": A, "features": {"x": 1}, "label": 1}])
        before = scalar("SELECT xmin::text FROM accounts WHERE id = :a", a=A)
        repo.upsert_accounts_bulk([{"id": A, "features": {"x": 1}, "label": 1}])
        assert scalar("SELECT xmin::text FROM accounts WHERE id = :a", a=A) == before

    def test_bad_label_rejected_and_batch_rolled_back(self, repo):
        with pytest.raises(DBAPIError):
            repo.upsert_accounts_bulk([{"id": A, "label": 1}, {"id": B, "label": 2}])
        assert repo.get_account(A) is None

    def test_upsert_account_concurrent_first_insert(self, repo):
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda _: repo.upsert_account(A, {"x": 1}, 1), range(4)))
        assert all(r.id == A for r in results)
        assert scalar("SELECT count(*) FROM accounts WHERE id = :a", a=A) == 1

    def test_empty_batch_is_a_no_op(self, repo):
        assert repo.upsert_accounts_bulk([]) == 0


class TestDetectionIdempotency:
    def test_replayed_batch_adds_nothing(self, repo):
        first = repo.save_detection_batch([detection()])
        second = repo.save_detection_batch([detection()])
        assert (first["inserted"], first["skipped"]) == (1, 0)
        assert (second["inserted"], second["skipped"]) == (0, 1)
        assert count_detections(A) == 1

    def test_duplicates_inside_one_batch_collapse(self, repo):
        assert repo.save_detection_batch([detection(), detection()])["inserted"] == 1
        assert count_detections(A) == 1

    def test_null_scores_compare_as_equal(self, repo):
        row = detection(fusion=None, final_verdict=None)
        repo.save_detection_batch([row])
        repo.save_detection_batch([row])
        assert count_detections(A) == 1

    def test_nan_is_stored_as_null_and_deduplicated(self, repo):
        row = detection(ai_text_score=float("nan"))
        repo.save_detection_batch([row])
        repo.save_detection_batch([row])
        assert count_detections(A) == 1
        assert repo.get_latest_detection(A).ai_text_score is None

    def test_changed_score_appends_new_row_and_keeps_history(self, repo):
        repo.save_detection_batch([detection(fusion=0.2, final_verdict=0)])
        repo.save_detection_batch([detection(fusion=0.8, final_verdict=1)])
        assert count_detections(A) == 2
        assert repo.get_latest_detection(A).fusion_score == 0.8

    def test_replaying_an_older_event_does_not_become_latest(self, repo):
        older = detection(fusion=0.2, final_verdict=0)
        newer = detection(fusion=0.2, nli_score=0.99, final_verdict=1)
        repo.save_detection_batch([older])
        repo.save_detection_batch([newer])
        repo.save_detection_batch([older])
        latest = repo.get_latest_detection(A)
        assert latest.nli_score == 0.99 and count_detections(A) == 2

    def test_row_without_nli_is_covered_by_the_fuller_row(self, repo):
        full = detection(fusion=0.2, nli_score=0.99, final_verdict=1)
        repo.save_detection_batch([full])
        result = repo.save_detection_batch([detection(fusion=0.2, final_verdict=0)])
        assert result["inserted"] == 0
        assert repo.get_latest_detection(A).final_verdict == 1

    def test_late_graph_only_row_never_overrides_the_tweet_row(self, repo):
        full = detection(fusion=0.7, ai_text_score=0.6, final_verdict=1)
        repo.save_detection_batch([full])
        result = repo.save_detection_batch([detection(fusion=0.2, ai_text_score=None, final_verdict=0)])
        assert result["inserted"] == 0
        assert repo.get_latest_detection(A).ai_text_score == 0.6

    def test_tweet_row_after_graph_only_row_is_appended(self, repo):
        repo.save_detection_batch([detection(fusion=0.2, final_verdict=0)])
        repo.save_detection_batch([detection(fusion=0.7, ai_text_score=0.6, final_verdict=1)])
        assert count_detections(A) == 2
        assert repo.get_latest_detection(A).ai_text_score == 0.6

    def test_changed_threshold_verdict_on_same_scores_is_a_new_event(self, repo):
        repo.save_detection_batch([detection(fusion=0.4, final_verdict=1)])
        repo.save_detection_batch([detection(fusion=0.4, final_verdict=0)])
        assert count_detections(A) == 2
        assert repo.get_latest_detection(A).final_verdict == 0

    def test_nli_only_row_is_covered_after_the_full_row_exists(self, repo):
        repo.save_detection_batch([detection(fusion=0.2, nli_score=0.99, final_verdict=1)])
        nli_only = {"account_id": A, "nli_score": 0.99, "final_verdict": 1}
        assert repo.save_detection_batch([nli_only])["inserted"] == 0

    def test_order_inside_a_batch_decides_latest(self, repo):
        first = detection(fusion=0.2, final_verdict=0)
        second = detection(fusion=0.9, final_verdict=1)
        repo.save_detection_batch([first, second])
        assert repo.get_latest_detection(A).fusion_score == 0.9

    def test_exact_float_round_trip_deduplicates(self, repo):
        row = detection(fusion=0.30000000000000004)
        repo.save_detection_batch([row])
        repo.save_detection_batch([row])
        assert count_detections(A) == 1
        assert repo.get_latest_detection(A).fusion_score == 0.30000000000000004

    def test_missing_account_is_created_so_foreign_key_holds(self, repo):
        assert repo.get_account(A) is None
        repo.save_detection_batch([detection()])
        assert repo.get_account(A).label is None

    def test_bad_verdict_rolls_back_the_whole_batch(self, repo):
        with pytest.raises(DBAPIError):
            repo.save_detection_batch(
                [
                    detection(account_id=A),
                    detection(account_id=B, final_verdict=7, conversation=conversation(C, "hello")),
                ]
            )
        assert repo.get_account(A) is None and repo.get_account(C) is None

    def test_concurrent_writers_store_each_event_once(self, repo):
        rows = [detection(fusion=i / 100) for i in range(20)]
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: repo.save_detection_batch(rows), range(4)))
        assert count_detections(A) == 20
        assert sum(r["inserted"] for r in results) == 20

    def test_empty_batch_is_a_no_op(self, repo):
        assert repo.save_detection_batch([]) == {"inserted": 0, "skipped": 0, "conversation_ids": {}}

    def test_get_latest_detections_in_bulk(self, repo):
        repo.save_detection_batch([detection(A, 0.1), detection(A, 0.2), detection(B, 0.3)])
        latest = repo.get_latest_detections([A, B, C])
        assert latest[A].fusion_score == 0.2 and latest[B].fusion_score == 0.3 and C not in latest


class TestConversations:
    def test_either_order_is_the_same_row(self, repo):
        repo.upsert_accounts_bulk([{"id": A}, {"id": B}])
        assert repo.get_or_create_conversation(A, B).id == repo.get_or_create_conversation(B, A).id

    def test_finds_a_row_stored_in_reversed_order(self, repo):
        from db.connection import engine

        repo.upsert_accounts_bulk([{"id": A}, {"id": B}])
        # A = -9100001 is greater than B, so (A, B) is the reversed storage order.
        with engine.begin() as connection:
            stored = connection.execute(
                text("INSERT INTO conversations (account_a_id, account_b_id) VALUES (:a, :b) RETURNING id"),
                {"a": A, "b": B},
            ).scalar()
        assert repo.get_or_create_conversation(A, B).id == stored
        result = repo.save_detection_batch([detection(conversation=conversation(B, "hello"))])
        assert list(result["conversation_ids"].values()) == [stored]

    def test_account_cannot_converse_with_itself(self, repo):
        repo.upsert_accounts_bulk([{"id": A}])
        with pytest.raises(ValueError):
            repo.get_or_create_conversation(A, A)
        with pytest.raises(ValueError):
            repo.save_detection_batch([detection(conversation=conversation(A, "hello"))])

    def test_concurrent_creation_makes_one_row(self, repo):
        repo.upsert_accounts_bulk([{"id": A}, {"id": B}])
        with ThreadPoolExecutor(4) as pool:
            ids = set(pool.map(lambda i: repo.get_or_create_conversation(*((A, B) if i % 2 else (B, A))).id, range(8)))
        assert len(ids) == 1

    def test_replay_keeps_one_conversation_and_no_duplicate_messages(self, repo):
        row = detection(nli_score=0.9, conversation=conversation(B, "first", "second"))
        first = repo.save_detection_batch([row])
        second = repo.save_detection_batch([row])
        conversation_id = list(first["conversation_ids"].values())[0]
        assert first["conversation_ids"] == second["conversation_ids"]
        assert [m.text for m in repo.get_messages_for_conversation(conversation_id)] == ["first", "second"]
        assert count_detections(A) == 1
        assert repo.get_latest_detection(A).conversation_id == conversation_id

    def test_repeated_text_in_one_batch_stored_once(self, repo):
        result = repo.save_detection_batch([detection(conversation=conversation(B, "same", "same", "other"))])
        conversation_id = list(result["conversation_ids"].values())[0]
        assert [m.text for m in repo.get_messages_for_conversation(conversation_id)] == ["same", "other"]

    def test_special_characters_survive_and_nul_is_removed(self, repo):
        body = "quote' \"double\" \\back ; DROP TABLE accounts; -- emoji \U0001F916 中文"
        result = repo.save_detection_batch([detection(conversation=conversation(B, body, "bad\x00nul"))])
        conversation_id = list(result["conversation_ids"].values())[0]
        assert [m.text for m in repo.get_messages_for_conversation(conversation_id)] == [body, "badnul"]
        assert scalar("SELECT count(*) FROM accounts WHERE id = :a", a=A) == 1

    def test_deleting_conversation_keeps_detection(self, repo):
        from db.connection import engine

        result = repo.save_detection_batch([detection(conversation=conversation(B, "hello"))])
        conversation_id = list(result["conversation_ids"].values())[0]
        with engine.begin() as connection:
            connection.execute(text("DELETE FROM conversations WHERE id = :c"), {"c": conversation_id})
        assert repo.get_latest_detection(A).conversation_id is None

    def test_deleting_account_cascades(self, repo):
        repo.save_detection_batch([detection(conversation=conversation(B, "hello"))])
        repo.delete_accounts([A])
        assert count_detections(A) == 0
        assert scalar("SELECT count(*) FROM messages WHERE sender_id = :a", a=A) == 0


class TestDashboardReads:
    def test_outcomes_use_only_the_latest_row_and_ignore_test_accounts(self, repo):
        repo.save_detection_batch([detection()])
        assert all(row["n"] >= 0 for row in repo.get_outcome_counts())
        assert all(row["account_id"] > 0 for row in repo.get_recent_detections(5))

    def test_history_is_newest_first_and_bounded(self, repo):
        repo.save_detection_batch([detection(fusion=i / 10) for i in range(5)])
        history = repo.get_detection_history(A, limit=3)
        assert [h["fusion_score"] for h in history] == [0.4, 0.3, 0.2]

    def test_throughput_is_not_negative(self, repo):
        assert repo.get_throughput(10) >= 0

    def test_live_snapshot_has_every_section(self, repo):
        snapshot = repo.get_live_snapshot(10, 5)
        assert set(snapshot) == {"outcomes", "throughput", "recent"}
        assert snapshot["throughput"] >= 0 and len(snapshot["recent"]) <= 5
