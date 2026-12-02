"""Join rule, verdict rule, offset tracking and recovery, with no Kafka or database."""

import pytest

from common.join import ORPHAN_TTL_S, JoinState, OffsetTracker

TIMEOUT = 15.0
CONTEXT = {"isolated_follow": 1.0, "following_in": 0.1, "following_out": 0.2, "followers_in": 0.3, "has_desc": 1.0}


class FakeScorer:
    """fused = 0.9 with a tweet score, else 0.2, so each path is visible in the output."""

    def __init__(self):
        self.calls = []

    def __call__(self, items):
        self.calls.append(items)
        return [0.9 if item["tweet"] else 0.2 for item in items]


@pytest.fixture()
def scorer():
    return FakeScorer()


@pytest.fixture()
def join(scorer):
    return JoinState(scorer, fused_threshold=0.35, nli_threshold=0.94, join_timeout=TIMEOUT)


def rgcn(uid="u1", has_tweets=True, score=0.3):
    return {"uid": uid, "module": "rgcn", "score": score, "has_tweets": has_tweets, "context": CONTEXT}


def tweet(uid="u1", score=0.6):
    return {"uid": uid, "module": "tweet", "score": score, "tweet_lgb": 0.5, "tweet_nn": 0.7}


def nli(uid="u1", score=0.99, conversation="c1"):
    return {
        "linked_uid": uid,
        "partner_uid": "u2",
        "conversation_id": conversation,
        "record_id": conversation,
        "nli_score": score,
        "n_pairs": 1,
        "pairs": [{"premise": "a", "hypothesis": "b", "score": score}],
    }


def ref(offset, topic="module_scores"):
    return (topic, 0, offset)


class TestJoinRule:
    def test_graph_only_account_decides_immediately(self, join):
        join.on_module(rgcn(has_tweets=False), ref(1), 0.0)
        rows, _ = join.tick(0.0)
        assert len(rows) == 1
        row = rows[0]
        assert row["ai_text_score"] is None and row["fusion_score"] == 0.2 and not row["degraded"]
        assert row["final_verdict"] == 0 and row["refs"] == [ref(1)]

    def test_tweet_account_waits_for_the_tweet_score(self, join):
        join.on_module(rgcn(), ref(1), 0.0)
        assert join.tick(1.0)[0] == []
        join.on_module(tweet(), ref(2), 2.0)
        rows, _ = join.tick(2.0)
        assert rows[0]["ai_text_score"] == 0.6 and rows[0]["fusion_score"] == 0.9 and rows[0]["final_verdict"] == 1
        assert set(rows[0]["refs"]) == {ref(1), ref(2)}

    def test_tweet_score_arriving_first_still_joins(self, join):
        join.on_module(tweet(), ref(1), 0.0)
        assert join.tick(0.0)[0] == []
        join.on_module(rgcn(), ref(2), 1.0)
        assert join.tick(1.0)[0][0]["fusion_score"] == 0.9

    def test_timeout_decides_graph_only_and_marks_degraded(self, join, scorer):
        join.on_module(rgcn(), ref(1), 0.0)
        assert join.tick(TIMEOUT - 0.1)[0] == []
        rows, _ = join.tick(TIMEOUT)
        assert rows[0]["degraded"] and rows[0]["ai_text_score"] is None
        assert scorer.calls[-1][0]["has_tweets"] is False and scorer.calls[-1][0]["tweet"] is None

    def test_late_tweet_after_timeout_appends_a_full_row(self, join):
        join.on_module(rgcn(), ref(1), 0.0)
        join.tick(TIMEOUT)
        join.on_module(tweet(), ref(2), TIMEOUT + 5)
        rows, _ = join.tick(TIMEOUT + 5)
        assert rows[0]["ai_text_score"] == 0.6 and not rows[0]["degraded"] and rows[0]["refs"] == [ref(2)]

    def test_tweet_message_for_a_graph_only_account_is_ignored(self, join):
        join.on_module(rgcn(has_tweets=False), ref(1), 0.0)
        join.tick(0.0)
        assert join.on_module(tweet(), ref(2), 1.0) is True
        assert join.tick(1.0)[0] == []

    def test_no_row_is_emitted_twice_on_later_ticks(self, join):
        join.on_module(rgcn(has_tweets=False), ref(1), 0.0)
        assert len(join.tick(0.0)[0]) == 1
        assert join.tick(100.0)[0] == []
        assert join.waiting_count() == 0

    def test_scoring_is_batched_into_one_call(self, join, scorer):
        for i in range(10):
            join.on_module(rgcn(uid=f"u{i}", has_tweets=False), ref(i), 0.0)
        assert len(join.tick(0.0)[0]) == 10
        assert len(scorer.calls) == 1 and len(scorer.calls[0]) == 10


class TestDuplicateDelivery:
    def test_redelivered_rgcn_after_decision_is_settled_without_a_row(self, join):
        join.on_module(rgcn(has_tweets=False), ref(1), 0.0)
        join.tick(0.0)
        assert join.on_module(rgcn(has_tweets=False), ref(2), 1.0) is True
        assert join.tick(1.0)[0] == []

    def test_redelivered_tweet_after_decision_is_settled_without_a_row(self, join):
        join.on_module(rgcn(), ref(1), 0.0)
        join.on_module(tweet(), ref(2), 0.0)
        join.tick(0.0)
        assert join.on_module(tweet(), ref(3), 1.0) is True
        assert join.tick(1.0)[0] == []

    def test_redelivered_nli_is_settled_without_a_row(self, join):
        join.on_module(rgcn(has_tweets=False), ref(1), 0.0)
        join.on_nli(nli(), ref(2, "nli_scores"), 0.0)
        join.tick(0.0)
        assert join.on_nli(nli(), ref(3, "nli_scores"), 1.0) is True
        assert join.tick(1.0)[0] == []

    def test_duplicate_before_decision_holds_both_refs(self, join):
        join.on_module(rgcn(), ref(1), 0.0)
        join.on_module(rgcn(), ref(2), 0.0)
        join.on_module(tweet(), ref(3), 0.0)
        rows, _ = join.tick(0.0)
        assert len(rows) == 1 and set(rows[0]["refs"]) == {ref(1), ref(2), ref(3)}

    def test_changed_score_is_a_new_decision(self, join):
        join.on_module(rgcn(has_tweets=False, score=0.3), ref(1), 0.0)
        join.tick(0.0)
        join.on_module(rgcn(has_tweets=False, score=0.4), ref(2), 1.0)
        assert len(join.tick(1.0)[0]) == 1


class TestFinalRule:
    def test_nli_alone_flags_when_fusion_is_below_threshold(self, join):
        join.on_module(rgcn(has_tweets=False), ref(1), 0.0)
        join.tick(0.0)
        join.on_nli(nli(score=0.99), ref(2, "nli_scores"), 1.0)
        row = join.tick(1.0)[0][0]
        assert row["fusion_score"] == 0.2 and row["nli_score"] == 0.99 and row["final_verdict"] == 1
        assert row["refs"] == [ref(2, "nli_scores")]

    def test_nli_below_threshold_does_not_flag(self, join):
        join.on_module(rgcn(has_tweets=False), ref(1), 0.0)
        join.on_nli(nli(score=0.5), ref(2, "nli_scores"), 0.0)
        assert join.tick(0.0)[0][0]["final_verdict"] == 0

    def test_threshold_is_inclusive(self, scorer):
        join = JoinState(lambda items: [0.35], 0.35, 0.94, TIMEOUT)
        join.on_module(rgcn(has_tweets=False), ref(1), 0.0)
        assert join.tick(0.0)[0][0]["final_verdict"] == 1

    def test_nli_first_merges_into_a_single_stage_one_row(self, join):
        join.on_nli(nli(), ref(1, "nli_scores"), 0.0)
        assert join.tick(0.0)[0] == []
        join.on_module(rgcn(has_tweets=False), ref(2), 0.5)
        rows, _ = join.tick(0.5)
        assert len(rows) == 1 and rows[0]["nli_score"] == 0.99 and rows[0]["fusion_score"] == 0.2
        assert set(rows[0]["refs"]) == {ref(1, "nli_scores"), ref(2)}

    def test_nli_waits_for_a_pending_tweet_score(self, join):
        join.on_module(rgcn(), ref(1), 0.0)
        join.on_nli(nli(), ref(2, "nli_scores"), 0.0)
        assert join.tick(1.0)[0] == []
        join.on_module(tweet(), ref(3), 2.0)
        rows, _ = join.tick(2.0)
        assert len(rows) == 1 and rows[0]["fusion_score"] == 0.9 and rows[0]["nli_score"] == 0.99

    def test_late_tweet_keeps_the_known_nli_score(self, join):
        join.on_module(rgcn(), ref(1), 0.0)
        join.tick(TIMEOUT)
        join.on_nli(nli(), ref(2, "nli_scores"), TIMEOUT + 1)
        join.tick(TIMEOUT + 1)
        join.on_module(tweet(), ref(3), TIMEOUT + 2)
        row = join.tick(TIMEOUT + 2)[0][0]
        assert row["nli_score"] == 0.99 and row["ai_text_score"] == 0.6
        assert row["conversation"]["partner_uid"] == "u2" and row["conversation"]["pairs"] == []

    def test_contradiction_stays_sticky_across_conversations(self, join):
        join.on_module(rgcn(has_tweets=False), ref(1), 0.0)
        join.on_nli(nli(score=0.99, conversation="c1"), ref(2, "nli_scores"), 0.0)
        join.tick(0.0)
        join.on_nli(nli(score=0.1, conversation="c2"), ref(3, "nli_scores"), 1.0)
        row = join.tick(1.0)[0][0]
        assert row["nli_score"] == 0.1 and row["final_verdict"] == 1

    def test_scores_are_rounded_so_replays_compare_equal(self):
        join = JoinState(lambda items: [0.123456789], 0.35, 0.94, TIMEOUT)
        join.on_module(rgcn(has_tweets=False), ref(1), 0.0)
        join.on_nli(nli(score=0.987654321), ref(2, "nli_scores"), 0.0)
        row = join.tick(0.0)[0][0]
        assert row["fusion_score"] == 0.123457 and row["nli_score"] == 0.987654


class TestRecovery:
    STORED = {
        "rgcn_score": 0.3,
        "ai_text_score": None,
        "fusion_score": 0.2,
        "nli_score": None,
        "conversation_id": None,
        "has_tweets": True,
        "context": CONTEXT,
    }

    def test_nli_after_restart_reuses_the_stored_fusion_score(self, join, scorer):
        join.on_nli(nli(), ref(1, "nli_scores"), 0.0)
        assert join.lookup_candidates(1.0) == []
        assert join.lookup_candidates(3.0) == ["u1"]
        join.seed("u1", {**self.STORED, "ai_text_score": 0.6, "fusion_score": 0.9}, 3.0)
        assert join.lookup_candidates(3.0) == []
        rows, _ = join.tick(3.0)
        assert rows[0]["fusion_score"] == 0.9 and rows[0]["nli_score"] == 0.99
        assert scorer.calls == []

    def test_late_tweet_after_restart_rescores_from_the_stored_context(self, join, scorer):
        join.on_module(tweet(), ref(1), 0.0)
        join.seed("u1", self.STORED, 3.0)
        rows, _ = join.tick(3.0)
        assert rows[0]["fusion_score"] == 0.9 and rows[0]["ai_text_score"] == 0.6
        assert scorer.calls[0][0]["context"] == CONTEXT

    def test_nli_with_nothing_stored_writes_an_nli_only_row_after_timeout(self, join):
        join.on_nli(nli(), ref(1, "nli_scores"), 0.0)
        join.seed("u1", None, 3.0)
        assert join.tick(TIMEOUT - 1)[0] == []
        row = join.tick(TIMEOUT)[0][0]
        assert row["fusion_score"] is None and row["nli_score"] == 0.99 and row["final_verdict"] == 1
        assert row["refs"] == [ref(1, "nli_scores")]

    def test_stage_one_after_an_nli_only_row_keeps_the_conversation(self, join):
        join.on_nli(nli(), ref(1, "nli_scores"), 0.0)
        join.seed("u1", None, 3.0)
        join.tick(TIMEOUT)
        join.on_module(rgcn(has_tweets=False), ref(2), TIMEOUT + 1)
        row = join.tick(TIMEOUT + 1)[0][0]
        assert row["fusion_score"] == 0.2 and row["nli_score"] == 0.99 and row["final_verdict"] == 1

    def test_nli_only_row_does_not_settle_a_waiting_tweet_score(self, join):
        join.on_module(tweet(), ref(1), 0.0)
        join.on_nli(nli(), ref(2, "nli_scores"), 0.0)
        join.seed("u1", None, 3.0)
        rows, _ = join.tick(TIMEOUT)
        assert rows[0]["refs"] == [ref(2, "nli_scores")]
        join.on_module(rgcn(), ref(3), TIMEOUT + 1)
        assert set(join.tick(TIMEOUT + 1)[0][0]["refs"]) == {ref(1), ref(3)}

    def test_orphan_tweet_score_is_released_after_the_ttl(self, join):
        join.on_module(tweet(), ref(1), 0.0)
        join.seed("u1", None, 3.0)
        rows, settled = join.tick(ORPHAN_TTL_S)
        assert rows == [] and settled == [ref(1)] and join.orphans_dropped == 1
        assert join.waiting_count() == 0


class TestOffsetTracker:
    T = "topic"

    def test_commit_stops_at_the_lowest_open_offset(self):
        tracker = OffsetTracker()
        for offset in (0, 1, 2):
            tracker.add((self.T, 0, offset))
        tracker.settle((self.T, 0, 0))
        tracker.settle((self.T, 0, 2))
        assert tracker.committable() == {(self.T, 0): 1}
        assert tracker.committable() == {}
        tracker.settle((self.T, 0, 1))
        assert tracker.committable() == {(self.T, 0): 3}

    def test_nothing_settled_means_nothing_beyond_the_first_offset(self):
        tracker = OffsetTracker()
        tracker.add((self.T, 0, 5))
        assert tracker.committable() == {(self.T, 0): 5}

    def test_gaps_in_offsets_do_not_block_commits(self):
        tracker = OffsetTracker()
        for offset in (10, 15):
            tracker.add((self.T, 0, offset))
            tracker.settle((self.T, 0, offset))
        assert tracker.committable() == {(self.T, 0): 16}

    def test_partitions_are_independent(self):
        tracker = OffsetTracker()
        tracker.add((self.T, 0, 0))
        tracker.add((self.T, 1, 0))
        tracker.settle((self.T, 1, 0))
        assert tracker.committable() == {(self.T, 0): 0, (self.T, 1): 1}
        assert tracker.open_count() == 1

    def test_settling_twice_is_harmless(self):
        tracker = OffsetTracker()
        tracker.add((self.T, 0, 0))
        tracker.settle((self.T, 0, 0))
        tracker.settle((self.T, 0, 0))
        assert tracker.committable() == {(self.T, 0): 1}
