"""Message encoding, leakage rules, worker handlers and producer replay logic."""

import json
import logging
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import graph_worker
import nli_worker
import producer
import text_worker
from common.config import CONTEXT_COLUMNS
from common.db_adapter import account_row, id_to_uid, message_texts, repository_row, uid_to_id
from common.kafka_io import SCHEMA_VERSION, MessageError, decode, encode, json_safe, require_uid

LOG = logging.getLogger("test")
FORBIDDEN_KEYS = {"label", "rgcn_proba", "tweet_proba", "fused_proba_offline", "tweet_lgb_proba", "tweet_nn_proba"}
CONTEXT = {column: 0.5 for column in CONTEXT_COLUMNS}


def accounts_frame(n=10):
    return pd.DataFrame(
        {
            "uid": [f"u{i + 1}" for i in range(n)],
            "label": [i % 2 for i in range(n)],
            "has_tweets": [i % 3 == 0 for i in range(n)],
            **{column: np.full(n, 0.5, dtype=np.float32) for column in CONTEXT_COLUMNS},
        }
    )


def all_keys(value):
    if isinstance(value, dict):
        for key, nested in value.items():
            yield key
            yield from all_keys(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from all_keys(nested)


class TestEncoding:
    def test_numpy_types_become_python_types(self):
        result = json_safe({"a": np.float32(0.5), "b": np.int64(3), "c": np.bool_(True), "d": np.array([1, 2])})
        assert result == {"a": 0.5, "b": 3, "c": True, "d": [1, 2]}
        assert type(result["a"]) is float and type(result["b"]) is int and type(result["c"]) is bool

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), np.float64("nan"), np.float32("inf")])
    def test_non_finite_numbers_become_null(self, bad):
        assert json.loads(encode({"x": bad}))["x"] is None

    def test_nested_nan_becomes_null(self):
        assert json.loads(encode({"a": [{"b": float("nan")}]}))["a"][0]["b"] is None

    def test_every_message_carries_event_time_and_schema_version(self):
        payload = decode(encode({"uid": "u1"}))
        assert payload["schema_version"] == SCHEMA_VERSION
        assert datetime.fromisoformat(payload["event_time"]).tzinfo == timezone.utc

    def test_unicode_and_lone_surrogates_do_not_crash(self):
        assert decode(encode({"t": "bot \U0001F916 中文"}))["t"] == "bot \U0001F916 中文"
        assert decode(encode({"t": "bad \ud83d end"}))["t"].startswith("bad")

    def test_float32_score_survives_the_json_round_trip_exactly(self):
        original = np.float32(0.25862807)
        restored = decode(encode({"s": float(original)}))["s"]
        assert np.float32(restored) == original

    @pytest.mark.parametrize("raw", [b"not json", b"[1,2]", b"{}", b'{"schema_version": 99}', None, b"\xff\xfe"])
    def test_invalid_messages_are_rejected(self, raw):
        with pytest.raises(MessageError):
            decode(raw)

    @pytest.mark.parametrize("uid", [None, 5, "", "u", "x123", "u12a", "u-1", "123"])
    def test_invalid_uids_are_rejected(self, uid):
        with pytest.raises(MessageError):
            require_uid({"uid": uid})

    def test_uid_and_id_convert_both_ways_without_precision_loss(self):
        assert uid_to_id("u1503199716871393285") == 1503199716871393285
        assert id_to_uid(1503199716871393285) == "u1503199716871393285"


class TestNoLeakage:
    def test_account_message_has_no_label_or_scores(self):
        row = {"uid": "u1", "label": 1, "rgcn_proba": 0.9, "tweet_proba": 0.9, "has_tweets": True, **CONTEXT}
        message = producer.account_message(row, ["hello"])
        assert not FORBIDDEN_KEYS & set(all_keys(message))
        assert set(message) == {"uid", "has_tweets", "tweets", "context"}

    def test_real_replay_messages_are_clean(self):
        frame = accounts_frame().assign(rgcn_proba=0.9, tweet_proba=0.1)
        for row in producer.select_accounts(frame, 5).to_dict("records"):
            assert not FORBIDDEN_KEYS & set(all_keys(producer.account_message(row, [])))

    def test_tweets_are_capped(self):
        row = {"uid": "u1", "has_tweets": True, **CONTEXT}
        assert len(producer.account_message(row, ["t"] * 100)["tweets"]) == 24

    def test_graph_output_has_no_label(self):
        output = graph_worker.handle(
            {"uid": "u1", "has_tweets": False, "context": CONTEXT, "label": 1}, {"u1": 0.4}, LOG
        )
        assert not FORBIDDEN_KEYS & set(all_keys(output))


class TestProducerSelection:
    def test_shuffle_is_deterministic(self):
        first = producer.select_accounts(accounts_frame(100), 10).uid.tolist()
        second = producer.select_accounts(accounts_frame(100), 10).uid.tolist()
        assert first == second and first != [f"u{i + 1}" for i in range(10)]

    def test_a_smaller_limit_is_a_prefix_of_a_larger_one(self):
        small = producer.select_accounts(accounts_frame(100), 5).uid.tolist()
        large = producer.select_accounts(accounts_frame(100), 20).uid.tolist()
        assert large[:5] == small

    def test_limit_zero_means_all(self):
        assert len(producer.select_accounts(accounts_frame(10), 0)) == 10

    def test_only_with_tweets(self):
        assert producer.select_accounts(accounts_frame(9), 0, only_with_tweets=True).has_tweets.all()

    def test_context_values_are_unchanged_after_json_safe(self):
        row = account_row("u5", 1, np.bool_(True), json_safe({"has_desc": np.float32(0.25)}))
        assert row == {"id": 5, "label": 1, "features": {"has_tweets": True, "source": "twibot22-test", "has_desc": 0.25}}
        json.dumps(row)


class TestConversationLinking:
    @pytest.mark.parametrize("n,conversations", [(3, 3), (10, 10), (2000, 200), (2000, 5000)])
    def test_pairs_are_unique_and_never_self(self, n, conversations):
        uids = [f"u{i + 1}" for i in range(n)]
        links = producer.link_conversations(uids, conversations)
        assert all(a != b for a, b in links)
        assert len({tuple(sorted(pair)) for pair in links}) == len(links)

    def test_each_account_is_linked_at_most_once(self):
        uids = [f"u{i + 1}" for i in range(50)]
        linked = [a for a, _ in producer.link_conversations(uids, 500)]
        assert len(linked) == len(set(linked)) == 50

    @pytest.mark.parametrize("n,expected", [(0, 0), (1, 0), (2, 1), (3, 3)])
    def test_too_few_accounts(self, n, expected):
        assert len(producer.link_conversations([f"u{i + 1}" for i in range(n)], 10)) == expected

    def test_links_are_deterministic(self):
        uids = [f"u{i + 1}" for i in range(20)]
        assert producer.link_conversations(uids, 10) == producer.link_conversations(uids, 10)

    def test_default_count_finishes_with_the_accounts(self):
        assert producer.default_conversation_count(2000, 20, 2) == 200
        assert producer.default_conversation_count(1, 20, 2) == 1

    def test_messages_group_pairs_and_mark_demo_pairing(self):
        frame = pd.DataFrame(
            {
                "record_id": ["r1", "r1", "r2"],
                "premise": ["a", "b", "c"],
                "hypothesis": ["h1", "h1", "h2"],
                "label": [0, 1, 0],
                "source": ["s", "s", "s"],
            }
        )
        messages = producer.conversation_messages(frame, [("u1", "u2"), ("u2", "u3")])
        assert len(messages) == 2 and all(m["demo_pairing"] for m in messages)
        by_record = {m["record_id"]: m for m in messages}
        assert len(by_record["r1"]["pairs"]) == 2
        assert not {"label", "source"} & set(all_keys(messages))

    def test_message_texts_are_distinct_and_in_order(self):
        pairs = [{"premise": "a", "hypothesis": "z"}, {"premise": "b", "hypothesis": "z"}, {"premise": "a", "hypothesis": "z"}]
        assert message_texts(pairs) == ["a", "b", "z"]


class TestGraphWorker:
    def test_publishes_the_store_score_and_forwards_context(self):
        output = graph_worker.handle({"uid": "u1", "has_tweets": True, "context": CONTEXT}, {"u1": 0.4}, LOG)
        assert output == {"uid": "u1", "module": "rgcn", "score": 0.4, "has_tweets": True, "context": CONTEXT}

    def test_unknown_account_is_skipped(self):
        assert graph_worker.handle({"uid": "u9", "has_tweets": True, "context": CONTEXT}, {}, LOG) is None

    @pytest.mark.parametrize(
        "message",
        [
            {"has_tweets": True, "context": CONTEXT},
            {"uid": "u1", "context": CONTEXT},
            {"uid": "u1", "has_tweets": True},
            {"uid": "u1", "has_tweets": True, "context": {}},
            {"uid": "u1", "has_tweets": True, "context": "bad"},
            {"uid": "u1", "has_tweets": True, "context": {**CONTEXT, "has_desc": None}},
        ],
    )
    def test_malformed_messages_are_skipped(self, message):
        assert graph_worker.handle(message, {"u1": 0.4}, LOG) is None


class TestTextWorker:
    @pytest.fixture()
    def store(self):
        return text_worker.FeatureStore(
            ["u1", "u2"],
            np.zeros((2, 24, 384), dtype=np.float16),
            np.ones((2, 24), dtype=bool),
            np.zeros((2, 120), dtype=np.float32),
            {"u1": 0.3, "u2": math.nan},
        )

    def test_graph_only_accounts_publish_nothing(self, store):
        assert text_worker.select_scorable([{"uid": "u1", "has_tweets": False}], store, LOG) == []

    def test_missing_features_or_lgb_score_publish_nothing(self, store):
        messages = [{"uid": "u2", "has_tweets": True}, {"uid": "u3", "has_tweets": True}, {"uid": "bad", "has_tweets": True}]
        assert text_worker.select_scorable(messages, store, LOG) == []

    def test_score_combines_lgb_and_live_networks_by_weight(self, store, monkeypatch):
        monkeypatch.setattr(text_worker, "score_mil", lambda *args: np.array([0.7]))
        output = text_worker.score_batch(["u1"], store, ensemble=[], weight_lgb=0.5)[0]
        assert output["score"] == pytest.approx(0.5) and output["tweet_lgb"] == 0.3 and output["tweet_nn"] == 0.7

    def test_empty_batch(self, store):
        assert text_worker.score_batch([], store, [], 0.5) == []


class TestNliWorker:
    @staticmethod
    def message(conversation="c1", pairs=None):
        return {
            "conversation_id": conversation,
            "record_id": conversation,
            "linked_uid": "u1",
            "partner_uid": "u2",
            "pairs": pairs if pairs is not None else [{"premise": "a", "hypothesis": "b"}, {"premise": "c", "hypothesis": "b"}],
        }

    def test_score_is_the_maximum_pair_probability(self):
        outputs = nli_worker.score_conversations([self.message()], lambda p, h: [0.2, 0.8], LOG)
        assert outputs[0]["nli_score"] == 0.8 and outputs[0]["n_pairs"] == 2
        assert [pair["score"] for pair in outputs[0]["pairs"]] == [0.2, 0.8]

    def test_premise_is_passed_first_and_hypothesis_second(self):
        seen = {}

        def score(premises, hypotheses):
            seen.update(premises=premises, hypotheses=hypotheses)
            return [0.1] * len(premises)

        nli_worker.score_conversations([self.message()], score, LOG)
        assert seen == {"premises": ["a", "c"], "hypotheses": ["b", "b"]}

    def test_scores_stay_aligned_across_conversations_and_batches(self):
        many = [{"premise": f"p{i}", "hypothesis": "h"} for i in range(40)]
        messages = [self.message("c1", many[:33]), self.message("c2", many[33:])]
        outputs = nli_worker.score_conversations(messages, lambda p, h: [int(x[1:]) / 100 for x in p], LOG)
        assert outputs[0]["nli_score"] == 0.32 and outputs[1]["nli_score"] == 0.39

    @pytest.mark.parametrize(
        "bad",
        [
            {"conversation_id": "c", "linked_uid": "bad", "partner_uid": "u2", "pairs": [{"premise": "a", "hypothesis": "b"}]},
            {"conversation_id": "c", "linked_uid": "u1", "partner_uid": "u2", "pairs": []},
            {"conversation_id": "c", "linked_uid": "u1", "partner_uid": "u2", "pairs": [{"premise": None, "hypothesis": "b"}]},
            {"conversation_id": "c", "linked_uid": "u1", "partner_uid": "u2", "pairs": ["x"]},
            {"linked_uid": "u1", "partner_uid": "u2", "pairs": [{"premise": "a", "hypothesis": "b"}]},
        ],
    )
    def test_malformed_conversation_is_skipped_and_good_ones_still_score(self, bad):
        outputs = nli_worker.score_conversations([bad, self.message()], lambda p, h: [0.5] * len(p), LOG)
        assert [o["conversation_id"] for o in outputs] == ["c1"]


class TestRepositoryRow:
    def test_conversation_row_has_ordered_timestamps(self):
        row = {
            "uid": "u1", "rgcn_score": 0.1, "ai_text_score": None, "fusion_score": 0.2, "nli_score": 0.9,
            "final_verdict": 0, "conversation_id": None,
            "conversation": {"partner_uid": "u2", "pairs": [{"premise": "a", "hypothesis": "b"}]},
        }
        result = repository_row(row)
        messages = result["conversation"]["messages"]
        assert result["account_id"] == 1 and result["conversation"]["partner_id"] == 2
        assert [m["text"] for m in messages] == ["a", "b"] and messages[0]["timestamp"] < messages[1]["timestamp"]
        assert "conversation_id" not in result
