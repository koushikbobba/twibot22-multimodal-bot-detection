"""DB outage handling with a fake repository, and evaluation metrics against sklearn."""

import json

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sqlalchemy.exc import IntegrityError, OperationalError

from common.db_adapter import (
    DetectionWriter,
    append_conversation_details,
    lookup_stored_scores,
    read_conversation_details,
)
from common.metrics import metrics_from_confusion, rule_fired, summarize_outcomes
from common.config import CONTEXT_COLUMNS


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class FakeRepository:
    def __init__(self):
        self.batches = []
        self.fail_with = None
        self.bad_account = None

    def save_detection_batch(self, rows):
        if self.fail_with:
            raise self.fail_with
        if self.bad_account is not None and any(r["account_id"] == self.bad_account for r in rows):
            raise IntegrityError("insert", {}, Exception("check constraint"))
        self.batches.append(rows)
        return {"inserted": len(rows), "skipped": 0, "conversation_ids": {}}


def row(uid="u1", fusion=0.5):
    return {
        "uid": uid, "rgcn_score": 0.1, "ai_text_score": None, "fusion_score": fusion, "nli_score": None,
        "final_verdict": 1, "conversation": None, "conversation_id": None, "details": None, "refs": [],
    }


OUTAGE = OperationalError("select 1", {}, Exception("connection refused"))


class TestDetectionWriter:
    @pytest.fixture()
    def clock(self):
        return FakeClock()

    @pytest.fixture()
    def repository(self):
        return FakeRepository()

    @pytest.fixture()
    def writer(self, repository, clock):
        return DetectionWriter(repository, clock=clock)

    def test_not_due_when_empty(self, writer):
        assert not writer.due()

    def test_due_after_one_second(self, writer, clock):
        writer.add([row()])
        assert not writer.due()
        clock.now = 1.0
        assert writer.due()

    def test_due_at_one_hundred_rows(self, writer):
        writer.add([row(f"u{i}") for i in range(100)])
        assert writer.due()

    def test_flush_writes_and_empties(self, writer, repository):
        rows = [row()]
        writer.add(rows)
        assert writer.flush() == rows
        assert writer.backlog == 0 and writer.inserted == 1 and len(repository.batches) == 1

    def test_a_backlog_is_split_into_bounded_batches(self, writer, repository):
        writer.add([row(f"u{i}") for i in range(1500)])
        assert len(writer.flush()) == 1000 and writer.backlog == 500

    def test_outage_keeps_every_row_and_reports_none_saved(self, writer, repository):
        repository.fail_with = OUTAGE
        writer.add([row()])
        assert writer.flush() == []
        assert writer.backlog == 1

    def test_outage_backs_off_exponentially_up_to_the_cap(self, writer, repository, clock):
        repository.fail_with = OUTAGE
        writer.add([row()])
        expected = [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]
        for wait in expected:
            writer.flush()
            assert not writer.due()
            clock.now += wait - 0.01
            assert not writer.due()
            clock.now += 0.01
            assert writer.due()

    def test_recovery_writes_the_buffered_rows_and_resets_backoff(self, writer, repository, clock):
        repository.fail_with = OUTAGE
        writer.add([row()])
        writer.flush()
        clock.now += 1.0
        repository.fail_with = None
        assert len(writer.flush()) == 1
        assert writer.backlog == 0
        repository.fail_with = OUTAGE
        writer.add([row("u2")])
        writer.flush()
        clock.now += 1.0
        assert writer.due()

    def test_one_bad_row_is_rejected_and_the_rest_are_saved(self, writer, repository):
        repository.bad_account = 2
        rows = [row("u1"), row("u2"), row("u3")]
        writer.add(rows)
        assert writer.flush() == rows
        assert writer.rejected == 1 and writer.inserted == 2 and writer.backlog == 0

    def test_outage_during_row_by_row_retry_keeps_all_rows_for_replay(self, repository, clock):
        class FailsLater(FakeRepository):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def save_detection_batch(self, rows):
                self.calls += 1
                if self.calls == 1:
                    raise IntegrityError("insert", {}, Exception("bad"))
                raise OUTAGE

        writer = DetectionWriter(FailsLater(), clock=clock)
        writer.add([row("u1"), row("u2")])
        assert writer.flush() == []
        assert writer.backlog == 2

    def test_programming_errors_are_not_swallowed(self, writer, repository):
        repository.fail_with = RuntimeError("bug")
        writer.add([row()])
        with pytest.raises(RuntimeError):
            writer.flush()
        assert writer.backlog == 1


class TestLookup:
    def test_restores_scores_and_context(self):
        class Detection:
            rgcn_score, ai_text_score, fusion_score, nli_score, conversation_id = 0.1, 0.2, 0.3, None, None

        class Account:
            features = {"has_tweets": True, **{c: 0.5 for c in CONTEXT_COLUMNS}}

        class Repository:
            def get_latest_detections(self, ids):
                return {1: Detection()}

            def get_accounts(self, ids):
                return {1: Account()}

        stored = lookup_stored_scores(Repository(), ["u1", "u2"])
        assert stored["u2"] is None
        assert stored["u1"]["fusion_score"] == 0.3 and stored["u1"]["has_tweets"] is True
        assert set(stored["u1"]["context"]) == set(CONTEXT_COLUMNS)

    def test_account_without_features_has_no_context(self):
        class Detection:
            rgcn_score, ai_text_score, fusion_score, nli_score, conversation_id = 0.1, None, 0.3, None, None

        class Account:
            features = None

        class Repository:
            def get_latest_detections(self, ids):
                return {1: Detection()}

            def get_accounts(self, ids):
                return {1: Account()}

        assert lookup_stored_scores(Repository(), ["u1"])["u1"]["context"] is None


class TestConversationDetails:
    def test_last_entry_wins_and_corrupt_lines_are_skipped(self, tmp_path):
        path = tmp_path / "nested" / "details.jsonl"
        base = {"uid": "u1", "nli_score": 0.5, "conversation": {"partner_uid": "u2"}}
        ids = {(1, 2): 7}
        append_conversation_details([{**base, "details": {"record_id": "old", "pairs": []}}], ids, path)
        with open(path, "a", encoding="utf-8") as f:
            f.write('{"truncated\n')
        append_conversation_details([{**base, "details": {"record_id": "new", "pairs": []}}], ids, path)
        details = read_conversation_details(path)
        assert details[7]["record_id"] == "new" and details[7]["demo_pairing"] is True

    def test_rows_without_details_write_nothing(self, tmp_path):
        path = tmp_path / "details.jsonl"
        append_conversation_details([row()], {}, path)
        assert not path.exists()
        assert read_conversation_details(path) == {}

    def test_details_are_valid_json_with_unicode(self, tmp_path):
        path = tmp_path / "details.jsonl"
        pairs = [{"premise": "中文 \U0001F916", "hypothesis": "h", "score": 0.5}]
        record = {"uid": "u1", "nli_score": 0.5, "conversation": {"partner_uid": "u2"}, "details": {"pairs": pairs}}
        append_conversation_details([record], {(1, 2): 9}, path)
        assert json.loads(path.read_text(encoding="utf-8"))["pairs"] == pairs


class TestMetrics:
    def test_matches_sklearn_on_random_labels(self):
        rng = np.random.default_rng(0)
        labels = rng.integers(0, 2, 5000)
        predictions = np.where(rng.random(5000) < 0.7, labels, 1 - labels)
        tp = int(((labels == 1) & (predictions == 1)).sum())
        fp = int(((labels == 0) & (predictions == 1)).sum())
        tn = int(((labels == 0) & (predictions == 0)).sum())
        fn = int(((labels == 1) & (predictions == 0)).sum())
        metrics = metrics_from_confusion(tp, fp, tn, fn)
        assert metrics["accuracy"] == pytest.approx(accuracy_score(labels, predictions))
        assert metrics["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(labels, predictions))
        assert metrics["macro_f1"] == pytest.approx(f1_score(labels, predictions, average="macro"))

    def test_no_data_gives_none_not_zero(self):
        metrics = metrics_from_confusion(0, 0, 0, 0)
        assert metrics["accuracy"] is None and metrics["macro_f1"] is None and metrics["n"] == 0

    def test_only_one_class_seen_leaves_balanced_metrics_undefined(self):
        metrics = metrics_from_confusion(5, 0, 0, 0)
        assert metrics["accuracy"] == 1.0 and metrics["balanced_accuracy"] is None and metrics["macro_f1"] is None

    def test_never_predicting_bot_scores_zero_recall(self):
        metrics = metrics_from_confusion(0, 0, 5, 5)
        assert metrics["bot_recall"] == 0.0 and metrics["bot_precision"] is None

    def test_summary_counts_and_splits(self):
        rows = [
            {"label": 1, "verdict": 1, "with_tweets": True, "degraded": False, "n": 3},
            {"label": 0, "verdict": 1, "with_tweets": False, "degraded": False, "n": 2},
            {"label": 1, "verdict": 0, "with_tweets": True, "degraded": True, "n": 1},
            {"label": 0, "verdict": 0, "with_tweets": False, "degraded": False, "n": 4},
            {"label": None, "verdict": 1, "with_tweets": False, "degraded": False, "n": 5},
            {"label": 1, "verdict": None, "with_tweets": False, "degraded": False, "n": 6},
        ]
        summary = summarize_outcomes(rows)
        assert summary["processed"] == 21 and summary["bots"] == 10 and summary["humans"] == 5
        assert summary["undecided"] == 6 and summary["degraded"] == 1 and summary["unlabelled"] == 5
        assert (summary["all"]["tp"], summary["all"]["fp"], summary["all"]["tn"], summary["all"]["fn"]) == (3, 2, 4, 1)
        assert summary["with_tweets"]["n"] == 4 and summary["graph_only"]["n"] == 6

    def test_stage_one_metrics_ignore_demo_paired_nli_flags(self):
        rows = [
            {"label": 0, "verdict": 1, "stage1_verdict": 0, "with_tweets": False, "degraded": False, "n": 5},
            {"label": 1, "verdict": 1, "stage1_verdict": 1, "with_tweets": False, "degraded": False, "n": 5},
        ]
        summary = summarize_outcomes(rows)
        assert summary["all"]["accuracy"] == 0.5 and summary["stage1"]["accuracy"] == 1.0

    def test_summary_of_nothing(self):
        summary = summarize_outcomes([])
        assert summary["processed"] == 0 and summary["all"]["accuracy"] is None


class TestRuleFired:
    @pytest.mark.parametrize(
        "fusion,nli,verdict,expected",
        [
            (0.5, None, 1, "Stage 1"),
            (0.1, 0.99, 1, "Stage 2: NLI"),
            (0.5, 0.99, 1, "both"),
            (0.1, 0.5, 0, "no rule"),
            (None, None, None, "undecided"),
            (0.1, 0.5, 1, "earlier conversation"),
            (0.35, None, 1, "Stage 1"),
        ],
    )
    def test_explanations(self, fusion, nli, verdict, expected):
        assert expected in rule_fired(fusion, nli, verdict, 0.35, 0.94)
