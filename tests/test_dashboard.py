"""Dashboard behaviour through Streamlit's test harness, with a fake repository."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import streamlit as st
from sqlalchemy.exc import OperationalError
from streamlit.testing.v1 import AppTest

from db import repository

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "pipeline" / "dashboard.py")
NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
# A real account with tweets, so the drill-down reads the real parquet file.
TWEET_UID = pd.read_parquet(
    ROOT / "data" / "demo_accounts.parquet", columns=["uid", "has_tweets"], filters=[("has_tweets", "==", True)]
).uid.iloc[0]
TWEET_ID = int(TWEET_UID[1:])
XSS = "<script>alert('x')</script>"

OUTCOMES = [
    {"label": 1, "verdict": 1, "stage1_verdict": 1, "with_tweets": True, "degraded": False, "n": 3},
    {"label": 0, "verdict": 1, "stage1_verdict": 0, "with_tweets": False, "degraded": False, "n": 2},
    {"label": 1, "verdict": 0, "stage1_verdict": 0, "with_tweets": True, "degraded": True, "n": 1},
    {"label": 0, "verdict": 0, "stage1_verdict": 0, "with_tweets": False, "degraded": False, "n": 4},
]


def recent_row(**overrides):
    return {
        "id": 1, "account_id": 1503199716871393285, "rgcn_score": 0.8, "ai_text_score": 0.6, "fusion_score": 0.7,
        "nli_score": None, "conversation_id": None, "final_verdict": 1, "timestamp": NOW, "label": 1,
        "with_tweets": True, **overrides,
    }


def history_row(**overrides):
    return {
        "id": 1, "rgcn_score": 0.8, "ai_text_score": 0.6, "fusion_score": 0.7, "nli_score": None,
        "conversation_id": None, "final_verdict": 1, "timestamp": NOW, **overrides,
    }


@pytest.fixture(autouse=True)
def fake_repository(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setattr(repository, "get_outcome_counts", lambda: [])
    monkeypatch.setattr(repository, "get_throughput", lambda seconds=10: 0.0)
    monkeypatch.setattr(repository, "get_recent_detections", lambda limit=25: [])
    monkeypatch.setattr(
        repository,
        "get_live_snapshot",
        lambda window=10, limit=25, fused_threshold=0.35: {
            "outcomes": repository.get_outcome_counts(),
            "throughput": repository.get_throughput(window),
            "recent": repository.get_recent_detections(limit),
        },
    )
    monkeypatch.setattr(repository, "get_recent_conversations", lambda limit=25: [])
    monkeypatch.setattr(repository, "get_account", lambda account_id: None)
    monkeypatch.setattr(repository, "get_detection_history", lambda account_id, limit=50: [])
    monkeypatch.setattr(repository, "get_messages_for_conversation", lambda conversation_id: [])


def run_app():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception, app.exception
    return app


def metric_values(app):
    return {m.label: m.value for m in app.metric}


def page_text(app):
    parts = [e.value for group in (app.markdown, app.caption, app.info, app.warning, app.error, app.success) for e in group]
    return "\n".join(parts)


def frames(app):
    return [d.value for d in app.dataframe]


def frame_with(app, column):
    return next(frame for frame in frames(app) if column in frame.columns)


class TestLivePanel:
    def test_empty_database_shows_guidance_and_no_fake_numbers(self):
        app = run_app()
        assert metric_values(app)["Processed"] == "0"
        assert "No detections yet" in page_text(app)
        metrics = frame_with(app, "Macro-F1")
        assert (metrics["Accuracy"] == "n/a").all() and (metrics["Macro-F1"] == "n/a").all()

    def test_counters_come_from_the_aggregates(self, monkeypatch):
        monkeypatch.setattr(repository, "get_outcome_counts", lambda: OUTCOMES)
        monkeypatch.setattr(repository, "get_throughput", lambda seconds=10: 12.5)
        values = metric_values(run_app())
        assert values["Processed"] == "10" and values["Bots"] == "5" and values["Humans"] == "5"
        assert values["Degraded"] == "1" and values["Rows/sec"] == "12.5"

    def test_metrics_and_confusion_matrix_are_correct(self, monkeypatch):
        monkeypatch.setattr(repository, "get_outcome_counts", lambda: OUTCOMES)
        app = run_app()
        metrics = frame_with(app, "Macro-F1").set_index("Accounts")
        assert metrics.loc["All, final rule", "n"] == 10 and metrics.loc["All, final rule", "Accuracy"] == "70.0%"
        # The two false bots were flagged by NLI on demo pairings, so Stage 1 gets them right.
        assert metrics.loc["All, Stage 1 only", "Accuracy"] == "90.0%"
        assert "Stage 1 only" in page_text(app) and "demo-paired" in page_text(app)
        assert metrics.loc["With tweets", "n"] == 4 and metrics.loc["Graph-only", "n"] == 6
        confusion = frame_with(app, "Predicted bot")
        assert confusion.loc["True bot", "Predicted bot"] == 3 and confusion.loc["True human", "Predicted bot"] == 2
        assert confusion.loc["True bot", "Predicted human"] == 1 and confusion.loc["True human", "Predicted human"] == 4

    def test_latest_table_shows_every_column_and_exact_ids(self, monkeypatch):
        monkeypatch.setattr(repository, "get_recent_detections", lambda limit=25: [recent_row()])
        table = frame_with(run_app(), "True label")
        assert list(table.columns) == ["uid", "RGCN", "Tweet", "Fusion", "NLI", "Verdict", "True label", "Result", "Mode"]
        row = table.iloc[0]
        assert row["uid"] == "u1503199716871393285" and row["Verdict"] == "bot" and row["Result"] == "correct"

    @pytest.mark.parametrize(
        "overrides,result,mode",
        [
            ({"final_verdict": 0, "label": 1}, "wrong", "with tweets"),
            ({"label": None}, "-", "with tweets"),
            ({"final_verdict": None}, "-", "with tweets"),
            ({"ai_text_score": None}, "correct", "graph-only fallback"),
            ({"ai_text_score": None, "with_tweets": False}, "correct", "graph-only"),
        ],
    )
    def test_result_and_mode_labels(self, monkeypatch, overrides, result, mode):
        monkeypatch.setattr(repository, "get_recent_detections", lambda limit=25: [recent_row(**overrides)])
        row = frame_with(run_app(), "True label").iloc[0]
        assert row["Result"] == result and row["Mode"] == mode

    def test_batch_store_components_are_disclosed(self):
        text = page_text(run_app())
        assert "batch stores" in text and "RGCN" in text and "LightGBM" in text


class TestDrilldown:
    def lookup(self, value):
        app = run_app()
        app.text_input(key="drilldown_uid").set_value(value).run()
        assert not app.exception, app.exception
        return app

    @pytest.mark.parametrize("value", ["abc", "u", "u12x", "-5", "'; DROP TABLE accounts; --", "u" + "9" * 40, XSS])
    def test_invalid_ids_show_an_error(self, value):
        assert "not a valid account id" in page_text(self.lookup(value))

    def test_unknown_account(self):
        assert "has not been replayed" in page_text(self.lookup("u123"))

    def test_account_with_no_detection(self, monkeypatch):
        monkeypatch.setattr(repository, "get_account", lambda account_id: SimpleNamespace(label=1, features={}))
        assert "no detection yet" in page_text(self.lookup("u123"))

    def test_full_view_shows_scores_rule_history_and_real_tweets(self, monkeypatch):
        monkeypatch.setattr(repository, "get_account", lambda a: SimpleNamespace(label=1, features={"has_tweets": True}))
        monkeypatch.setattr(repository, "get_detection_history", lambda a, limit=50: [history_row(), history_row(id=0, fusion_score=0.2)])
        app = self.lookup(TWEET_UID)
        values = metric_values(app)
        assert values["Verdict"] == "bot" and values["True label"] == "bot" and values["Fusion"] == "0.700"
        assert frame_with(app, "Conversation").iloc[0]["Verdict"] == "bot"
        assert "Stage 1: fusion score" in page_text(app)
        assert len(frame_with(app, "Fusion")) >= 1
        assert len(frame_with(app, "Tweet")) >= 1 and "Tweets (" in page_text(app)

    def test_id_without_prefix_is_accepted(self, monkeypatch):
        seen = []
        monkeypatch.setattr(repository, "get_account", lambda a: seen.append(a))
        self.lookup(str(TWEET_ID))
        assert seen == [TWEET_ID]

    def test_nli_rule_and_demo_pairing_note(self, monkeypatch):
        monkeypatch.setattr(repository, "get_account", lambda a: SimpleNamespace(label=0, features={}))
        monkeypatch.setattr(repository, "get_detection_history", lambda a, limit=50: [history_row(fusion_score=0.1, nli_score=0.99, conversation_id=7)])
        text = page_text(self.lookup("u123"))
        assert "Stage 2: NLI contradiction" in text and "demo pairing" in text

    def test_fallback_warning(self, monkeypatch):
        monkeypatch.setattr(repository, "get_account", lambda a: SimpleNamespace(label=0, features={"has_tweets": True}))
        monkeypatch.setattr(repository, "get_detection_history", lambda a, limit=50: [history_row(ai_text_score=None)])
        assert "Graph-only fallback" in page_text(self.lookup("u123"))


class TestConversations:
    CONVERSATION = {
        "id": 7, "pair_low": 1, "pair_high": 2, "started_at": NOW, "linked_account_id": 1,
        "nli_score": 0.97, "final_verdict": 1,
    }

    def test_always_labelled_as_demo_pairing(self, monkeypatch):
        assert "demo pairing" in page_text(run_app())
        monkeypatch.setattr(repository, "get_recent_conversations", lambda limit=25: [self.CONVERSATION])
        st.cache_data.clear()
        app = run_app()
        table = frame_with(app, "Max contradiction")
        assert (table["Type"] == "DECODE dialogue (demo pairing)").all()
        assert table.iloc[0]["Fires Stage 2"] == "yes"

    def test_pair_scores_are_shown_from_the_details_file(self, monkeypatch):
        import common.db_adapter as adapter
        import dashboard_details_stub

        monkeypatch.setattr(repository, "get_recent_conversations", lambda limit=25: [self.CONVERSATION])
        monkeypatch.setattr(adapter, "read_conversation_details", dashboard_details_stub.details)
        table = frame_with(run_app(), "Contradiction")
        assert list(table["Earlier message"]) == ["I never left", XSS]
        assert list(table["Contradiction"]) == [0.97, 0.1]

    def test_falls_back_to_stored_messages_without_the_details_file(self, monkeypatch):
        import common.db_adapter as adapter

        monkeypatch.setattr(repository, "get_recent_conversations", lambda limit=25: [self.CONVERSATION])
        monkeypatch.setattr(adapter, "read_conversation_details", lambda: {})
        monkeypatch.setattr(repository, "get_messages_for_conversation", lambda c: [SimpleNamespace(text="stored text")])
        assert list(frame_with(run_app(), "Message")["Message"]) == ["stored text"]


class TestTryIt:
    @pytest.fixture(autouse=True)
    def fake_model(self, monkeypatch):
        import common.models as models

        self.calls = []

        def score(tokenizer, model, device, premises, hypotheses):
            self.calls.append((premises, hypotheses))
            return [0.99 if "never" in premises[0] else 0.1]

        monkeypatch.setattr(models, "load_nli", lambda: (None, None, "cpu"))
        monkeypatch.setattr(models, "score_nli", score)

    def submit(self, app, premise, hypothesis):
        areas = {area.label: area for area in app.text_area}
        areas["Earlier message"].set_value(premise)
        areas["Later message"].set_value(hypothesis)
        next(b for b in app.button if b.label == "Check for contradiction").click().run()
        assert not app.exception, app.exception
        return app

    @pytest.mark.parametrize("premise,hypothesis", [("", ""), ("a", ""), ("", "b"), ("   ", "b")])
    def test_empty_input_is_refused_without_running_the_model(self, premise, hypothesis):
        app = self.submit(run_app(), premise, hypothesis)
        assert "enter both messages" in page_text(app) and self.calls == []

    def test_contradiction_result_and_argument_order(self):
        app = self.submit(run_app(), " I never left home ", "I lived in Paris")
        assert metric_values(app)["Contradiction probability"] == "0.990"
        assert "Contradiction: at or above" in page_text(app)
        assert self.calls == [(["I never left home"], ["I lived in Paris"])]

    def test_no_contradiction_result(self):
        app = self.submit(run_app(), "I like tea", "I like coffee")
        assert "No contradiction" in page_text(app)

    def test_result_survives_a_later_rerun(self):
        app = self.submit(run_app(), "I never left home", "I lived in Paris")
        app.run()
        assert metric_values(app)["Contradiction probability"] == "0.990"
        assert len(self.calls) == 1


class TestFailures:
    def test_database_down_shows_a_message_and_other_tabs_still_work(self, monkeypatch):
        def down(*args, **kwargs):
            raise OperationalError("select 1", {}, Exception("connection refused"))

        monkeypatch.setattr(repository, "get_outcome_counts", down)
        monkeypatch.setattr(repository, "get_recent_conversations", down)
        app = run_app()
        assert "Cannot reach the database" in page_text(app)
        assert any(area.label == "Earlier message" for area in app.text_area)
        assert "Training-time test-set metrics" in page_text(app)

    def test_offline_tab_shows_real_training_results(self):
        app = run_app()
        assert any("macro" in " ".join(map(str, frame.columns)).lower() for frame in frames(app))

    def test_programming_errors_are_not_hidden(self, monkeypatch):
        monkeypatch.setattr(repository, "get_outcome_counts", lambda: 1 / 0)
        app = AppTest.from_file(APP, default_timeout=60).run()
        assert app.exception
