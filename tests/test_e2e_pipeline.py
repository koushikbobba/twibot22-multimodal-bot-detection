"""Real Kafka, models and database, including crashes, outages and replays."""

import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

pytestmark = pytest.mark.e2e

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
N_ACCOUNTS = 60
N_CONVERSATIONS = 8
FUSED_THRESHOLD = 0.35
NLI_THRESHOLD = 0.94
SCORE_TOLERANCE = 0.01
WORKERS = ("graph_worker", "text_worker", "nli_worker", "decision_worker")


class Pipeline:
    """Runs pipeline processes in an isolated topic namespace."""

    def __init__(self, tmp_path, join_timeout=15):
        self.prefix = f"e2e{uuid.uuid4().hex[:8]}-"
        self.dir = tmp_path
        self.stop_file = tmp_path / "stop"
        self.processes = {}
        self.env = {
            **os.environ,
            "TOPIC_PREFIX": self.prefix,
            "RUNTIME_DIR": str(tmp_path),
            "PIPELINE_STOP_FILE": str(self.stop_file),
            "JOIN_TIMEOUT_S": str(join_timeout),
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
        }

    def log_path(self, name):
        return self.dir / f"{name}.log"

    def log(self, name):
        path = self.log_path(name)
        return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""

    def start(self, name, *args, extra_env=None):
        log_file = open(self.log_path(name), "a", encoding="utf-8")
        process = subprocess.Popen(
            [PYTHON, str(ROOT / "pipeline" / f"{name}.py"), *args],
            cwd=ROOT,
            env={**self.env, **(extra_env or {})},
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        self.processes[name] = process
        return process

    def wait_ready(self, name, seen=1, timeout=120):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.log(name).count("READY") >= seen:
                return
            process = self.processes[name]
            if process.poll() is not None:
                pytest.fail(f"{name} exited with {process.returncode}:\n{self.log(name)[-2000:]}")
            time.sleep(0.5)
        pytest.fail(f"{name} not ready:\n{self.log(name)[-2000:]}")

    def start_workers(self, *names, args=(), extra_env=None):
        for name in names:
            self.start(name, *args, extra_env=extra_env)
        for name in names:
            self.wait_ready(name, seen=self.log(name).count("READY") or 1)

    def produce(self, rate=30, conv_rate=8):
        process = self.start(
            "producer", "--limit", str(N_ACCOUNTS), "--rate", str(rate), "--conv-rate", str(conv_rate),
            "--conv-limit", str(N_CONVERSATIONS),
        )
        assert process.wait(timeout=180) == 0, self.log("producer")[-2000:]

    def stop_all(self):
        self.stop_file.touch()
        codes = {}
        for name, process in self.processes.items():
            try:
                codes[name] = process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                codes[name] = "killed"
        self.stop_file.unlink(missing_ok=True)
        self.processes = {}
        return codes

    def kill(self, name):
        process = self.processes.pop(name)
        process.kill()
        process.wait()

    def delete_topics(self):
        from confluent_kafka.admin import AdminClient

        admin = AdminClient({"bootstrap.servers": "localhost:9092", "broker.address.family": "v4"})
        topics = [t for t in admin.list_topics(timeout=10).topics if t.startswith(self.prefix)]
        if topics:
            for future in admin.delete_topics(topics).values():
                future.result(30)


@pytest.fixture(scope="module", autouse=True)
def kafka_running():
    """A demo stops Kafka when it exits, so make sure it is up, and clear any abandoned topics."""
    import run_all
    from confluent_kafka.admin import AdminClient

    env = run_all.docker_environment()
    docker = run_all.find_docker(env)
    run_all.ensure_docker_running(docker, env)
    assert run_all.compose(docker, env, "up", "-d", "--wait") == 0

    admin = AdminClient({"bootstrap.servers": "localhost:9092", "broker.address.family": "v4"})
    abandoned = [t for t in admin.list_topics(timeout=30).topics if t.startswith("e2e")]
    if abandoned:
        for future in admin.delete_topics(abandoned).values():
            future.result(30)


@pytest.fixture(scope="module")
def expected():
    sys.path.insert(0, str(ROOT / "pipeline"))
    import producer

    frame = pd.read_parquet(ROOT / "data" / "demo_accounts.parquet")
    selected = producer.select_accounts(frame, N_ACCOUNTS).copy()
    selected["account_id"] = selected.uid.str[1:].astype("int64")
    assert selected.has_tweets.sum() > 5 and (~selected.has_tweets).sum() > 5
    return selected


@pytest.fixture()
def clean_accounts(expected):
    from db import repository

    ids = expected.account_id.tolist()
    existing = repository.get_accounts(ids)
    if existing:
        pytest.skip(f"{len(existing)} demo accounts already in the database; run scripts/reset_demo_data.py first")
    yield ids
    repository.delete_accounts(ids)


@pytest.fixture()
def pipeline(tmp_path, clean_accounts):
    instance = Pipeline(tmp_path)
    yield instance
    instance.stop_all()
    instance.delete_topics()


def rows_for(ids, table="detections", column="account_id"):
    from db.connection import engine

    with engine.connect() as connection:
        result = connection.execute(text(f"SELECT * FROM {table} WHERE {column} = ANY(:ids)"), {"ids": ids})
        return pd.DataFrame(result.mappings().all())


def latest_rows(ids):
    frame = rows_for(ids)
    if frame.empty:
        return frame
    return frame.sort_values(["timestamp", "id"]).groupby("account_id").tail(1).set_index("account_id")


def wait_until(condition, timeout=240, interval=3, describe=lambda: ""):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return
        time.sleep(interval)
    pytest.fail(f"Timed out. {describe()}")


def all_scored(expected, require_nli=True):
    """Every account has its full result: tweets joined, and NLI on the linked accounts."""
    latest = latest_rows(expected.account_id.tolist())
    if len(latest) < len(expected):
        return False
    joined = expected.set_index("account_id").join(latest, rsuffix="_db")
    if joined.fusion_score.isna().any():
        return False
    if joined.loc[joined.has_tweets, "ai_text_score"].isna().any():
        return False
    if require_nli:
        return joined.head(N_CONVERSATIONS).nli_score.notna().all()
    return True


def row_keys(frame):
    columns = ["account_id", "rgcn_score", "ai_text_score", "fusion_score", "nli_score", "conversation_id", "final_verdict"]
    return frame[columns].astype(object).where(frame[columns].notna(), None)


def assert_results_correct(expected, require_nli=True):
    ids = expected.account_id.tolist()
    latest = latest_rows(ids)
    joined = expected.set_index("account_id").join(latest, rsuffix="_db")

    # Scores match what the same models produced offline.
    assert np.allclose(joined.rgcn_score, joined.rgcn_proba.astype(float), atol=1e-6)
    assert (joined.fusion_score - joined.fused_proba_offline).abs().max() < SCORE_TOLERANCE
    tweets = joined[joined.has_tweets]
    assert (tweets.ai_text_score - tweets.tweet_proba).abs().max() < SCORE_TOLERANCE
    assert joined.loc[~joined.has_tweets, "ai_text_score"].isna().all()

    # The final rule was applied and the labels were stored correctly.
    expected_verdict = (joined.fusion_score >= FUSED_THRESHOLD) | (joined.nli_score.fillna(0) >= NLI_THRESHOLD)
    assert (joined.final_verdict == expected_verdict.astype(int)).all()
    accounts = rows_for(ids, "accounts", "id").set_index("id")
    assert (accounts.loc[joined.index, "label"] == joined.label).all()
    assert accounts.features.map(lambda f: "source" in f and "has_tweets" in f).all()

    assert_no_duplicates(ids)
    if require_nli:
        assert joined.head(N_CONVERSATIONS).conversation_id.notna().all()


def assert_no_duplicates(ids):
    detections = rows_for(ids)
    keys = row_keys(detections)
    assert not keys.duplicated().any(), f"duplicate detections:\n{keys[keys.duplicated(keep=False)]}"

    conversations = rows_for(ids, "conversations", "pair_low")
    if not conversations.empty:
        assert not conversations.duplicated(["pair_low", "pair_high"]).any()
        messages = rows_for(conversations.id.tolist(), "messages", "conversation_id")
        assert not messages.empty
        assert not messages.duplicated(["conversation_id", "sender_id", "text"]).any()


def counts(ids):
    conversations = rows_for(ids, "conversations", "pair_low")
    messages = rows_for(conversations.id.tolist(), "messages", "conversation_id") if not conversations.empty else []
    return len(rows_for(ids)), len(conversations), len(messages)


def describe(pipeline):
    return lambda: "\n".join(f"--- {n}\n{pipeline.log(n)[-1200:]}" for n in (*WORKERS, "producer"))


def test_end_to_end_results_match_offline_scores(pipeline, expected):
    pipeline.start_workers(*WORKERS)
    pipeline.produce()
    wait_until(lambda: all_scored(expected), describe=describe(pipeline))
    assert_results_correct(expected)

    # The dashboard's aggregate query agrees with the labels and scores computed here.
    from common.metrics import summarize_outcomes
    from db import repository

    summary = summarize_outcomes(repository.get_outcome_counts(FUSED_THRESHOLD))
    latest = expected.set_index("account_id").join(latest_rows(expected.account_id.tolist()), rsuffix="_db")
    assert summary["processed"] == N_ACCOUNTS and summary["degraded"] == 0
    assert summary["bots"] == int(latest.final_verdict.sum())
    stage1_correct = ((latest.fusion_score >= FUSED_THRESHOLD).astype(int) == latest.label).sum()
    assert summary["stage1"]["tp"] + summary["stage1"]["tn"] == stage1_correct
    assert summary["with_tweets"]["n"] == int(expected.has_tweets.sum())

    # Each conversation holds its DECODE utterances, sent by the linked account.
    conversations = rows_for(expected.account_id.tolist(), "conversations", "pair_low")
    assert len(conversations) == N_CONVERSATIONS
    details = (pipeline.dir / "conversation_details.jsonl").read_text(encoding="utf-8")
    assert details.count('"demo_pairing": true') == N_CONVERSATIONS

    codes = pipeline.stop_all()
    assert all(code == 0 for code in codes.values()), codes
    assert "stopped" in pipeline.log("decision_worker")


def test_full_replay_with_reset_adds_no_rows(pipeline, expected):
    ids = expected.account_id.tolist()
    pipeline.start_workers(*WORKERS)
    pipeline.produce()
    wait_until(lambda: all_scored(expected), describe=describe(pipeline))
    wait_until(lambda: counts(ids)[0] > 0)
    time.sleep(5)
    before = counts(ids)
    latest_before = latest_rows(ids)[["fusion_score", "nli_score", "final_verdict"]]
    pipeline.stop_all()

    # Fresh consumer groups reprocess the old messages, and the producer also sends new copies.
    pipeline.start_workers(*WORKERS, args=("--reset",))
    pipeline.produce()
    wait_until(lambda: "duplicates_skipped=" in pipeline.log("decision_worker").split("READY")[-1], describe=describe(pipeline))
    time.sleep(25)
    pipeline.stop_all()

    assert counts(ids) == before
    pd.testing.assert_frame_equal(latest_rows(ids)[["fusion_score", "nli_score", "final_verdict"]], latest_before)
    assert_results_correct(expected)


def test_decision_worker_killed_mid_run_loses_and_duplicates_nothing(pipeline, expected):
    pipeline.start_workers(*WORKERS)
    producer_process = pipeline.start(
        "producer", "--limit", str(N_ACCOUNTS), "--rate", "2", "--conv-rate", "0.3", "--conv-limit", str(N_CONVERSATIONS)
    )
    ids = expected.account_id.tolist()
    wait_until(lambda: counts(ids)[0] >= 5, timeout=120, interval=1, describe=describe(pipeline))

    pipeline.kill("decision_worker")
    time.sleep(3)
    assert producer_process.poll() is None, "the run finished before the crash; slow the producer down"
    pipeline.start_workers("decision_worker")
    assert producer_process.wait(timeout=180) == 0

    wait_until(lambda: all_scored(expected), describe=describe(pipeline))
    assert_results_correct(expected)


def test_scoring_workers_killed_mid_run_recover_from_uncommitted_offsets(pipeline, expected):
    pipeline.start_workers(*WORKERS)
    producer_process = pipeline.start(
        "producer", "--limit", str(N_ACCOUNTS), "--rate", "2", "--conv-rate", "0.3", "--conv-limit", str(N_CONVERSATIONS)
    )
    ids = expected.account_id.tolist()
    wait_until(lambda: counts(ids)[0] >= 3, timeout=120, interval=1, describe=describe(pipeline))

    for name in ("graph_worker", "text_worker", "nli_worker"):
        pipeline.kill(name)
    time.sleep(2)
    assert producer_process.poll() is None, "the run finished before the crash; slow the producer down"
    pipeline.start_workers("graph_worker", "text_worker", "nli_worker")
    assert producer_process.wait(timeout=180) == 0

    wait_until(lambda: all_scored(expected), describe=describe(pipeline))
    assert_results_correct(expected)


def test_text_worker_down_degrades_then_late_scores_win(tmp_path, clean_accounts, expected):
    pipeline = Pipeline(tmp_path, join_timeout=3)
    ids = expected.account_id.tolist()
    try:
        pipeline.start_workers("graph_worker", "decision_worker")
        process = pipeline.start(
            "producer", "--limit", str(N_ACCOUNTS), "--rate", "30", "--conv-limit", "0"
        )
        assert process.wait(timeout=180) == 0

        tweet_ids = expected.loc[expected.has_tweets, "account_id"].tolist()

        def all_degraded():
            latest = latest_rows(ids)
            return len(latest) == len(ids) and latest.loc[tweet_ids, "ai_text_score"].isna().all()

        wait_until(all_degraded, timeout=120, describe=describe(pipeline))
        assert "degraded" not in rows_for(ids).columns
        degraded = latest_rows(ids).loc[tweet_ids]
        assert degraded.fusion_score.notna().all(), "graph-only fallback must still produce a fused score"

        # No score was invented: the fallback is really the graph-only path.
        pipeline.start_workers("text_worker")
        wait_until(lambda: all_scored(expected, require_nli=False), timeout=120, describe=describe(pipeline))
        assert_results_correct(expected, require_nli=False)
        history = rows_for(tweet_ids)
        assert (history.groupby("account_id").size() == 2).all(), "degraded row and full row are both kept"

        # A replay in which the tweet score is late again must not bring back the degraded row.
        pipeline.stop_all()
        pipeline.start_workers("graph_worker", "decision_worker", args=("--reset",))
        time.sleep(12)
        pipeline.stop_all()
        assert latest_rows(tweet_ids).ai_text_score.notna().all()
        assert_no_duplicates(ids)
    finally:
        pipeline.stop_all()
        pipeline.delete_topics()


def test_database_outage_holds_offsets_until_it_returns(pipeline, expected):
    ids = expected.account_id.tolist()
    pipeline.start_workers("graph_worker", "text_worker", "nli_worker")
    # Nothing listens on this port, so every write fails like a real outage.
    pipeline.start("decision_worker", extra_env={"POSTGRES_HOST": "127.0.0.1", "POSTGRES_PORT": "1"})
    pipeline.wait_ready("decision_worker")
    pipeline.produce()

    wait_until(lambda: "database unavailable" in pipeline.log("decision_worker"), timeout=60, describe=describe(pipeline))
    assert rows_for(ids).empty
    pipeline.kill("decision_worker")

    # Restarting with the database back must recover everything from Kafka.
    pipeline.start_workers("decision_worker")
    wait_until(lambda: all_scored(expected), describe=describe(pipeline))
    assert_results_correct(expected)


def test_poison_messages_do_not_stop_the_pipeline(pipeline, expected):
    from confluent_kafka import Producer

    pipeline.start_workers(*WORKERS)
    junk = Producer({"bootstrap.servers": "localhost:9092", "broker.address.family": "v4"})
    payloads = [
        b"not json",
        b"[]",
        b"{}",
        b'{"schema_version": 99, "uid": "u1"}',
        b'{"schema_version": 1, "uid": "notauid", "has_tweets": true, "context": {}}',
        b'{"schema_version": 1, "uid": "u999", "module": "alien", "score": 1}',
        b'{"schema_version": 1, "uid": "u999", "module": "rgcn", "score": 0.5}',
        b'{"schema_version": 1, "linked_uid": "bad", "partner_uid": "u2", "pairs": []}',
        b'\xff\xfe binary',
    ]
    for topic in ("accounts", "conversations", "module_scores", "nli_scores"):
        for payload in payloads:
            junk.produce(pipeline.prefix + topic, key=b"junk", value=payload)
    assert junk.flush(30) == 0

    pipeline.produce()
    wait_until(lambda: all_scored(expected), describe=describe(pipeline))
    assert_results_correct(expected)
    assert all(process.poll() is None for process in pipeline.processes.values() if process.args[1].find("producer") < 0)
    for worker in WORKERS:
        assert "skipping" in pipeline.log(worker), f"{worker} never saw the junk messages"
    assert "skipping malformed message" in pipeline.log("decision_worker")


def wait_for_log(path, text_to_find, process, timeout=240):
    deadline = time.time() + timeout
    while time.time() < deadline:
        log = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        if text_to_find in log:
            return log
        if process.poll() is not None:
            pytest.fail(f"run_all exited early with {process.returncode}: {log[-3000:]}")
        time.sleep(1)
    pytest.fail(f"Never saw {text_to_find!r}: {path.read_text(encoding='utf-8', errors='replace')[-3000:]}")


def run_all_command(*extra):
    return [
        PYTHON, str(ROOT / "pipeline" / "run_all.py"), "--limit", str(N_ACCOUNTS), "--rate", "30", "--conv-rate", "8",
        "--conv-limit", str(N_CONVERSATIONS), "--keep-kafka", "--port", "8598", *extra,
    ]


def test_run_all_starts_everything_with_a_windows_console_encoding_and_stops_cleanly(tmp_path, clean_accounts, expected):
    instance = Pipeline(tmp_path)
    log_path = tmp_path / "run_all.log"
    # cp1252 cannot print the block characters in progress bars, which once hid READY lines.
    env = {**instance.env, "PYTHONIOENCODING": "cp1252"}
    with open(log_path, "w", encoding="utf-8") as log_file:
        process = subprocess.Popen(run_all_command(), cwd=ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT)
    try:
        wait_for_log(log_path, "all workers ready", process)
        wait_for_log(log_path, "replay finished", process)
        wait_until(lambda: all_scored(expected), describe=lambda: log_path.read_text(encoding="utf-8", errors="replace")[-3000:])
        assert_results_correct(expected)

        instance.stop_file.touch()
        assert process.wait(timeout=90) == 0
        log = log_path.read_text(encoding="utf-8", errors="replace")
        assert "Traceback" not in log and "[run_all] stopped" in log
        for worker in ("graph_worker", "text_worker", "nli_worker", "decision_worker"):
            assert f"{worker} INFO stopped" in log, f"{worker} did not shut down gracefully"
    finally:
        if process.poll() is None:
            process.kill()
        instance.stop_file.unlink(missing_ok=True)
        instance.delete_topics()


CTRL_C_LAUNCHER = r"""
import ctypes, os, signal, subprocess, sys, time
# Shares a console with run_all, like a person pressing Ctrl+C in a terminal. A real terminal
# has Ctrl+C enabled; the process that launched this test may have passed down "ignore".
ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
signal.signal(signal.SIGINT, signal.SIG_IGN)
log, ready, command = sys.argv[1], sys.argv[2], sys.argv[3:]
with open(log, "w", encoding="utf-8") as f:
    process = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT)
    deadline = time.time() + 240
    while time.time() < deadline and process.poll() is None:
        if ready in open(log, encoding="utf-8", errors="replace").read():
            break
        time.sleep(1)
    time.sleep(2)
    os.kill(0, signal.CTRL_C_EVENT)
    sys.exit(process.wait(timeout=90))
"""


@pytest.mark.skipif(sys.platform != "win32", reason="Windows console behaviour")
def test_ctrl_c_stops_run_all_and_every_worker_gracefully(tmp_path, clean_accounts, expected):
    instance = Pipeline(tmp_path)
    log_path = tmp_path / "run_all.log"
    env = {key: value for key, value in instance.env.items() if key != "PIPELINE_STOP_FILE"}
    launcher = subprocess.Popen(
        [PYTHON, "-c", CTRL_C_LAUNCHER, str(log_path), "all workers ready", *run_all_command("--no-producer", "--no-dashboard")],
        cwd=ROOT,
        env=env,
        creationflags=subprocess.CREATE_NEW_CONSOLE,
    )
    try:
        assert launcher.wait(timeout=360) == 0, log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
        log = log_path.read_text(encoding="utf-8", errors="replace")
        assert "stopping..." in log and "[run_all] stopped" in log and "Traceback" not in log
        for worker in ("graph_worker", "text_worker", "nli_worker", "decision_worker"):
            assert f"{worker} INFO stopped" in log, f"{worker} did not shut down gracefully"
    finally:
        if launcher.poll() is None:
            launcher.kill()
        instance.delete_topics()
