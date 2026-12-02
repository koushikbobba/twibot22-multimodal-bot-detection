"""Starts Kafka, the workers, the producer and the dashboard; Ctrl+C stops everything."""

import argparse
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "pipeline"
COMPOSE_FILE = PIPELINE / "docker-compose.yml"
DOCKER_BIN = Path(r"C:\Program Files\Docker\Docker\resources\bin")
DOCKER_DESKTOP = Path(r"C:\Program Files\Docker\Docker\Docker Desktop.exe")
WORKERS = ("graph_worker", "text_worker", "nli_worker", "decision_worker")
READY_TIMEOUT_S = 180
STOP_TIMEOUT_S = 30
MAX_RESTARTS = 3


class Child:
    """A subprocess whose output is prefixed and scanned for its READY line."""

    def __init__(self, name, command, env, log_path=None):
        self.name = name
        self.command = command
        self.env = env
        self.log_path = log_path
        self.restarts = 0
        self.ready = threading.Event()
        self.process = None
        self.start()

    def start(self):
        self.ready.clear()
        self.process = subprocess.Popen(
            self.command,
            cwd=ROOT,
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            # Own process group, so Ctrl+C reaches only run_all, which then stops children in order.
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        threading.Thread(target=self._pump, args=(self.process,), daemon=True).start()

    def _pump(self, process):
        log_file = open(self.log_path, "a", encoding="utf-8") if self.log_path else None
        for line in process.stdout:
            if log_file:
                log_file.write(line)
                log_file.flush()
            else:
                print(f"[{self.name}] {line}", end="", flush=True)
            if "READY" in line:
                self.ready.set()


def docker_environment():
    env = dict(os.environ)
    # A shell opened before Docker was installed has no Docker folder on PATH, which
    # also breaks image pulls because compose cannot find its credential helper.
    if DOCKER_BIN.exists():
        env["PATH"] = f"{DOCKER_BIN}{os.pathsep}{env.get('PATH', '')}"
    return env


def find_docker(env):
    docker = shutil.which("docker", path=env["PATH"])
    if docker is None:
        raise SystemExit("Docker is not installed. Install Docker Desktop, then run this again.")
    return docker


def ensure_docker_running(docker, env):
    def is_up():
        return subprocess.run([docker, "info"], env=env, capture_output=True).returncode == 0

    if is_up():
        return
    if not DOCKER_DESKTOP.exists():
        raise SystemExit("The Docker engine is not running. Start Docker, then run this again.")
    print("[run_all] starting Docker Desktop...", flush=True)
    subprocess.Popen([str(DOCKER_DESKTOP)], env=env)
    deadline = time.time() + 180
    while time.time() < deadline:
        if is_up():
            return
        time.sleep(3)
    raise SystemExit("Docker Desktop did not become ready. Open it, accept any prompts, and run this again.")


def compose(docker, env, *args):
    return subprocess.run([docker, "compose", "-f", str(COMPOSE_FILE), *args], env=env).returncode


def stop_children(children, stop_file):
    stop_file.touch()
    deadline = time.time() + STOP_TIMEOUT_S
    for child in children:
        # Streamlit has no stop-file loop, and nothing of its can be lost.
        if child.name == "dashboard":
            child.process.terminate()
    for child in children:
        try:
            child.process.wait(timeout=max(1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            print(f"[run_all] {child.name} did not stop in time; terminating", flush=True)
            child.process.terminate()
    for child in children:
        try:
            child.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.process.kill()


def check_database():
    sys.path.insert(0, str(PIPELINE))
    sys.path.insert(0, str(ROOT))
    from db import repository

    try:
        return repository.count_rows()
    except repository.DATABASE_ERRORS as error:
        raise SystemExit(
            "Cannot reach the database. Check .env and that the Supabase project is not paused.\n"
            f"{str(error).splitlines()[0]}"
        )


def main():
    # Children can print characters the Windows console encoding lacks; losing the log
    # thread to an encoding error would also hide their READY line.
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=2000, help="accounts to replay; 0 means all 100k")
    parser.add_argument("--rate", type=float, default=20, help="accounts per second")
    parser.add_argument("--conv-rate", type=float, default=2, help="conversations per second")
    parser.add_argument("--conv-limit", type=int, default=None)
    parser.add_argument("--only-with-tweets", action="store_true")
    parser.add_argument("--reset", action="store_true", help="workers use fresh consumer groups and reprocess from the start")
    parser.add_argument("--no-producer", action="store_true", help="start everything except the replay")
    parser.add_argument("--no-dashboard", action="store_true")
    parser.add_argument("--port", type=int, default=8501, help="dashboard port")
    parser.add_argument("--keep-kafka", action="store_true", help="leave the Kafka container running on exit")
    args = parser.parse_args()

    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)

    rows = check_database()
    print(f"[run_all] database reachable: {rows}", flush=True)
    if rows["detections"] and not args.no_producer:
        print(
            "[run_all] NOTE: results already exist. Replays skip duplicates, so the dashboard will not change. "
            "For a fresh demo, run: python scripts/reset_demo_data.py --yes",
            flush=True,
        )

    env = docker_environment()
    docker = find_docker(env)
    ensure_docker_running(docker, env)
    if compose(docker, env, "up", "-d", "--wait") != 0:
        raise SystemExit("Could not start Kafka.")

    from common.kafka_io import create_topics

    created = create_topics()
    print(f"[run_all] Kafka ready; created topics: {created or 'none needed'}", flush=True)

    stop_file = Path(os.getenv("PIPELINE_STOP_FILE") or Path(tempfile.gettempdir()) / f"bot-detection-stop-{uuid.uuid4().hex}")
    stop_file.unlink(missing_ok=True)
    child_env = {**env, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "PIPELINE_STOP_FILE": str(stop_file)}

    python = sys.executable
    worker_args = ["--reset"] if args.reset else []
    children = [Child(name, [python, str(PIPELINE / f"{name}.py"), *worker_args], child_env) for name in WORKERS]
    producer = None

    try:
        # Replaying before the slow model loads finish would time accounts out to graph-only.
        deadline = time.time() + READY_TIMEOUT_S
        for child in children:
            while not child.ready.wait(timeout=0.5):
                if child.process.poll() is not None:
                    raise SystemExit(f"{child.name} exited during startup with code {child.process.returncode}.")
                if time.time() > deadline:
                    raise SystemExit(f"{child.name} did not become ready.")
        print("[run_all] all workers ready", flush=True)

        if not args.no_dashboard:
            dashboard_log = ROOT / "runtime" / "dashboard.log"
            dashboard_log.parent.mkdir(exist_ok=True)
            dashboard = Child(
                "dashboard",
                [
                    python, "-m", "streamlit", "run", str(PIPELINE / "dashboard.py"),
                    "--server.port", str(args.port),
                    "--server.address", "localhost",
                    "--server.headless", "true",
                    "--browser.gatherUsageStats", "false",
                    "--client.toolbarMode", "minimal",
                ],
                child_env,
                # On Windows the web server logs a traceback each time a browser disconnects.
                log_path=dashboard_log,
            )
            children.append(dashboard)
            print(f"[run_all] dashboard: http://localhost:{args.port} (log: {dashboard_log})", flush=True)

        if not args.no_producer:
            command = [
                python, str(PIPELINE / "producer.py"),
                "--limit", str(args.limit), "--rate", str(args.rate), "--conv-rate", str(args.conv_rate),
            ]
            if args.conv_limit is not None:
                command += ["--conv-limit", str(args.conv_limit)]
            if args.only_with_tweets:
                command.append("--only-with-tweets")
            producer = Child("producer", command, child_env)

        print("[run_all] running; press Ctrl+C to stop", flush=True)
        while True:
            time.sleep(1)
            if stop_file.exists():
                break
            for child in children:
                code = child.process.poll()
                if code is None:
                    continue
                if child.restarts >= MAX_RESTARTS:
                    raise SystemExit(f"{child.name} keeps crashing; stopping. Last exit code {code}.")
                # Uncommitted work is redelivered and the database skips duplicates.
                child.restarts += 1
                print(f"[run_all] {child.name} exited with {code}; restart {child.restarts}/{MAX_RESTARTS}", flush=True)
                child.start()
            if producer is not None and producer.process.poll() is not None:
                if producer.process.returncode == 0:
                    print("[run_all] replay finished; workers and dashboard keep running", flush=True)
                else:
                    print(f"[run_all] the producer failed with code {producer.process.returncode}", flush=True)
                producer = None
    except KeyboardInterrupt:
        print("\n[run_all] stopping...", flush=True)
    finally:
        everything = children + ([producer] if producer is not None else [])
        stop_children(everything, stop_file)
        stop_file.unlink(missing_ok=True)
        if not args.keep_kafka:
            compose(docker, env, "stop")
        print("[run_all] stopped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
