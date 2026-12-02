"""Kafka clients, JSON encoding and at-least-once helpers."""

import json
import logging
import math
import os
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from confluent_kafka import Consumer, KafkaError, KafkaException, Producer, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic

from common.config import ALL_TOPICS, KAFKA_BOOTSTRAP, TOPIC_PARTITIONS, TOPIC_PREFIX

SCHEMA_VERSION = 1
log = logging.getLogger("kafka_io")


class MessageError(ValueError):
    """A message that can never be processed, so retrying it is pointless."""


def configure_logging(name):
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s {name} %(levelname)s %(message)s", force=True)
    return logging.getLogger(name)


def json_safe(value):
    """Convert numpy types to Python types and NaN or infinity to None, recursively."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def encode(payload):
    payload = {"schema_version": SCHEMA_VERSION, "event_time": utc_now(), **payload}
    # "replace" so a lone surrogate in scraped text cannot crash the worker.
    return json.dumps(json_safe(payload), allow_nan=False, ensure_ascii=False).encode("utf-8", "replace")


def decode(raw):
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError, UnicodeDecodeError) as error:
        raise MessageError(f"invalid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise MessageError("message is not a JSON object")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise MessageError(f"unsupported schema_version {payload.get('schema_version')!r}")
    return payload


def require_uid(payload, field="uid"):
    uid = payload.get(field)
    if not isinstance(uid, str) or not uid.startswith("u") or not uid[1:].isdigit():
        raise MessageError(f"invalid {field}: {uid!r}")
    return uid


# The broker listens on IPv4 only, and "localhost" otherwise tries IPv6 first.
_CLIENT_CONFIG = {"bootstrap.servers": KAFKA_BOOTSTRAP, "broker.address.family": "v4"}


def make_consumer(group, topics, reset=False):
    # Each worker can start first, so none relies on another having created the topics.
    create_topics()
    group_id = f"{TOPIC_PREFIX}{group}"
    if reset:
        group_id = f"{group_id}-{int(time.time())}"
    consumer = Consumer(
        {
            **_CLIENT_CONFIG,
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
            "session.timeout.ms": 45000,
            "max.poll.interval.ms": 600000,
        }
    )
    consumer.subscribe(list(topics))
    return consumer


class Publisher:
    """Idempotent producer that remembers delivery failures."""

    def __init__(self):
        self.producer = Producer(
            {**_CLIENT_CONFIG, "enable.idempotence": True, "acks": "all", "linger.ms": 20, "compression.type": "lz4"}
        )
        self.failures = 0

    def _on_delivery(self, error, _message):
        if error is not None:
            self.failures += 1
            log.error("delivery failed: %s", error)

    def publish(self, topic, key, payload):
        data = encode(payload)
        while True:
            try:
                self.producer.produce(topic, key=str(key).encode("utf-8"), value=data, on_delivery=self._on_delivery)
                break
            except BufferError:
                self.producer.poll(0.2)
        self.producer.poll(0)

    def flush(self, timeout=60):
        """Wait for delivery; return False if anything is undelivered or failed."""
        remaining = self.producer.flush(timeout)
        ok = remaining == 0 and self.failures == 0
        self.failures = 0
        return ok


def split_errors(messages, logger):
    """Return messages without transport errors, raising on a fatal error."""
    good = []
    for message in messages:
        error = message.error()
        if error is None:
            good.append(message)
        elif error.fatal():
            raise KafkaException(error)
        else:
            logger.warning("consumer error: %s", error)
    return good


def commit_offsets(consumer, offsets, logger):
    """Commit {(topic, partition): next offset}. A failure only causes redelivery."""
    if not offsets:
        return True
    partitions = [TopicPartition(topic, partition, offset) for (topic, partition), offset in offsets.items()]
    try:
        consumer.commit(offsets=partitions, asynchronous=False)
        return True
    except KafkaException as error:
        if error.args[0].code() != KafkaError._NO_OFFSET:
            logger.warning("offset commit failed, messages may be redelivered: %s", error)
        return False


def wait_for_broker(timeout=120):
    admin = AdminClient({**_CLIENT_CONFIG, "log_level": 0})
    deadline = time.time() + timeout
    while True:
        try:
            admin.list_topics(timeout=5)
            return admin
        except KafkaException:
            if time.time() > deadline:
                raise
            time.sleep(1)


def create_topics(admin=None):
    """Create any missing topics and wait until they are visible."""
    admin = admin or wait_for_broker()
    existing = admin.list_topics(timeout=10).topics
    missing = [t for t in ALL_TOPICS if t not in existing]
    if missing:
        futures = admin.create_topics([NewTopic(t, TOPIC_PARTITIONS, 1) for t in missing])
        for topic, future in futures.items():
            try:
                future.result(30)
            except KafkaException as error:
                # Another process may have created it between the check and the call.
                if error.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                    raise
    deadline = time.time() + 30
    while any(t not in admin.list_topics(timeout=10).topics for t in ALL_TOPICS):
        if time.time() > deadline:
            raise RuntimeError(f"Topics did not appear: {ALL_TOPICS}")
        time.sleep(0.5)
    return missing


class StopSignal:
    """Set by Ctrl+C or, on Windows where run_all cannot signal children, a stop file."""

    def __init__(self):
        self._event = threading.Event()
        self._file = os.getenv("PIPELINE_STOP_FILE")
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), lambda *_: self._event.set())

    def __call__(self):
        if self._file and Path(self._file).exists():
            self._event.set()
        return self._event.is_set()


def run_stateless_worker(consumer, publisher, handle_batch, stop, logger, batch_size=64):
    """Consume, process, publish, then commit, so a crash only causes redelivery."""
    processed = 0
    try:
        while not stop():
            messages = split_errors(consumer.consume(batch_size, timeout=0.5), logger)
            if not messages:
                continue

            payloads = []
            offsets = {}
            for message in messages:
                key = (message.topic(), message.partition())
                offsets[key] = max(offsets.get(key, 0), message.offset() + 1)
                try:
                    payloads.append(decode(message.value()))
                except MessageError as error:
                    logger.error("skipping malformed message at %s offset %s: %s", key, message.offset(), error)

            for topic, key, payload in handle_batch(payloads):
                publisher.publish(topic, key, payload)
            if not publisher.flush():
                raise RuntimeError("Could not deliver scores to Kafka; exiting without committing")
            commit_offsets(consumer, offsets, logger)

            processed += len(messages)
            if processed % 1000 < len(messages):
                logger.info("processed %d messages", processed)
    finally:
        publisher.flush(10)
        consumer.close()
        logger.info("stopped after %d messages", processed)
