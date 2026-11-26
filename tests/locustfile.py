"""Locust load test for the scoring API.

Each simulated client replays realistic transactions from the same synthetic
generator the platform is trained on (fraud episodes included), restamped to
"now" so feature windows are evaluated against live Redis state.

Headless benchmark (what the README numbers come from):

    docker compose --profile loadtest run --rm locust \
        -f /mnt/locust/tests/locustfile.py --headless -u 100 -r 20 -t 2m \
        --host http://api:8000 --csv /mnt/locust/locust_results/run

Interactive UI: ``locust -f tests/locustfile.py --host http://localhost:8000``.
"""

from __future__ import annotations

import os
import random
import time

from locust import FastHttpUser, between, constant, events, tag, task

from producer.stream import TransactionGenerator

ACCOUNTS = int(os.getenv("PRODUCER_ACCOUNTS", "10000"))
PRODUCER_SEED = int(os.getenv("PRODUCER_SEED", "42"))
LABEL_KEYS = ("is_fraud", "fraud_pattern", "drift")
THINK_TIME = float(os.getenv("LOCUST_THINK_TIME", "0"))


class ScoringUser(FastHttpUser):
    """A payment gateway calling /predict for every authorisation."""

    wait_time = constant(0) if THINK_TIME <= 0 else between(0, THINK_TIME)

    def on_start(self) -> None:
        # Same seed as the producer -> identical account profiles (home, devices,
        # spend level) to what the feature store has learned; only the event
        # stream is reseeded so each simulated client sends different traffic.
        self.generator = TransactionGenerator(
            n_accounts=ACCOUNTS, rate=50, seed=PRODUCER_SEED, start_ts=time.time()
        )
        self.generator.rng.seed(random.randrange(1 << 30))

    def _next_payload(self) -> tuple[dict, int]:
        txn = next(self.generator)
        label = txn["is_fraud"]
        payload = {k: v for k, v in txn.items() if k not in LABEL_KEYS}
        payload["transaction_id"] = f"lt-{random.getrandbits(64):016x}"
        payload["timestamp"] = round(time.time(), 3)
        return payload, label

    @tag("predict")
    @task(50)
    def predict(self) -> None:
        payload, label = self._next_payload()
        with self.client.post(
            "/predict", json=payload, name="/predict", catch_response=True
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return
            body = resp.json()
            if not 0.0 <= body["fraud_probability"] <= 1.0:
                resp.failure("probability out of range")
            elif body["transaction_id"] != payload["transaction_id"]:
                resp.failure("transaction id mismatch")
            else:
                resp.success()
                events.request.fire(
                    request_type="MODEL",
                    name="server_latency_ms",
                    response_time=body["latency_ms"],
                    response_length=0,
                    exception=None,
                    context={"label": label},
                )

    @tag("health")
    @task(1)
    def health(self) -> None:
        self.client.get("/health", name="/health")
