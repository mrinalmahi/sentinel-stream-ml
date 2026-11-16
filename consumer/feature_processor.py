"""Stream consumer that maintains real-time sliding-window features in Redis.

Reads transactions from Redpanda in micro-batches, applies them to the
Redis feature store (``common.feature_store``) and commits offsets only after
the batch is durably written (at-least-once; the store is idempotent per
transaction id).

Optionally (``SCORING_URL``) each transaction is first sent to the prediction
API so the live stream is scored *before* it updates the account's features –
the same ordering the training pipeline uses. Transactions of one account are
processed strictly in order; different accounts are processed concurrently.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from collections import defaultdict

from prometheus_client import Counter, Gauge, Histogram, start_http_server

from common.config import get_settings
from common.feature_store import RedisFeatureStore

log = logging.getLogger("consumer")

EVENTS = Counter("consumer_events_total", "Transactions applied to the feature store", ["result"])
LABELS = Counter("consumer_ground_truth_total", "Simulator ground-truth labels seen", ["is_fraud"])
BATCH_SECONDS = Histogram(
    "consumer_batch_seconds",
    "Time to process one micro-batch",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
BATCH_SIZE = Histogram(
    "consumer_batch_size",
    "Records per micro-batch",
    buckets=(1, 5, 10, 25, 50, 100, 250, 500, 1000),
)
EVENT_LAG = Gauge("consumer_event_lag_seconds", "Wall clock minus newest event timestamp")
SCORING = Counter("consumer_scoring_requests_total", "Calls to the prediction API", ["status"])


class FeatureProcessor:
    def __init__(
        self,
        store: RedisFeatureStore,
        scoring_url: str | None = None,
        scoring_concurrency: int = 64,
    ) -> None:
        self.store = store
        self.scoring_url = scoring_url
        self._http = None
        self._sem = asyncio.Semaphore(scoring_concurrency)

    async def start(self) -> None:
        if self.scoring_url:
            import httpx

            self._http = httpx.AsyncClient(timeout=2.0)

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()

    async def process_batch(self, txns: list[dict]) -> int:
        if not txns:
            return 0
        start = time.perf_counter()
        for t in txns:
            LABELS.labels(str(t.get("is_fraud", 0))).inc()
        if self._http is None:
            applied = await self.store.update_many(txns)
        else:
            by_account: dict[str, list[dict]] = defaultdict(list)
            for t in txns:
                by_account[t["account_id"]].append(t)
            results = await asyncio.gather(
                *(self._score_then_update(group) for group in by_account.values())
            )
            applied = sum(results)
        EVENTS.labels("applied").inc(applied)
        EVENTS.labels("duplicate").inc(len(txns) - applied)
        BATCH_SECONDS.observe(time.perf_counter() - start)
        BATCH_SIZE.observe(len(txns))
        EVENT_LAG.set(max(0.0, time.time() - max(t["timestamp"] for t in txns)))
        return applied

    async def _score_then_update(self, group: list[dict]) -> int:
        applied = 0
        for txn in group:
            await self._score(txn)
            applied += int(await self.store.update(txn))
        return applied

    async def _score(self, txn: dict) -> None:
        payload = {k: v for k, v in txn.items() if k not in ("is_fraud", "fraud_pattern", "drift")}
        async with self._sem:
            try:
                resp = await self._http.post(self.scoring_url, json=payload)
                SCORING.labels(str(resp.status_code)).inc()
            except Exception as exc:
                SCORING.labels("error").inc()
                log.debug("scoring failed for %s: %s", txn["transaction_id"], exc)


async def run(args: argparse.Namespace) -> None:
    import redis.asyncio as aioredis
    from aiokafka import AIOKafkaConsumer

    settings = get_settings()
    start_http_server(args.metrics_port)
    redis = aioredis.from_url(settings.redis_url)
    processor = FeatureProcessor(RedisFeatureStore(redis, settings), args.scoring_url)
    await processor.start()

    consumer = AIOKafkaConsumer(
        settings.kafka_topic,
        bootstrap_servers=settings.kafka_bootstrap,
        group_id=settings.kafka_group_id,
        enable_auto_commit=False,
        auto_offset_reset="earliest",
        value_deserializer=lambda b: json.loads(b),
        max_poll_records=args.max_batch,
    )
    for attempt in range(30):  # topic may not exist until the producer starts
        try:
            await consumer.start()
            break
        except Exception as exc:
            log.warning("kafka not ready (%s), retry %d", exc, attempt + 1)
            await asyncio.sleep(2)
    log.info(
        "consuming %s as %s (scoring=%s)",
        settings.kafka_topic,
        settings.kafka_group_id,
        args.scoring_url or "off",
    )
    total = 0
    try:
        while args.max_events is None or total < args.max_events:
            batches = await consumer.getmany(timeout_ms=500, max_records=args.max_batch)
            txns = [msg.value for records in batches.values() for msg in records]
            if not txns:
                continue
            await processor.process_batch(txns)
            await consumer.commit()
            total += len(txns)
            if total % 10_000 < len(txns):
                log.info("processed %d transactions", total)
    finally:
        await consumer.stop()
        await processor.close()
        await redis.aclose()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Kafka -> Redis sliding-window feature processor")
    p.add_argument(
        "--scoring-url",
        default=os.getenv("SCORING_URL") or None,
        help="POST each transaction to this /predict URL before updating features",
    )
    p.add_argument("--max-batch", type=int, default=500)
    p.add_argument("--max-events", type=int, default=None)
    p.add_argument("--metrics-port", type=int, default=9101)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=get_settings().log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per scored txn otherwise
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
