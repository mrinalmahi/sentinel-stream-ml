"""Non-blocking prediction logging to PostgreSQL.

``/predict`` only enqueues a record; a background task drains the queue in
batches with ``COPY`` so database latency never shows up in request latency.
If the queue is full (database down/slow) records are dropped and counted.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from datetime import UTC, datetime

from prometheus_client import Counter, Gauge

log = logging.getLogger("api.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id                BIGSERIAL PRIMARY KEY,
    transaction_id    TEXT        NOT NULL,
    account_id        TEXT        NOT NULL,
    event_ts          TIMESTAMPTZ NOT NULL,
    scored_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    amount            DOUBLE PRECISION NOT NULL,
    merchant_category TEXT        NOT NULL,
    channel           TEXT        NOT NULL,
    features          JSONB       NOT NULL,
    fraud_probability DOUBLE PRECISION NOT NULL,
    is_fraud          BOOLEAN     NOT NULL,
    threshold         DOUBLE PRECISION NOT NULL,
    model_version     TEXT        NOT NULL,
    latency_ms        DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_scored_at ON predictions (scored_at);
CREATE INDEX IF NOT EXISTS idx_predictions_account ON predictions (account_id, event_ts);
"""

COLUMNS = (
    "transaction_id",
    "account_id",
    "event_ts",
    "scored_at",
    "amount",
    "merchant_category",
    "channel",
    "features",
    "fraud_probability",
    "is_fraud",
    "threshold",
    "model_version",
    "latency_ms",
)

LOGGED = Counter("api_prediction_log_rows_total", "Prediction rows written to PostgreSQL")
DROPPED = Counter("api_prediction_log_dropped_total", "Prediction rows dropped (queue full/error)")
QUEUE = Gauge("api_prediction_log_queue_size", "Prediction rows waiting to be written")


class PredictionLogger:
    def __init__(
        self, dsn: str, max_queue: int = 20_000, batch_size: int = 500, flush_interval: float = 0.5
    ) -> None:
        self.dsn = dsn
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.queue: asyncio.Queue[tuple] = asyncio.Queue(maxsize=max_queue)
        self.pool = None
        self._task: asyncio.Task | None = None

    @property
    def connected(self) -> bool:
        return self.pool is not None

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        if self.pool is not None:
            await self._flush_remaining()
            await self.pool.close()

    def log(
        self,
        txn: dict,
        features: dict[str, float],
        proba: float,
        is_fraud: bool,
        threshold: float,
        model_version: str,
        latency_ms: float,
    ) -> None:
        record = (
            txn["transaction_id"],
            txn["account_id"],
            datetime.fromtimestamp(float(txn["timestamp"]), tz=UTC),
            datetime.now(UTC),
            float(txn["amount"]),
            txn["merchant_category"],
            txn["channel"],
            json.dumps(features),
            proba,
            is_fraud,
            threshold,
            model_version,
            latency_ms,
        )
        try:
            self.queue.put_nowait(record)
        except asyncio.QueueFull:
            DROPPED.inc()

    async def ping(self) -> bool:
        if self.pool is None:
            return False
        try:
            async with self.pool.acquire() as conn:
                await conn.fetchval("SELECT 1")
            return True
        except Exception:
            return False

    async def _connect(self) -> None:
        import asyncpg

        delay = 1.0
        while self.pool is None:
            try:
                pool = await asyncpg.create_pool(self.dsn, min_size=1, max_size=4)
                async with pool.acquire() as conn:
                    await conn.execute(SCHEMA)
                self.pool = pool
                log.info("connected to PostgreSQL")
            except Exception as exc:
                log.warning("PostgreSQL unavailable (%s); retrying in %.0fs", exc, delay)
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30.0)

    async def _run(self) -> None:
        await self._connect()
        while True:
            batch = [await self.queue.get()]
            deadline = asyncio.get_running_loop().time() + self.flush_interval
            while len(batch) < self.batch_size:
                timeout = deadline - asyncio.get_running_loop().time()
                if timeout <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), timeout))
                except TimeoutError:
                    break
            QUEUE.set(self.queue.qsize())
            await self._write(batch)

    async def _write(self, batch: list[tuple]) -> None:
        try:
            async with self.pool.acquire() as conn:
                await conn.copy_records_to_table("predictions", records=batch, columns=COLUMNS)
            LOGGED.inc(len(batch))
        except Exception as exc:
            DROPPED.inc(len(batch))
            log.error("failed to write %d prediction rows: %s", len(batch), exc)

    async def _flush_remaining(self) -> None:
        batch = []
        while not self.queue.empty():
            batch.append(self.queue.get_nowait())
        if batch:
            await self._write(batch)
