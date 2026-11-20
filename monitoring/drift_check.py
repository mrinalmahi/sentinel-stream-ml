"""Data & prediction drift monitoring worker (Evidently AI).

Every ``--interval`` seconds:

1. Load the reference sample the trainer published next to the served model
   (``MODEL_DIR/reference.parquet`` – features + model score on holdout data).
2. Pull the most recent live predictions *of that same model version* from
   PostgreSQL (features as computed online + the served score).
3. Run an Evidently report: ``DataDriftPreset`` over every model feature and a
   ``ColumnDriftMetric`` on the prediction score.
4. Export the results as Prometheus metrics (port 9102) and write the HTML
   report to ``REPORT_DIR``.
5. If drift persists for ``--consecutive`` checks, record a ``drift_events``
   row, POST an alert to ``ALERT_WEBHOOK_URL`` (optional) and push a retraining
   request onto the Redis queue the trainer service listens on. A Redis
   cooldown key prevents retraining storms.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from prometheus_client import Counter, Gauge, Histogram, start_http_server

from common.config import Settings, get_settings
from common.features import FEATURE_NAMES

log = logging.getLogger("monitoring")

DRIFT_SHARE = Gauge("drift_share_of_drifted_features", "Share of features flagged as drifted")
DRIFTED_FEATURES = Gauge("drift_drifted_features", "Number of features flagged as drifted")
DATASET_DRIFT = Gauge("drift_dataset_drift", "1 if dataset-level drift is detected")
FEATURE_SCORE = Gauge("drift_feature_score", "Per-feature drift statistic", ["feature", "stattest"])
FEATURE_DETECTED = Gauge("drift_feature_detected", "1 if the feature drifted", ["feature"])
PREDICTION_SCORE = Gauge("drift_prediction_score", "Drift statistic of the model score")
PREDICTION_DETECTED = Gauge("drift_prediction_detected", "1 if the model score drifted")
MEAN_SCORE = Gauge("drift_mean_fraud_probability", "Mean model score", ["window"])
WINDOW_ROWS = Gauge("drift_current_window_rows", "Live rows in the evaluated window")
LAST_CHECK = Gauge("drift_last_check_timestamp_seconds", "Unix time of the last completed check")
CONSECUTIVE = Gauge("drift_consecutive_detections", "Consecutive checks with drift")
CHECKS = Counter("drift_checks_total", "Drift checks run", ["outcome"])
ALERTS = Counter("drift_alerts_total", "Drift alerts raised")
RETRAINS = Counter("drift_retraining_triggered_total", "Retraining requests sent")
CHECK_SECONDS = Histogram(
    "drift_check_duration_seconds",
    "Duration of one drift check",
    buckets=(0.5, 1, 2, 5, 10, 20, 30, 60),
)

EVENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS drift_events (
    id                 BIGSERIAL PRIMARY KEY,
    detected_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    model_version      TEXT        NOT NULL,
    drift_share        DOUBLE PRECISION NOT NULL,
    drifted_features   JSONB       NOT NULL,
    prediction_drift   BOOLEAN     NOT NULL,
    prediction_score   DOUBLE PRECISION,
    window_rows        INTEGER     NOT NULL,
    action             TEXT        NOT NULL
);
"""


@dataclass
class DriftResult:
    drift_share: float
    n_drifted: int
    dataset_drift: bool
    prediction_drift: bool
    prediction_score: float | None
    features: dict[str, dict] = field(default_factory=dict)

    @property
    def drifted_features(self) -> list[str]:
        return [f for f, v in self.features.items() if v["drift_detected"]]


def compute_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    drift_share_threshold: float = 0.3,
    html_path: str | None = None,
) -> DriftResult:
    """Run Evidently on reference vs current (both need FEATURE_NAMES + 'prediction')."""
    from evidently.metric_preset import DataDriftPreset
    from evidently.metrics import ColumnDriftMetric
    from evidently.report import Report

    cols = [*FEATURE_NAMES, "prediction"]
    report = Report(
        metrics=[
            DataDriftPreset(columns=FEATURE_NAMES, drift_share=drift_share_threshold),
            ColumnDriftMetric(column_name="prediction"),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report.run(
            reference_data=reference[cols].astype(float), current_data=current[cols].astype(float)
        )
    if html_path:
        report.save_html(html_path)

    dataset, table, prediction = {}, {}, {}
    for metric in report.as_dict()["metrics"]:
        name, result = metric["metric"], metric["result"]
        if name == "DatasetDriftMetric":
            dataset = result
        elif name == "DataDriftTable":
            table = result.get("drift_by_columns", {})
        elif name == "ColumnDriftMetric":
            prediction = result
    features = {
        col: {
            "drift_score": float(info["drift_score"]),
            "drift_detected": bool(info["drift_detected"]),
            "stattest": info.get("stattest_name", ""),
        }
        for col, info in table.items()
    }
    return DriftResult(
        drift_share=float(dataset.get("share_of_drifted_columns", 0.0)),
        n_drifted=int(dataset.get("number_of_drifted_columns", 0)),
        dataset_drift=bool(dataset.get("dataset_drift", False)),
        prediction_drift=bool(prediction.get("drift_detected", False)),
        prediction_score=float(prediction["drift_score"]) if prediction else None,
        features=features,
    )


def is_drifting(result: DriftResult) -> bool:
    return result.dataset_drift or result.prediction_drift


def export_metrics(result: DriftResult, reference: pd.DataFrame, current: pd.DataFrame) -> None:
    DRIFT_SHARE.set(result.drift_share)
    DRIFTED_FEATURES.set(result.n_drifted)
    DATASET_DRIFT.set(int(result.dataset_drift))
    PREDICTION_DETECTED.set(int(result.prediction_drift))
    if result.prediction_score is not None:
        PREDICTION_SCORE.set(result.prediction_score)
    for feature, info in result.features.items():
        FEATURE_SCORE.labels(feature, info["stattest"]).set(info["drift_score"])
        FEATURE_DETECTED.labels(feature).set(int(info["drift_detected"]))
    MEAN_SCORE.labels("reference").set(float(reference["prediction"].mean()))
    MEAN_SCORE.labels("current").set(float(current["prediction"].mean()))
    WINDOW_ROWS.set(len(current))


class DriftMonitor:
    def __init__(self, settings: Settings, args: argparse.Namespace) -> None:
        self.settings = settings
        self.args = args
        self.model_dir = Path(settings.model_dir)
        self.reference: pd.DataFrame | None = None
        self.model_version: str | None = None
        self._meta_mtime: float | None = None
        self.consecutive = 0
        self.pool = None
        self.redis = None

    async def start(self) -> None:
        import asyncpg
        import redis.asyncio as aioredis

        self.redis = aioredis.from_url(self.settings.redis_url, decode_responses=True)
        for attempt in range(30):
            try:
                self.pool = await asyncpg.create_pool(
                    self.settings.postgres_dsn, min_size=1, max_size=2
                )
                break
            except Exception as exc:
                log.warning("PostgreSQL not ready (%s), retry %d", exc, attempt + 1)
                await asyncio.sleep(2)
        async with self.pool.acquire() as conn:
            await conn.execute(EVENTS_SCHEMA)

    async def close(self) -> None:
        if self.pool:
            await self.pool.close()
        if self.redis:
            await self.redis.aclose()

    def _refresh_reference(self) -> bool:
        meta_path = self.model_dir / "metadata.json"
        ref_path = self.model_dir / "reference.parquet"
        if not (meta_path.exists() and ref_path.exists()):
            return False
        mtime = meta_path.stat().st_mtime
        if mtime != self._meta_mtime:
            meta = json.loads(meta_path.read_text())
            self.reference = pd.read_parquet(ref_path)
            self.model_version = str(meta["model_version"])
            self._meta_mtime = mtime
            self.consecutive = 0
            CONSECUTIVE.set(0)
            log.info(
                "reference loaded for model %s (%d rows)", self.model_version, len(self.reference)
            )
        return True

    async def _current_window(self) -> pd.DataFrame:
        query = """
            SELECT features, fraud_probability
            FROM predictions
            WHERE model_version = $1 AND event_ts > now() - make_interval(secs => $2)
            ORDER BY id DESC
            LIMIT $3
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                query, self.model_version, float(self.args.window_seconds), self.args.max_rows
            )
        records = []
        for row in rows:
            feats = json.loads(row["features"])
            feats["prediction"] = row["fraud_probability"]
            records.append(feats)
        return pd.DataFrame.from_records(records, columns=[*FEATURE_NAMES, "prediction"])

    async def check_once(self) -> DriftResult | None:
        start = time.perf_counter()
        if not self._refresh_reference():
            log.info("no deployed model/reference yet")
            CHECKS.labels("no_reference").inc()
            return None
        current = await self._current_window()
        if len(current) < self.args.min_rows:
            log.info(
                "only %d live rows for %s (need %d) - skipping",
                len(current),
                self.model_version,
                self.args.min_rows,
            )
            CHECKS.labels("insufficient_data").inc()
            WINDOW_ROWS.set(len(current))
            return None

        html = None
        if self.args.report_dir:
            Path(self.args.report_dir).mkdir(parents=True, exist_ok=True)
            html = str(Path(self.args.report_dir) / "latest_drift_report.html")
        result = await asyncio.to_thread(
            compute_drift, self.reference, current, self.args.drift_share, html
        )
        export_metrics(result, self.reference, current)
        drifting = is_drifting(result)
        self.consecutive = self.consecutive + 1 if drifting else 0
        CONSECUTIVE.set(self.consecutive)
        CHECKS.labels("drift" if drifting else "ok").inc()
        LAST_CHECK.set(time.time())
        CHECK_SECONDS.observe(time.perf_counter() - start)
        log.info(
            "model %s | rows %d | drift share %.2f (%d features) | prediction drift %s "
            "(%.3f) | consecutive %d",
            self.model_version,
            len(current),
            result.drift_share,
            result.n_drifted,
            result.prediction_drift,
            result.prediction_score or 0.0,
            self.consecutive,
        )
        if drifting and self.consecutive >= self.args.consecutive:
            await self._alert(result, len(current))
        return result

    async def _alert(self, result: DriftResult, rows: int) -> None:
        ALERTS.inc()
        action = "alert_only"
        if not self.args.no_retrain:
            cooldown_key = self.settings.redis_key("control", "retrain_cooldown")
            acquired = await self.redis.set(
                cooldown_key, self.model_version or "?", nx=True, ex=self.args.retrain_cooldown
            )
            if acquired:
                request = {
                    "reason": "drift",
                    "model_version": self.model_version,
                    "drift_share": result.drift_share,
                    "drifted_features": result.drifted_features,
                    "prediction_drift": result.prediction_drift,
                    "drift_fraction": 0.6,
                    "requested_at": time.time(),
                }
                await self.redis.rpush(
                    self.settings.redis_key("control", "retrain"), json.dumps(request)
                )
                RETRAINS.inc()
                action = "retrain_requested"
            else:
                action = "retrain_cooldown"
        log.warning(
            "DRIFT ALERT model=%s share=%.2f features=%s prediction_drift=%s -> %s",
            self.model_version,
            result.drift_share,
            result.drifted_features,
            result.prediction_drift,
            action,
        )
        async with self.pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO drift_events (model_version, drift_share, drifted_features, "
                "prediction_drift, prediction_score, window_rows, action) "
                "VALUES ($1, $2, $3::jsonb, $4, $5, $6, $7)",
                self.model_version,
                result.drift_share,
                json.dumps(result.drifted_features),
                result.prediction_drift,
                result.prediction_score,
                rows,
                action,
            )
        if self.args.webhook_url:
            await self._post_webhook(result, action)

    async def _post_webhook(self, result: DriftResult, action: str) -> None:
        import httpx

        text = (
            f":warning: sentinel-stream-ml drift on model {self.model_version}: "
            f"{result.n_drifted} features drifted (share {result.drift_share:.0%}), "
            f"prediction drift={result.prediction_drift}; action={action}"
        )
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                await client.post(self.args.webhook_url, json={"text": text})
        except Exception as exc:
            log.error("alert webhook failed: %s", exc)


async def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    start_http_server(args.metrics_port)
    monitor = DriftMonitor(settings, args)
    await monitor.start()
    try:
        while True:
            try:
                await monitor.check_once()
            except Exception:
                CHECKS.labels("error").inc()
                log.exception("drift check failed")
            if args.once:
                break
            await asyncio.sleep(args.interval)
    finally:
        await monitor.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    env = os.getenv
    p = argparse.ArgumentParser(description="Evidently drift monitor + retraining trigger")
    p.add_argument("--interval", type=float, default=float(env("DRIFT_CHECK_INTERVAL", "60")))
    p.add_argument(
        "--window-seconds", type=float, default=float(env("DRIFT_WINDOW_SECONDS", "600"))
    )
    p.add_argument("--max-rows", type=int, default=int(env("DRIFT_MAX_ROWS", "5000")))
    p.add_argument("--min-rows", type=int, default=int(env("DRIFT_MIN_ROWS", "1000")))
    p.add_argument("--drift-share", type=float, default=float(env("DRIFT_SHARE_THRESHOLD", "0.3")))
    p.add_argument("--consecutive", type=int, default=int(env("DRIFT_CONSECUTIVE", "2")))
    p.add_argument(
        "--retrain-cooldown", type=int, default=int(env("RETRAIN_COOLDOWN_SECONDS", "1800"))
    )
    p.add_argument("--no-retrain", action="store_true", help="alert only, never retrain")
    p.add_argument("--webhook-url", default=env("ALERT_WEBHOOK_URL") or None)
    p.add_argument("--report-dir", default=env("REPORT_DIR", "/reports"))
    p.add_argument("--metrics-port", type=int, default=9102)
    p.add_argument("--once", action="store_true", help="run a single check and exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=get_settings().log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
