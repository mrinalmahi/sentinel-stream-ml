"""Async fraud-scoring API.

``POST /predict``  fetch online features from Redis (one pipelined round trip),
                   run ONNX Runtime inference, enqueue a prediction log row for
                   PostgreSQL and return the decision.
``GET  /health``   dependency and model status (503 until ready).
``GET  /metrics``  Prometheus exposition.
``GET  /model``    metadata of the model being served.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager, suppress

import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from api.db import PredictionLogger
from api.model import ModelManager
from common.config import get_settings
from common.feature_store import RedisFeatureStore
from common.features import FEATURE_NAMES
from common.schemas import PredictionResponse, TransactionRequest

log = logging.getLogger("api")

LATENCY_BUCKETS = (
    0.0005,
    0.001,
    0.002,
    0.003,
    0.005,
    0.0075,
    0.01,
    0.015,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
)
REQUEST_LATENCY = Histogram(
    "api_request_duration_seconds", "HTTP request latency", ["endpoint"], buckets=LATENCY_BUCKETS
)
HTTP_REQUESTS = Counter("api_http_requests_total", "HTTP requests", ["endpoint", "status"])
FEATURE_LATENCY = Histogram(
    "api_feature_fetch_seconds", "Redis feature fetch latency", buckets=LATENCY_BUCKETS
)
INFERENCE_LATENCY = Histogram(
    "api_inference_seconds", "ONNX Runtime inference latency", buckets=LATENCY_BUCKETS
)
PREDICTIONS = Counter("api_predictions_total", "Predictions served", ["decision", "model_version"])
FRAUD_SCORE = Histogram(
    "api_fraud_probability",
    "Distribution of predicted fraud probability",
    buckets=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0),
)
MODEL_INFO = Gauge(
    "api_model_info", "Model currently served (value is always 1)", ["model_version"]
)
MODEL_THRESHOLD = Gauge("api_model_threshold", "Decision threshold of the served model")


async def _reload_loop(app: FastAPI, interval: float = 10.0) -> None:
    manager: ModelManager = app.state.models
    while True:
        try:
            if await asyncio.to_thread(manager.load_if_changed):
                MODEL_INFO.clear()
                MODEL_INFO.labels(manager.current.version).set(1)
                MODEL_THRESHOLD.set(manager.current.threshold)
        except Exception:
            log.exception("model reload failed")
        await asyncio.sleep(interval)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    app.state.redis = aioredis.from_url(settings.redis_url, max_connections=256)
    app.state.store = RedisFeatureStore(app.state.redis, settings)
    app.state.models = ModelManager(settings.model_dir)
    app.state.pred_log = PredictionLogger(settings.postgres_dsn)
    await app.state.pred_log.start()
    reload_task = asyncio.create_task(_reload_loop(app))
    yield
    reload_task.cancel()
    with suppress(asyncio.CancelledError):
        await reload_task
    await app.state.pred_log.stop()
    await app.state.redis.aclose()


app = FastAPI(title="sentinel-stream-ml", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    endpoint = request.url.path
    REQUEST_LATENCY.labels(endpoint).observe(time.perf_counter() - start)
    HTTP_REQUESTS.labels(endpoint, str(response.status_code)).inc()
    return response


@app.post("/predict", response_model=PredictionResponse)
async def predict(txn: TransactionRequest, request: Request) -> PredictionResponse:
    start = time.perf_counter()
    state = request.app.state
    if not state.models.ready:
        raise HTTPException(status_code=503, detail="model not loaded yet")
    payload = txn.model_dump()

    t_feat = time.perf_counter()
    try:
        features = await state.store.features_for(payload)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"feature store unavailable: {exc}") from exc
    FEATURE_LATENCY.observe(time.perf_counter() - t_feat)

    t_inf = time.perf_counter()
    proba, model = state.models.predict_proba(features)
    INFERENCE_LATENCY.observe(time.perf_counter() - t_inf)

    is_fraud = proba >= model.threshold
    latency_ms = (time.perf_counter() - start) * 1000
    PREDICTIONS.labels("fraud" if is_fraud else "legit", model.version).inc()
    FRAUD_SCORE.observe(proba)
    state.pred_log.log(
        payload,
        dict(zip(FEATURE_NAMES, features, strict=True)),
        proba,
        is_fraud,
        model.threshold,
        model.version,
        latency_ms,
    )
    return PredictionResponse(
        transaction_id=txn.transaction_id,
        fraud_probability=round(proba, 6),
        is_fraud=is_fraud,
        threshold=model.threshold,
        model_version=model.version,
        latency_ms=round(latency_ms, 3),
    )


@app.get("/health")
async def health(request: Request) -> JSONResponse:
    state = request.app.state
    try:
        redis_ok = bool(await state.redis.ping())
    except Exception:
        redis_ok = False
    postgres_ok = await state.pred_log.ping()
    model = state.models.current
    ready = redis_ok and model is not None
    body = {
        "status": "ok" if ready and postgres_ok else ("degraded" if ready else "unavailable"),
        "redis": redis_ok,
        "postgres": postgres_ok,
        "model_loaded": model is not None,
        "model_version": model.version if model else None,
    }
    return JSONResponse(body, status_code=200 if ready else 503)


@app.get("/model")
async def model_info(request: Request) -> dict:
    model = request.app.state.models.current
    if model is None:
        raise HTTPException(status_code=503, detail="model not loaded yet")
    return model.metadata


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
