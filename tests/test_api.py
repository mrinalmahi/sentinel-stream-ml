from types import SimpleNamespace

import httpx
import pytest

from api.main import app
from common.feature_store import RedisFeatureStore
from common.features import FEATURE_NAMES


class StubModels:
    """Stands in for ModelManager: probability rises with the new-device flag."""

    def __init__(self, ready=True):
        self.current = (
            SimpleNamespace(version="vtest", threshold=0.5, metadata={"model_version": "vtest"})
            if ready
            else None
        )

    @property
    def ready(self):
        return self.current is not None

    def predict_proba(self, features):
        new_device = features[FEATURE_NAMES.index("is_new_device")]
        return (0.9 if new_device else 0.1), self.current


class StubLogger:
    def __init__(self):
        self.rows = []

    def log(self, *args):
        self.rows.append(args)

    async def ping(self):
        return True


@pytest.fixture
async def client(redis_client, settings):
    app.state.redis = redis_client
    app.state.store = RedisFeatureStore(redis_client, settings)
    app.state.models = StubModels()
    app.state.pred_log = StubLogger()
    transport = httpx.ASGITransport(app=app)  # lifespan not run: state injected above
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def payload(**overrides):
    body = {
        "transaction_id": "tx-1",
        "account_id": "acct-000001",
        "timestamp": 1.8e9,
        "amount": 42.0,
        "merchant_id": "m-00001",
        "merchant_category": "grocery",
        "channel": "pos",
        "device_id": "dev-a",
        "lat": 52.5,
        "lon": 13.4,
    }
    body.update(overrides)
    return body


async def test_predict_uses_online_features_and_logs(client):
    store = app.state.store
    await store.update({**payload(), "transaction_id": "tx-0", "timestamp": 1.8e9 - 60})

    known = await client.post("/predict", json=payload())
    assert known.status_code == 200
    body = known.json()
    assert body["is_fraud"] is False
    assert body["model_version"] == "vtest"
    assert body["latency_ms"] >= 0

    unknown = await client.post("/predict", json=payload(transaction_id="tx-2", device_id="x"))
    assert unknown.json()["is_fraud"] is True
    assert len(app.state.pred_log.rows) == 2
    logged_features = app.state.pred_log.rows[0][1]
    assert set(logged_features) == set(FEATURE_NAMES)
    assert logged_features["txn_count_1m"] == 1


async def test_predict_validates_payload(client):
    resp = await client.post("/predict", json=payload(amount=-5))
    assert resp.status_code == 422
    resp = await client.post("/predict", json=payload(merchant_category="spaceships"))
    assert resp.status_code == 422


async def test_predict_returns_503_without_model(client):
    app.state.models = StubModels(ready=False)
    resp = await client.post("/predict", json=payload())
    assert resp.status_code == 503
    health = await client.get("/health")
    assert health.status_code == 503
    assert health.json()["model_loaded"] is False


async def test_health_and_metrics(client):
    health = await client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "redis": True,
        "postgres": True,
        "model_loaded": True,
        "model_version": "vtest",
    }
    await client.post("/predict", json=payload())
    metrics = (await client.get("/metrics")).text
    assert "api_predictions_total" in metrics
    assert 'api_request_duration_seconds_bucket{endpoint="/predict"' in metrics


def test_prediction_logger_buffers_and_drops_when_full():
    from api.db import PredictionLogger

    logger = PredictionLogger("postgresql://unused", max_buffer=2)
    txn = payload()
    for _ in range(3):
        logger.log(txn, {"amount": 42.0}, 0.1, False, 0.5, "vtest", 1.0)
    assert len(logger.buffer) == 2
    assert len(logger._take(10)) == 2 and not logger.buffer
