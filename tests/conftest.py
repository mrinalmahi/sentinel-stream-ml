from __future__ import annotations

import fakeredis
import pytest

from common.config import Settings
from producer.stream import TransactionGenerator


@pytest.fixture
def settings(tmp_path, monkeypatch) -> Settings:
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("REDIS_KEY_PREFIX", "test")
    return Settings()


@pytest.fixture
async def redis_client():
    client = fakeredis.FakeAsyncRedis()
    yield client
    await client.flushall()
    await client.aclose()


@pytest.fixture
def txns() -> list[dict]:
    gen = TransactionGenerator(n_accounts=200, rate=20, seed=3, start_ts=1.8e9)
    return gen.take(3000)
