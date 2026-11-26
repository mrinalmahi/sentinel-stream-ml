import math
from collections import defaultdict

import numpy as np
import pytest

from common.feature_store import RedisFeatureStore
from common.features import (
    FEATURE_NAMES,
    HISTORY_DEPTH_CAP,
    AccountState,
    apply_transaction,
    compute_features,
    haversine_km,
)


def _txn(ts, amount=20.0, device="d1", lat=52.52, lon=13.40, merchant="m1", tx=None):
    return {
        "transaction_id": tx or f"tx-{ts}",
        "account_id": "acct-1",
        "timestamp": ts,
        "amount": amount,
        "merchant_id": merchant,
        "merchant_category": "grocery",
        "channel": "pos",
        "device_id": device,
        "lat": lat,
        "lon": lon,
    }


def feat(vec, name):
    return vec[FEATURE_NAMES.index(name)]


def test_haversine_berlin_paris():
    assert haversine_km(52.52, 13.405, 48.857, 2.352) == pytest.approx(878, rel=0.01)


def test_cold_account_defaults():
    vec = compute_features(AccountState(), _txn(1000.0))
    assert len(vec) == len(FEATURE_NAMES)
    assert feat(vec, "txn_count_1h") == 0
    assert feat(vec, "amount_zscore") == 0
    assert feat(vec, "is_new_device") == 1
    assert feat(vec, "geo_distance_km") == 0


def test_sliding_windows_exclude_current_and_expired_events():
    state = AccountState()
    for ts in (0.0, 3000.0, 3550.0, 3590.0):
        apply_transaction(state, _txn(ts, merchant=f"m{int(ts)}"))
    vec = compute_features(state, _txn(3600.0))
    assert feat(vec, "txn_count_1m") == 2  # 3550, 3590
    assert feat(vec, "txn_count_10m") == 3  # + 3000
    assert feat(vec, "txn_count_1h") == 4  # 0.0 is exactly 1h old -> included
    assert feat(vec, "distinct_merchants_1h") == 4
    vec_later = compute_features(state, _txn(3700.0))
    assert feat(vec_later, "txn_count_1h") == 3


def test_running_stats_match_numpy():
    amounts = [12.5, 40.0, 7.25, 99.0, 23.0, 15.5]
    state = AccountState()
    for i, a in enumerate(amounts):
        apply_transaction(state, _txn(float(i * 100), amount=a))
    assert state.mean == pytest.approx(np.mean(amounts))
    assert state.std == pytest.approx(np.std(amounts, ddof=1))
    vec = compute_features(state, _txn(1000.0, amount=200.0))
    expected = (200.0 - np.mean(amounts)) / np.std(amounts, ddof=1)
    assert feat(vec, "amount_zscore") == pytest.approx(expected)


def test_impossible_travel_and_new_device():
    state = AccountState()
    apply_transaction(state, _txn(0.0))
    vec = compute_features(state, _txn(600.0, device="evil", lat=40.71, lon=-74.0))
    assert feat(vec, "is_new_device") == 1
    assert feat(vec, "geo_distance_km") > 6000
    assert feat(vec, "geo_velocity_kmh") > 1000


def test_history_depth_is_capped():
    state = AccountState()
    for i in range(HISTORY_DEPTH_CAP * 3):
        apply_transaction(state, _txn(float(i * 10)))
    vec = compute_features(state, _txn(10_000.0))
    assert feat(vec, "log_history_depth") == pytest.approx(math.log1p(HISTORY_DEPTH_CAP))


async def test_redis_store_matches_in_memory_replay(redis_client, settings, txns):
    """Training/serving parity: Redis state yields identical feature vectors."""
    store = RedisFeatureStore(redis_client, settings)
    memory: dict[str, AccountState] = defaultdict(AccountState)
    for txn in txns[:1500]:
        online = await store.features_for(txn)
        offline = compute_features(memory[txn["account_id"]], txn)
        assert online == pytest.approx(offline, abs=1e-9)
        apply_transaction(memory[txn["account_id"]], txn)
        assert await store.update(txn)


async def test_redis_updates_are_idempotent(redis_client, settings):
    store = RedisFeatureStore(redis_client, settings)
    t = _txn(100.0)
    assert await store.update(t) is True
    assert await store.update(t) is False
    state, known = await store.get_state("acct-1", 200.0, "d1")
    assert state.n == 1 and known


async def test_update_many_preserves_order(redis_client, settings, txns):
    store = RedisFeatureStore(redis_client, settings)
    applied = await store.update_many(txns[:500])
    assert applied == 500
    assert await store.update_many(txns[:500]) == 0
