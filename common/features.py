"""Single source of truth for model features (training/serving parity).

Every feature is a pure function of

* the transaction being scored, and
* the account's state *before* that transaction: lifetime running amount
  statistics, last known location/time, recent events inside the longest
  sliding window, and whether the device is already trusted.

The stream consumer persists that state in Redis (see ``feature_store``), the
API reads it back at request time, and the training pipeline replays the
simulated stream through an in-memory ``AccountState`` – all three call
``compute_features`` so the model sees identical inputs online and offline.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

FEATURE_NAMES: list[str] = [
    "amount",
    "log_amount",
    "merchant_risk",
    "is_online",
    "txn_count_1m",
    "txn_count_10m",
    "txn_count_1h",
    "amount_sum_1h",
    "distinct_merchants_1h",
    "amount_zscore",
    "amount_to_mean_ratio",
    "log_seconds_since_last",
    "geo_distance_km",
    "geo_velocity_kmh",
    "is_new_device",
    "log_history_depth",
]

WINDOWS_SECONDS = {"1m": 60, "10m": 600, "1h": 3600}
HORIZON_SECONDS = max(WINDOWS_SECONDS.values())
MAX_GAP_SECONDS = 7 * 24 * 3600
MAX_VELOCITY_KMH = 5000.0
# Lifetime counts grow forever in a live system; a capped "how much history do we
# have" signal keeps the feature stationary once an account is warmed up.
HISTORY_DEPTH_CAP = 20

# Prior risk per merchant category (would come from historical chargebacks).
MERCHANT_RISK: dict[str, float] = {
    "grocery": 0.02,
    "restaurant": 0.03,
    "fuel": 0.04,
    "retail": 0.05,
    "travel": 0.08,
    "electronics": 0.15,
    "digital_goods": 0.20,
    "gift_cards": 0.35,
    "jewelry": 0.30,
    "crypto": 0.40,
    "gambling": 0.30,
}


@dataclass
class AccountState:
    """Per-account state as of just before the transaction being scored."""

    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    last_ts: float | None = None
    last_lat: float | None = None
    last_lon: float | None = None
    # (timestamp, amount, merchant_id) for events inside HORIZON_SECONDS
    recent: list[tuple[float, float, str]] = field(default_factory=list)
    devices: set[str] = field(default_factory=set)

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else 0.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def compute_features(
    state: AccountState, txn: Mapping, device_known: bool | None = None
) -> list[float]:
    """Return the feature vector (ordered as ``FEATURE_NAMES``) for ``txn``."""
    ts = float(txn["timestamp"])
    amount = float(txn["amount"])
    if device_known is None:
        device_known = txn["device_id"] in state.devices

    counts = dict.fromkeys(WINDOWS_SECONDS, 0)
    sum_1h = 0.0
    merchants_1h: set[str] = set()
    for ev_ts, ev_amount, ev_merchant in state.recent:
        age = ts - ev_ts
        if age <= 0 or age > HORIZON_SECONDS:
            continue
        for name, width in WINDOWS_SECONDS.items():
            if age <= width:
                counts[name] += 1
        sum_1h += ev_amount
        merchants_1h.add(ev_merchant)

    if state.n >= 3:
        zscore = (amount - state.mean) / max(state.std, 1.0)
        zscore = max(-10.0, min(50.0, zscore))
    else:
        zscore = 0.0
    ratio = amount / state.mean if state.n >= 1 and state.mean > 0 else 1.0

    if state.last_ts is None:
        gap = float(MAX_GAP_SECONDS)
        distance = 0.0
    else:
        gap = min(max(ts - state.last_ts, 0.0), float(MAX_GAP_SECONDS))
        distance = haversine_km(
            state.last_lat, state.last_lon, float(txn["lat"]), float(txn["lon"])
        )
    velocity = min(distance / (max(gap, 60.0) / 3600.0), MAX_VELOCITY_KMH)

    return [
        amount,
        math.log1p(amount),
        MERCHANT_RISK.get(txn["merchant_category"], 0.1),
        1.0 if txn["channel"] == "online" else 0.0,
        float(counts["1m"]),
        float(counts["10m"]),
        float(counts["1h"]),
        sum_1h,
        float(len(merchants_1h)),
        zscore,
        min(ratio, 100.0),
        math.log1p(gap),
        distance,
        velocity,
        0.0 if device_known else 1.0,
        math.log1p(min(state.n, HISTORY_DEPTH_CAP)),
    ]


def apply_transaction(state: AccountState, txn: Mapping) -> None:
    """In-memory mirror of the Redis update script in ``feature_store``."""
    ts = float(txn["timestamp"])
    x = float(txn["amount"])
    state.n += 1
    delta = x - state.mean
    state.mean += delta / state.n
    state.m2 += delta * (x - state.mean)
    if state.last_ts is None or ts >= state.last_ts:
        state.last_ts = ts
        state.last_lat = float(txn["lat"])
        state.last_lon = float(txn["lon"])
    state.recent.append((ts, x, txn["merchant_id"]))
    newest = state.last_ts
    if len(state.recent) > 64 or state.recent[0][0] < newest - HORIZON_SECONDS:
        state.recent = [e for e in state.recent if e[0] >= newest - HORIZON_SECONDS]
    state.devices.add(txn["device_id"])
