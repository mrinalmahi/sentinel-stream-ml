"""Offline dataset construction.

Replays the synthetic stream through the *same* feature function used online
(``common.features.compute_features``) with an in-memory account state, so the
training matrix is exactly what the API would have computed from Redis at the
moment each transaction arrived (point-in-time correct, no leakage).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from common.features import FEATURE_NAMES, AccountState, apply_transaction, compute_features
from producer.stream import TransactionGenerator


def build_dataset(
    n_events: int = 500_000,
    n_accounts: int = 10_000,
    rate: float = 50.0,
    seed: int = 42,
    drift_fraction: float = 0.0,
    burn_in_seconds: float = 3600.0,
    start_ts: float = 1.8e9,
) -> pd.DataFrame:
    """Simulate ``n_events`` transactions and return features + labels.

    ``drift_fraction`` switches the simulator into drift mode for the last
    fraction of the stream (used when retraining after drift is detected).
    The first ``burn_in_seconds`` of simulated time only warm up account state
    and are dropped - mirroring the producer's live backfill, so the sliding
    windows of training rows and live rows are filled the same way.
    """
    gen = TransactionGenerator(n_accounts=n_accounts, rate=rate, seed=seed, start_ts=start_ts)
    states: dict[str, AccountState] = defaultdict(AccountState)
    drift_start = int(n_events * (1 - drift_fraction)) if drift_fraction > 0 else n_events
    warm_until = start_ts + burn_in_seconds

    rows: list[list[float]] = []
    meta: list[tuple] = []
    for i in range(n_events):
        if i == drift_start:
            gen.drift = True
        txn = next(gen)
        state = states[txn["account_id"]]
        if txn["timestamp"] >= warm_until:
            rows.append(compute_features(state, txn))
            meta.append(
                (
                    txn["timestamp"],
                    txn["account_id"],
                    txn["is_fraud"],
                    txn["fraud_pattern"] or "legit",
                    txn["drift"],
                )
            )
        apply_transaction(state, txn)

    df = pd.DataFrame(np.asarray(rows, dtype=np.float32), columns=FEATURE_NAMES)
    meta_df = pd.DataFrame(meta, columns=["timestamp", "account_id", "label", "pattern", "drift"])
    return pd.concat([df, meta_df], axis=1)


def time_split(
    df: pd.DataFrame, valid: float = 0.15, test: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split – never train on the future."""
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    n = len(df)
    a, b = int(n * (1 - valid - test)), int(n * (1 - test))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]
