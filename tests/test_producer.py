import statistics

from common.schemas import Transaction
from producer.stream import FRAUD_PATTERNS, TransactionGenerator


def test_generator_is_deterministic():
    a = TransactionGenerator(n_accounts=100, seed=5, start_ts=0).take(500)
    b = TransactionGenerator(n_accounts=100, seed=5, start_ts=0).take(500)
    assert a == b


def test_events_are_time_ordered_and_valid(txns):
    assert all(x["timestamp"] <= y["timestamp"] for x, y in zip(txns, txns[1:], strict=False))
    for txn in txns:
        Transaction.model_validate(txn)


def test_fraud_rate_and_patterns_are_realistic():
    txns = TransactionGenerator(n_accounts=2000, seed=1, start_ts=0).take(60_000)
    fraud_rate = sum(t["is_fraud"] for t in txns) / len(txns)
    assert 0.005 < fraud_rate < 0.04
    seen = {t["fraud_pattern"] for t in txns if t["is_fraud"]}
    assert seen == set(FRAUD_PATTERNS)
    assert all(t["fraud_pattern"] is None for t in txns if not t["is_fraud"])


def test_drift_mode_shifts_the_distribution():
    normal = TransactionGenerator(n_accounts=1000, seed=2, start_ts=0).take(30_000)
    drifted = TransactionGenerator(n_accounts=1000, seed=2, start_ts=0, drift=True).take(30_000)

    def legit_median(rows):
        return statistics.median(t["amount"] for t in rows if not t["is_fraud"])

    def online_share(rows):
        return sum(t["channel"] == "online" for t in rows) / len(rows)

    def fraud_rate(rows):
        return sum(t["is_fraud"] for t in rows) / len(rows)

    # amounts inflate, partly offset by the shift towards cheap digital goods
    assert legit_median(drifted) > 1.1 * legit_median(normal)
    assert online_share(drifted) > online_share(normal) + 0.15
    assert fraud_rate(drifted) > 1.5 * fraud_rate(normal)
    assert all(t["drift"] for t in drifted)


def test_drift_can_be_toggled_live():
    gen = TransactionGenerator(n_accounts=100, seed=4, start_ts=0)
    assert not any(t["drift"] for t in gen.take(200))
    gen.drift = True
    later = gen.take(400)
    assert later[-1]["drift"]
