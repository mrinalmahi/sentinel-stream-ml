"""Synthetic card-transaction stream with realistic fraud patterns.

The generator is a small discrete-event simulator:

* A population of accounts, each with a home city, 1-2 trusted devices, a
  personal spending level, preferred merchant categories and an activity weight.
* Legitimate transactions arrive as a Poisson process (``rate`` per second).
  Legit behaviour includes noise that looks "suspicious" on purpose (travel,
  occasional big purchases, new phones, a minority of accounts that gamble or
  buy crypto) so the classification problem is not trivially separable.
* Fraud is injected as *episodes* on a victim account:

  ``card_testing``      burst of tiny online charges from an unknown device,
                        sometimes followed by a larger cash-out charge.
  ``account_takeover``  new device in a far-away location, 1-3 high-value
                        online purchases in resellable categories.
  ``high_risk_spend``   single very large charge in a high-risk category.
  ``friendly_fraud``    an ordinary-looking purchase later disputed by the
                        cardholder (irreducible label noise).

  Legit in-app purchase sessions (bursts of tiny digital charges on a trusted
  device) deliberately resemble card testing.

* **Drift toggle** – ``drift=True`` shifts the world: amounts inflate, the
  online / digital share grows, customers travel more, fraud is more frequent
  and account-takeover fraudsters keep amounts low to blend in. It can be set
  at start-up (``--drift`` / ``DRIFT_MODE``), after N seconds
  (``--drift-after``) or live through Redis
  (``SET sentinel:control:drift 1``).

The same generator is used offline by the training pipeline with a simulated
clock, so live and training data share one definition of "normal" and "fraud".
"""

from __future__ import annotations

import argparse
import asyncio
import heapq
import json
import logging
import math
import os
import random
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from common.config import get_settings

log = logging.getLogger("producer")

# --------------------------------------------------------------------------- world

HOME_CITIES: list[tuple[str, float, float]] = [
    ("berlin", 52.520, 13.405),
    ("paris", 48.857, 2.352),
    ("madrid", 40.417, -3.704),
    ("rome", 41.903, 12.496),
    ("amsterdam", 52.368, 4.904),
    ("vienna", 48.208, 16.374),
    ("warsaw", 52.230, 21.012),
    ("stockholm", 59.329, 18.069),
    ("lisbon", 38.722, -9.139),
    ("prague", 50.076, 14.438),
    ("dublin", 53.350, -6.260),
    ("munich", 48.135, 11.582),
]

# Far-away locations used by travellers and by remote fraudsters alike.
REMOTE_CITIES: list[tuple[str, float, float]] = [
    ("new_york", 40.713, -74.006),
    ("singapore", 1.352, 103.820),
    ("dubai", 25.205, 55.271),
    ("sao_paulo", -23.551, -46.633),
    ("toronto", 43.653, -79.383),
    ("bangkok", 13.756, 100.502),
    ("cape_town", -33.925, 18.424),
    ("mexico_city", 19.433, -99.133),
    ("istanbul", 41.008, 28.978),
    ("sydney", -33.869, 151.209),
]

# Relative spend level per category (multiplies the account's base amount).
CATEGORY_AMOUNT = {
    "grocery": 1.0,
    "restaurant": 0.8,
    "fuel": 1.2,
    "retail": 1.6,
    "travel": 4.0,
    "electronics": 3.0,
    "digital_goods": 0.4,
    "gift_cards": 1.5,
    "jewelry": 5.0,
    "crypto": 3.0,
    "gambling": 1.0,
}

EVERYDAY_CATEGORIES = [
    "grocery",
    "restaurant",
    "fuel",
    "retail",
    "travel",
    "electronics",
    "digital_goods",
]
EVERYDAY_BASE_WEIGHTS = [0.30, 0.20, 0.12, 0.18, 0.04, 0.06, 0.10]
RISKY_CATEGORIES = ["gift_cards", "jewelry", "crypto", "gambling"]
ONLINE_FIRST = {"digital_goods", "gift_cards", "crypto", "gambling"}

FRAUD_PATTERNS = ("card_testing", "account_takeover", "high_risk_spend", "friendly_fraud")
FRAUD_PATTERN_WEIGHTS = (0.32, 0.33, 0.20, 0.15)


@dataclass
class Account:
    account_id: str
    home: tuple[float, float]
    devices: list[str]
    log_amount: float
    amount_sigma: float
    online_share: float
    category_weights: list[float]
    risky_affinity: float
    activity: float


@dataclass
class Merchant:
    merchant_id: str
    category: str
    lat: float
    lon: float


@dataclass(order=True)
class _Scheduled:
    ts: float
    seq: int
    txn: dict = field(compare=False)


class TransactionGenerator:
    """Deterministic (seeded) infinite stream of transaction dicts in time order."""

    def __init__(
        self,
        n_accounts: int = 2000,
        rate: float = 50.0,
        seed: int = 42,
        drift: bool = False,
        start_ts: float | None = None,
        fraud_episode_prob: float = 0.0045,
    ) -> None:
        self.rng = random.Random(seed)
        self.rate = rate
        self.drift = drift
        self.fraud_episode_prob = fraud_episode_prob
        self.clock = start_ts if start_ts is not None else time.time()
        self._next_arrival = self.clock + self.rng.expovariate(rate)
        self._heap: list[_Scheduled] = []
        self._seq = 0
        self.merchants = self._build_merchants(n_merchants=max(200, n_accounts // 4))
        self._merchants_by_cat: dict[str, list[Merchant]] = {}
        for m in self.merchants:
            self._merchants_by_cat.setdefault(m.category, []).append(m)
        self.accounts = [self._build_account(i) for i in range(n_accounts)]
        self._account_cum_weights = list(_cumsum(a.activity for a in self.accounts))

    # ------------------------------------------------------------------ setup
    def _build_merchants(self, n_merchants: int) -> list[Merchant]:
        cats = list(CATEGORY_AMOUNT)
        merchants = []
        for i in range(n_merchants):
            cat = cats[i % len(cats)]
            _, clat, clon = self.rng.choice(HOME_CITIES)
            merchants.append(
                Merchant(
                    merchant_id=f"m-{i:05d}",
                    category=cat,
                    lat=clat + self.rng.gauss(0, 0.05),
                    lon=clon + self.rng.gauss(0, 0.05),
                )
            )
        return merchants

    def _build_account(self, idx: int) -> Account:
        r = self.rng
        _, clat, clon = r.choice(HOME_CITIES)
        n_dev = 1 if r.random() < 0.6 else 2
        weights = [w * r.uniform(0.3, 1.7) for w in EVERYDAY_BASE_WEIGHTS]
        return Account(
            account_id=f"acct-{idx:06d}",
            home=(clat + r.gauss(0, 0.08), clon + r.gauss(0, 0.08)),
            devices=[f"dev-{r.getrandbits(40):010x}" for _ in range(n_dev)],
            log_amount=r.uniform(2.4, 4.2),
            amount_sigma=r.uniform(0.5, 0.9),
            online_share=min(0.9, r.betavariate(2, 5)),
            category_weights=weights,
            # ~12% of customers legitimately gamble / buy crypto / gift cards
            risky_affinity=r.uniform(0.03, 0.12) if r.random() < 0.12 else 0.0,
            activity=r.lognormvariate(0.0, 0.5),
        )

    # -------------------------------------------------------------- iteration
    def __iter__(self) -> Iterator[dict]:
        return self

    def __next__(self) -> dict:
        while True:
            if self._heap and self._heap[0].ts <= self._next_arrival:
                item = heapq.heappop(self._heap)
                self.clock = item.ts
                return item.txn
            ts = self._next_arrival
            self._next_arrival += self.rng.expovariate(self.rate)
            self._spawn(ts)

    def take(self, n: int) -> list[dict]:
        return [next(self) for _ in range(n)]

    def _schedule(self, txn: dict) -> None:
        self._seq += 1
        heapq.heappush(self._heap, _Scheduled(txn["timestamp"], self._seq, txn))

    def _spawn(self, ts: float) -> None:
        r = self.rng
        account = self._pick_account()
        episode_prob = self.fraud_episode_prob * (2.5 if self.drift else 1.0)
        if r.random() < episode_prob:
            pattern = r.choices(FRAUD_PATTERNS, weights=FRAUD_PATTERN_WEIGHTS)[0]
            for txn in getattr(self, f"_fraud_{pattern}")(account, ts):
                self._schedule(txn)
        elif r.random() < 0.006:  # legit in-app purchase session (looks like card testing)
            for txn in self._legit_session(account, ts):
                self._schedule(txn)
        else:
            self._schedule(self._legit(account, ts))

    def _pick_account(self) -> Account:
        x = self.rng.random() * self._account_cum_weights[-1]
        lo, hi = 0, len(self._account_cum_weights) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self._account_cum_weights[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        return self.accounts[lo]

    # ------------------------------------------------------------- builders
    def _txn(
        self,
        account: Account,
        ts: float,
        amount: float,
        category: str,
        channel: str,
        device_id: str,
        lat: float,
        lon: float,
        merchant: Merchant | None = None,
        fraud_pattern: str | None = None,
    ) -> dict:
        merchant = merchant or self.rng.choice(self._merchants_by_cat[category])
        return {
            "transaction_id": f"tx-{self.rng.getrandbits(64):016x}",
            "account_id": account.account_id,
            "timestamp": round(ts, 3),
            "amount": round(max(0.5, amount), 2),
            "currency": "EUR",
            "merchant_id": merchant.merchant_id,
            "merchant_category": category,
            "channel": channel,
            "device_id": device_id,
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "is_fraud": int(fraud_pattern is not None),
            "fraud_pattern": fraud_pattern,
            "drift": self.drift,
        }

    def _amount(self, account: Account, category: str) -> float:
        mu = account.log_amount + math.log(CATEGORY_AMOUNT[category])
        if self.drift:
            mu += math.log(1.35)
        return math.exp(self.rng.gauss(mu, account.amount_sigma))

    def _legit(self, account: Account, ts: float) -> dict:
        r = self.rng
        weights = list(account.category_weights)
        cats = list(EVERYDAY_CATEGORIES)
        if self.drift:  # digital economy shift
            weights[cats.index("digital_goods")] *= 3.0
            weights[cats.index("electronics")] *= 1.8
        if account.risky_affinity:
            share = account.risky_affinity * sum(weights)
            cats += RISKY_CATEGORIES
            weights += [share / len(RISKY_CATEGORIES)] * len(RISKY_CATEGORIES)
        category = r.choices(cats, weights=weights)[0]

        online_share = min(0.95, account.online_share + (0.3 if self.drift else 0.0))
        online = category in ONLINE_FIRST or r.random() < online_share
        channel = "online" if online else "pos"

        lat, lon = account.home
        travel_prob = 0.06 if self.drift else 0.02
        if r.random() < travel_prob:  # customer is travelling, with own phone
            _, lat, lon = r.choice(REMOTE_CITIES + HOME_CITIES)
        lat += r.gauss(0, 0.02)
        lon += r.gauss(0, 0.02)

        if r.random() < 0.01:  # bought a new phone
            account.devices.append(f"dev-{r.getrandbits(40):010x}")
        device = r.choice(account.devices[-2:])

        amount = self._amount(account, category)
        if r.random() < 0.01:  # occasional big legit purchase
            amount *= r.uniform(4, 12)

        merchant = None
        if channel == "pos":
            merchant = min(
                r.sample(self._merchants_by_cat[category], 4),
                key=lambda m: (m.lat - lat) ** 2 + (m.lon - lon) ** 2,
            )
        return self._txn(account, ts, amount, category, channel, device, lat, lon, merchant)

    def _legit_session(self, account: Account, ts: float) -> list[dict]:
        r = self.rng
        device = r.choice(account.devices[-2:])
        lat, lon = account.home
        out, t = [], ts
        for _ in range(r.randint(2, 7)):
            out.append(
                self._txn(
                    account,
                    t,
                    r.choice([0.99, 1.99, 2.99, 4.99, 9.99]),
                    "digital_goods",
                    "online",
                    device,
                    lat + r.gauss(0, 0.02),
                    lon + r.gauss(0, 0.02),
                )
            )
            t += r.uniform(10, 90)
        return out

    def _fraud_friendly_fraud(self, account: Account, ts: float) -> list[dict]:
        """A genuine-looking purchase the cardholder later disputes (label noise)."""
        txn = self._legit(account, ts)
        txn["is_fraud"], txn["fraud_pattern"] = 1, "friendly_fraud"
        return [txn]

    def _fraud_card_testing(self, account: Account, ts: float) -> list[dict]:
        r = self.rng
        device = f"dev-{r.getrandbits(40):010x}"
        if r.random() < 0.5:  # VPN exit in the victim's country
            lat, lon = account.home
        else:
            _, lat, lon = r.choice(REMOTE_CITIES + HOME_CITIES)
        out, t = [], ts
        for _ in range(r.randint(3, 10)):
            cat = r.choice(["digital_goods", "gift_cards"])
            out.append(
                self._txn(
                    account,
                    t,
                    r.uniform(0.5, 4.99) if r.random() < 0.6 else r.uniform(5, 30),
                    cat,
                    "online",
                    device,
                    lat,
                    lon,
                    fraud_pattern="card_testing",
                )
            )
            t += r.expovariate(1 / 25.0)
        if r.random() < 0.4:  # cash-out after the card is confirmed working
            out.append(
                self._txn(
                    account,
                    t + r.uniform(30, 240),
                    r.uniform(150, 900),
                    "gift_cards",
                    "online",
                    device,
                    lat,
                    lon,
                    fraud_pattern="card_testing",
                )
            )
        return out

    def _fraud_account_takeover(self, account: Account, ts: float) -> list[dict]:
        r = self.rng
        # 25%: hijacked session on a trusted device, otherwise the fraudster's own device
        new_device = f"dev-{r.getrandbits(40):010x}"
        device = r.choice(account.devices) if r.random() < 0.25 else new_device
        if r.random() < (0.6 if self.drift else 0.35):  # proxy through the victim's city
            lat, lon = account.home
        else:
            _, lat, lon = r.choice(REMOTE_CITIES)
        base = math.exp(account.log_amount)
        lo, hi = (1.2, 3.0) if self.drift else (4.0, 15.0)
        out, t = [], ts
        for _ in range(r.randint(1, 3)):
            cat = r.choice(["electronics", "jewelry", "gift_cards", "crypto"])
            out.append(
                self._txn(
                    account,
                    t,
                    base * r.uniform(lo, hi) * CATEGORY_AMOUNT[cat] / 2,
                    cat,
                    "online",
                    device,
                    lat + r.gauss(0, 0.02),
                    lon + r.gauss(0, 0.02),
                    fraud_pattern="account_takeover",
                )
            )
            t += r.uniform(30, 300)
        return out

    def _fraud_high_risk_spend(self, account: Account, ts: float) -> list[dict]:
        r = self.rng
        device = r.choice(account.devices) if r.random() < 0.5 else f"dev-{r.getrandbits(40):010x}"
        lat, lon = account.home
        cat = r.choice(RISKY_CATEGORIES)
        amount = math.exp(account.log_amount) * r.uniform(6, 20)
        return [
            self._txn(
                account,
                ts,
                amount,
                cat,
                "online",
                device,
                lat + r.gauss(0, 0.02),
                lon + r.gauss(0, 0.02),
                fraud_pattern="high_risk_spend",
            )
        ]


def _cumsum(values) -> Iterator[float]:
    total = 0.0
    for v in values:
        total += v
        yield total


# ------------------------------------------------------------------ live mode


async def _ensure_topic(bootstrap: str, topic: str, partitions: int) -> None:
    from aiokafka.admin import AIOKafkaAdminClient, NewTopic
    from aiokafka.errors import TopicAlreadyExistsError

    admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap)
    await admin.start()
    try:
        if topic not in await admin.list_topics():
            await admin.create_topics(
                [NewTopic(name=topic, num_partitions=partitions, replication_factor=1)]
            )
            log.info("created topic %s (%d partitions)", topic, partitions)
    except TopicAlreadyExistsError:
        pass
    finally:
        await admin.close()


async def _watch_drift_flag(
    gen: TransactionGenerator, redis_url: str, key: str, drift_after: float | None, gauge
) -> None:
    """Poll the Redis control key (and the optional timer) to flip drift mode live."""
    import redis.asyncio as aioredis

    client = aioredis.from_url(redis_url, decode_responses=True)
    started = time.monotonic()
    try:
        while True:
            desired = gen.drift
            if drift_after is not None and time.monotonic() - started >= drift_after:
                desired = True
            try:
                flag = await client.get(key)
                if flag is not None:
                    desired = flag.strip() in {"1", "true", "on"}
            except Exception as exc:  # redis is optional for the producer
                log.debug("drift flag poll failed: %s", exc)
            if desired != gen.drift:
                log.warning("drift mode %s", "ENABLED" if desired else "disabled")
                gen.drift = desired
            gauge.set(1 if gen.drift else 0)
            await asyncio.sleep(5)
    finally:
        await client.aclose()


async def _resume_point(client, key: str, backfill_seconds: float) -> float:
    """Start ``backfill_seconds`` in the past (warm windows), or where we left off.

    The checkpoint prevents a restarted producer from replaying an hour that the
    feature store has already seen, which would double-count sliding windows.
    """
    start = time.time() - backfill_seconds
    try:
        last = await client.get(key)
        if last is not None:
            start = max(start, float(last))
    except Exception as exc:
        log.warning("could not read producer checkpoint: %s", exc)
    return start


async def _checkpoint(client, key: str, ts: float) -> None:
    try:
        await client.set(key, repr(ts))
    except Exception as exc:
        log.debug("checkpoint failed: %s", exc)


async def run_live(args: argparse.Namespace) -> None:
    from aiokafka import AIOKafkaProducer
    from prometheus_client import Counter, Gauge, start_http_server

    settings = get_settings()
    produced = Counter("producer_transactions_total", "Transactions produced", ["fraud_pattern"])
    drift_gauge = Gauge("producer_drift_mode", "1 when the simulator is in drift mode")
    lag_gauge = Gauge("producer_schedule_lag_seconds", "How far behind real time we are")
    start_http_server(args.metrics_port)

    import redis.asyncio as aioredis

    checkpoint_key = settings.redis_key("producer", "last_ts")
    control = aioredis.from_url(settings.redis_url, decode_responses=True)
    start_ts = await _resume_point(control, checkpoint_key, args.backfill_seconds)
    gen = TransactionGenerator(
        n_accounts=args.accounts,
        rate=args.rate,
        seed=args.seed,
        drift=args.drift,
        start_ts=start_ts,
    )
    await _ensure_topic(settings.kafka_bootstrap, settings.kafka_topic, settings.kafka_partitions)
    producer = AIOKafkaProducer(
        bootstrap_servers=settings.kafka_bootstrap,
        key_serializer=str.encode,
        value_serializer=lambda v: json.dumps(v, separators=(",", ":")).encode(),
        linger_ms=5,
        acks=1,
    )
    await producer.start()
    watcher = asyncio.create_task(
        _watch_drift_flag(
            gen,
            settings.redis_url,
            settings.redis_key("control", "drift"),
            args.drift_after,
            drift_gauge,
        )
    )
    log.info(
        "streaming %s tx/s for %d accounts to %s (drift=%s, burst=%s, backfill=%.0fs)",
        args.rate,
        args.accounts,
        settings.kafka_topic,
        gen.drift,
        args.burst,
        time.time() - start_ts,
    )
    sent = 0
    try:
        while args.max_events is None or sent < args.max_events:
            txn = next(gen)
            if args.burst:
                txn["timestamp"] = round(time.time(), 3)
            else:
                delay = txn["timestamp"] - time.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                else:
                    lag_gauge.set(-delay)
            await producer.send(settings.kafka_topic, txn, key=txn["account_id"])
            produced.labels(txn["fraud_pattern"] or "legit").inc()
            sent += 1
            if sent % 1000 == 0:
                await _checkpoint(control, checkpoint_key, txn["timestamp"])
            if sent % 10_000 == 0:
                log.info("produced %d transactions", sent)
    finally:
        watcher.cancel()
        await control.aclose()
        await producer.flush()
        await producer.stop()
        log.info("producer stopped after %d transactions", sent)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    s = get_settings()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rate", type=float, default=s.producer_rate, help="legit arrivals / second")
    p.add_argument("--accounts", type=int, default=s.producer_accounts)
    p.add_argument("--seed", type=int, default=s.producer_seed)
    p.add_argument("--drift", action="store_true", default=s.drift_mode, help="start in drift mode")
    p.add_argument(
        "--drift-after", type=float, default=None, help="switch drift mode on after N seconds"
    )
    p.add_argument("--max-events", type=int, default=None)
    p.add_argument(
        "--burst",
        action="store_true",
        help="ignore the simulated clock and send as fast as possible",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print JSON lines to stdout instead of producing to Kafka",
    )
    p.add_argument(
        "--backfill-seconds",
        type=float,
        default=float(os.getenv("PRODUCER_BACKFILL_SECONDS", "0")),
        help="on first start, replay this much history as fast as possible",
    )
    p.add_argument("--metrics-port", type=int, default=9100)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=get_settings().log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if args.dry_run:
        gen = TransactionGenerator(args.accounts, args.rate, args.seed, args.drift)
        for txn in gen.take(args.max_events or 20):
            sys.stdout.write(json.dumps(txn) + "\n")
        return
    asyncio.run(run_live(args))


if __name__ == "__main__":
    main()
