"""Redis-backed online feature store.

Per account we keep three keys (all with a sliding TTL):

``<prefix>:acct:<id>:profile``  hash  – n / mean / m2 (Welford running stats),
                                        last_ts / last_lat / last_lon
``<prefix>:acct:<id>:events``   zset  – member ``txn_id|amount|merchant_id``,
                                        score = event timestamp, trimmed to 1h
``<prefix>:acct:<id>:devices``  set   – trusted device ids

Writes go through one Lua script so each event is applied atomically and
exactly once (``ZADD NX`` on the transaction id makes Kafka redeliveries
idempotent). Reads fetch everything the feature function needs in a single
pipelined round trip.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from common.config import Settings
from common.features import HORIZON_SECONDS, AccountState, compute_features

UPDATE_SCRIPT = """
local profile, events, devices = KEYS[1], KEYS[2], KEYS[3]
local ts = tonumber(ARGV[1])
local x = tonumber(ARGV[2])
local member, device = ARGV[5], ARGV[6]
local horizon, ttl = tonumber(ARGV[7]), tonumber(ARGV[8])

if redis.call('ZADD', events, 'NX', ts, member) == 0 then
  return 0
end

local p = redis.call('HMGET', profile, 'n', 'mean', 'm2', 'last_ts')
local n = tonumber(p[1] or '0')
local mean = tonumber(p[2] or '0')
local m2 = tonumber(p[3] or '0')
local last_ts = tonumber(p[4] or '-1')

n = n + 1
local delta = x - mean
mean = mean + delta / n
m2 = m2 + delta * (x - mean)
redis.call('HSET', profile, 'n', n, 'mean', string.format('%.17g', mean),
           'm2', string.format('%.17g', m2))
if ts >= last_ts then
  redis.call('HSET', profile, 'last_ts', ARGV[1], 'last_lat', ARGV[3], 'last_lon', ARGV[4])
  last_ts = ts
end

redis.call('ZREMRANGEBYSCORE', events, '-inf', '(' .. string.format('%.17g', last_ts - horizon))
redis.call('SADD', devices, device)
redis.call('EXPIRE', profile, ttl)
redis.call('EXPIRE', events, ttl)
redis.call('EXPIRE', devices, ttl)
return 1
"""


class RedisFeatureStore:
    def __init__(self, redis, settings: Settings) -> None:
        self.redis = redis
        self.settings = settings
        self._update = redis.register_script(UPDATE_SCRIPT)

    def _keys(self, account_id: str) -> tuple[str, str, str]:
        base = self.settings.redis_key("acct", account_id)
        return f"{base}:profile", f"{base}:events", f"{base}:devices"

    def _update_args(self, txn: Mapping) -> tuple[list[str], list]:
        member = f"{txn['transaction_id']}|{float(txn['amount'])!r}|{txn['merchant_id']}"
        args = [
            repr(float(txn["timestamp"])),
            repr(float(txn["amount"])),
            repr(float(txn["lat"])),
            repr(float(txn["lon"])),
            member,
            txn["device_id"],
            HORIZON_SECONDS,
            self.settings.feature_ttl_seconds,
        ]
        return list(self._keys(txn["account_id"])), args

    async def update(self, txn: Mapping) -> bool:
        """Apply one transaction; returns False if it was a duplicate."""
        keys, args = self._update_args(txn)
        return bool(await self._update(keys=keys, args=args))

    async def update_many(self, txns: Sequence[Mapping]) -> int:
        """Apply transactions in order in one pipeline; returns # newly applied."""
        if not txns:
            return 0
        pipe = self.redis.pipeline(transaction=False)
        for txn in txns:
            keys, args = self._update_args(txn)
            await self._update(keys=keys, args=args, client=pipe)
        results = await pipe.execute()
        return sum(int(r) for r in results)

    async def get_state(
        self, account_id: str, at_ts: float, device_id: str
    ) -> tuple[AccountState, bool]:
        """Load the account state as of ``at_ts`` (exclusive) and device trust."""
        profile_key, events_key, devices_key = self._keys(account_id)
        pipe = self.redis.pipeline(transaction=False)
        pipe.hgetall(profile_key)
        pipe.zrangebyscore(events_key, at_ts - HORIZON_SECONDS, f"({at_ts!r}", withscores=True)
        pipe.sismember(devices_key, device_id)
        profile, events, known = await pipe.execute()
        return _state_from_redis(profile, events), bool(known)

    async def features_for(self, txn: Mapping) -> list[float]:
        state, known = await self.get_state(
            txn["account_id"], float(txn["timestamp"]), txn["device_id"]
        )
        return compute_features(state, txn, device_known=known)


def _s(v) -> str:
    return v.decode() if isinstance(v, bytes) else v


def _state_from_redis(profile: Mapping, events: Sequence) -> AccountState:
    prof = {_s(k): _s(v) for k, v in profile.items()}
    state = AccountState()
    if prof:
        state.n = int(prof.get("n", 0))
        state.mean = float(prof.get("mean", 0.0))
        state.m2 = float(prof.get("m2", 0.0))
        if "last_ts" in prof:
            state.last_ts = float(prof["last_ts"])
            state.last_lat = float(prof["last_lat"])
            state.last_lon = float(prof["last_lon"])
    for member, score in events:
        _, amount, merchant = _s(member).split("|", 2)
        state.recent.append((float(score), float(amount), merchant))
    return state
