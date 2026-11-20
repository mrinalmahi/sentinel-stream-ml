"""Environment-driven settings shared by all services.

Defaults point at the hostnames used inside the docker-compose network so the
services work out of the box; override any of them with environment variables
(see ``.env.example``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- Kafka / Redpanda -------------------------------------------------
    kafka_bootstrap: str = field(default_factory=lambda: _env("KAFKA_BOOTSTRAP", "redpanda:9092"))
    kafka_topic: str = field(default_factory=lambda: _env("KAFKA_TOPIC", "transactions"))
    kafka_partitions: int = field(default_factory=lambda: _env_int("KAFKA_PARTITIONS", 3))
    kafka_group_id: str = field(default_factory=lambda: _env("KAFKA_GROUP_ID", "feature-processor"))

    # --- Redis (online feature store + control plane) --------------------
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", "redis://redis:6379/0"))
    redis_key_prefix: str = field(default_factory=lambda: _env("REDIS_KEY_PREFIX", "sentinel"))
    feature_ttl_seconds: int = field(
        default_factory=lambda: _env_int("FEATURE_TTL_SECONDS", 7 * 24 * 3600)
    )

    # --- PostgreSQL (prediction log) -------------------------------------
    postgres_dsn: str = field(
        default_factory=lambda: _env(
            "POSTGRES_DSN", "postgresql://sentinel:sentinel@postgres:5432/sentinel"
        )
    )

    # --- MLflow -----------------------------------------------------------
    mlflow_tracking_uri: str = field(
        default_factory=lambda: _env("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    )
    mlflow_experiment: str = field(
        default_factory=lambda: _env("MLFLOW_EXPERIMENT", "sentinel-fraud")
    )
    registered_model_name: str = field(
        default_factory=lambda: _env("REGISTERED_MODEL_NAME", "sentinel-fraud-lgbm")
    )

    # --- Model artifacts shared between trainer / api / monitor ----------
    model_dir: str = field(default_factory=lambda: _env("MODEL_DIR", "/models"))

    # --- Producer ---------------------------------------------------------
    producer_rate: float = field(default_factory=lambda: _env_float("PRODUCER_RATE", 50.0))
    producer_accounts: int = field(default_factory=lambda: _env_int("PRODUCER_ACCOUNTS", 10000))
    producer_seed: int = field(default_factory=lambda: _env_int("PRODUCER_SEED", 42))
    drift_mode: bool = field(default_factory=lambda: _env_bool("DRIFT_MODE", False))

    # --- Misc -------------------------------------------------------------
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))

    def redis_key(self, *parts: str) -> str:
        return ":".join((self.redis_key_prefix, *parts))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
