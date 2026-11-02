"""Wire formats shared by the producer, consumer, API and monitoring worker."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MerchantCategory = Literal[
    "grocery",
    "restaurant",
    "fuel",
    "retail",
    "travel",
    "electronics",
    "digital_goods",
    "gift_cards",
    "jewelry",
    "crypto",
    "gambling",
]

Channel = Literal["pos", "online"]


class TransactionRequest(BaseModel):
    """A card transaction as seen by the scoring API (no label)."""

    transaction_id: str
    account_id: str
    timestamp: float = Field(description="Unix epoch seconds")
    amount: float = Field(gt=0)
    currency: str = "EUR"
    merchant_id: str
    merchant_category: MerchantCategory
    channel: Channel
    device_id: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class Transaction(TransactionRequest):
    """A transaction on the Kafka topic, including simulator ground truth."""

    is_fraud: int = 0
    fraud_pattern: str | None = None
    drift: bool = False


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model_version: str
    latency_ms: float
