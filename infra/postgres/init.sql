-- Applied by the postgres image on first start (fresh volume).
-- The API also runs the same idempotent DDL on startup (api/db.py).

CREATE TABLE IF NOT EXISTS predictions (
    id                BIGSERIAL PRIMARY KEY,
    transaction_id    TEXT        NOT NULL,
    account_id        TEXT        NOT NULL,
    event_ts          TIMESTAMPTZ NOT NULL,
    scored_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    amount            DOUBLE PRECISION NOT NULL,
    merchant_category TEXT        NOT NULL,
    channel           TEXT        NOT NULL,
    features          JSONB       NOT NULL,
    fraud_probability DOUBLE PRECISION NOT NULL,
    is_fraud          BOOLEAN     NOT NULL,
    threshold         DOUBLE PRECISION NOT NULL,
    model_version     TEXT        NOT NULL,
    latency_ms        DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_scored_at ON predictions (scored_at);
CREATE INDEX IF NOT EXISTS idx_predictions_account ON predictions (account_id, event_ts);
