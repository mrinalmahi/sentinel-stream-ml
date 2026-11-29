# sentinel-stream-ml

**Real-time streaming ML & MLOps platform for card-fraud detection** – from a Kafka
event stream to sub-millisecond online inference, with a closed drift → retrain →
redeploy loop and full observability. Everything runs locally with one
`docker compose up`.

```
producer ─▶ Redpanda ─▶ feature processor ─▶ Redis (online features)
                              │                    ▲
                              └──▶ FastAPI /predict ┘ ─▶ ONNX Runtime ─▶ PostgreSQL log
                                                                            │
          MLflow ◀─ LightGBM trainer ◀─ retrain queue ◀─ Evidently drift monitor
```

| | |
|---|---|
| **Streaming** | Redpanda (Kafka API), async `aiokafka` producer/consumer, ~20k events/s ingest on a laptop |
| **Online feature store** | Redis with atomic, idempotent Lua updates: 1m/10m/1h sliding windows, Welford running stats, trusted devices, geo-velocity |
| **Training** | LightGBM on point-in-time-correct replays, chronological split, F1-optimal threshold, MLflow tracking + model registry |
| **Serving** | Async FastAPI + ONNX Runtime, hot model reload, **0.46 ms p50 / 1.2 ms p99** server-side latency |
| **Monitoring** | Evidently data- and prediction-drift, automated alert + champion/challenger retraining |
| **Observability** | Prometheus metrics & alert rules, pre-provisioned Grafana dashboard |
| **Quality** | 26 unit tests, Locust load tests, GitHub Actions CI (lint, test, config validation, image builds) |

---

## Architecture

```mermaid
flowchart LR
    subgraph Stream
        P["Producer<br/>synthetic transactions<br/>fraud patterns + drift toggle"]
        K[("Redpanda<br/>topic: transactions")]
    end
    subgraph Online
        C["Feature processor<br/>(Kafka consumer)"]
        R[("Redis<br/>online feature store")]
        A["FastAPI /predict<br/>ONNX Runtime"]
        PG[("PostgreSQL<br/>prediction log")]
    end
    subgraph MLOps
        D["Drift monitor<br/>Evidently"]
        T["Trainer<br/>LightGBM → ONNX"]
        ML[("MLflow<br/>tracking + registry")]
        V[/"model volume<br/>model.onnx · metadata · reference"/]
    end
    subgraph Observability
        PR[("Prometheus")]
        G["Grafana"]
    end

    P -- "JSON, key = account" --> K --> C
    C -- "1 · score first" --> A
    C -- "2 · Lua update: windows, stats, devices" --> R
    A -- "pipelined read" --> R
    A -- "batched COPY" --> PG
    PG -- "live features + scores" --> D
    V -- "reference sample" --> D
    D -- "RPUSH retrain request" --> R
    R -- "BLPOP" --> T
    T -- "runs, versions, aliases" --> ML
    T -- "promote champion" --> V
    V -- "hot reload" --> A
    P & C & A & D -. "/metrics" .-> PR --> G
```

### Drift → retrain → redeploy loop

```mermaid
sequenceDiagram
    participant Sim as Producer
    participant Mon as Drift monitor
    participant Q as Redis queue
    participant Tr as Trainer
    participant Reg as MLflow registry
    participant API as FastAPI
    Sim->>Sim: drift mode on (SET sentinel:control:drift 1)
    loop every 60 s
        Mon->>Mon: Evidently(reference, last 10 min of live rows)
    end
    Mon->>Q: 2 consecutive drift checks → RPUSH retrain (cooldown 30 min)
    Mon->>Mon: INSERT drift_events, optional webhook alert
    Q->>Tr: BLPOP
    Tr->>Tr: retrain on fresh (drift-heavy) data
    Tr->>Tr: score current champion on the SAME holdout
    Tr->>Reg: register version, alias challenger (+ champion if better)
    Tr->>API: atomically publish model.onnx + metadata.json
    API->>API: detects new metadata, swaps ONNX session (no restart)
```

Measured on the local stack after switching drift on: the next check
reported 31% of features drifted, the second check (56%, 9 features) raised the
alert and retraining request, and 23 s later the retrained champion **v2** was
serving – **under 3 minutes end to end**, with no human in the loop.

---

## Quickstart

**Prerequisites:** Docker Desktop (or Docker Engine + Compose v2), ~6 GB RAM for Docker.

```bash
git clone <this repo> sentinel-stream-ml && cd sentinel-stream-ml
cp .env.example .env            # optional – defaults work out of the box
docker compose up -d --build
docker compose logs -f trainer  # first model is trained & registered in ~1 minute
```

On first start the producer replays one hour of history at full speed so the
sliding windows are warm, then streams in real time at 50 tx/s.

| Service | URL |
|---|---|
| Prediction API (OpenAPI docs) | http://localhost:8000/docs |
| Grafana dashboard (admin/admin, anonymous view enabled) | http://localhost:3000/d/sentinel-overview |
| MLflow UI | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Redpanda (Kafka API, from the host) | `localhost:19092` |

### Score a transaction

```bash
curl -s localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "transaction_id": "tx-demo-1", "account_id": "acct-000042", "timestamp": '"$(date +%s)"',
  "amount": 899.0, "merchant_id": "m-00007", "merchant_category": "electronics",
  "channel": "online", "device_id": "dev-unknown", "lat": 40.71, "lon": -74.0
}'
# {"transaction_id":"tx-demo-1","fraud_probability":0.841275,"is_fraud":true,
#  "threshold":0.752442682833023,"model_version":"v2","latency_ms":0.547}
```

PowerShell:

```powershell
$body = @{ transaction_id="tx-demo-1"; account_id="acct-000042"; timestamp=[DateTimeOffset]::UtcNow.ToUnixTimeSeconds();
           amount=899.0; merchant_id="m-00007"; merchant_category="electronics"; channel="online";
           device_id="dev-unknown"; lat=40.71; lon=-74.0 } | ConvertTo-Json
Invoke-RestMethod http://localhost:8000/predict -Method Post -ContentType application/json -Body $body
```

### Trigger the drift demo

```bash
docker compose exec redis redis-cli set sentinel:control:drift 1   # shift the world
docker compose logs -f drift-monitor trainer api                   # watch alert → retrain → reload
docker compose exec postgres psql -U sentinel -c "select * from drift_events;"
docker compose exec redis redis-cli set sentinel:control:drift 0   # back to normal
```

The latest Evidently HTML report is written to the `drift-reports` volume
(`docker compose cp drift-monitor:/reports/latest_drift_report.html .`).

### Run the load test

```bash
docker compose --profile loadtest run --rm locust \
  -f /mnt/locust/tests/locustfile.py --headless -u 50 -r 25 -t 2m \
  --host http://api:8000 --csv /mnt/locust/locust_results/run
# interactive UI instead:  docker compose --profile loadtest up locust  → http://localhost:8089
```

### Run the tests locally

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11
pip install -r requirements-dev.txt                 # LightGBM needs libgomp1 / OpenMP
ruff check . && ruff format --check .
pytest -q
```

---

## Benchmark results

All numbers are **measured**, not estimated. Every service *and* the load
generator ran on one laptop at the same time (Intel Core i7-13620H, Docker
Desktop/WSL2 with 16 vCPU and 7.6 GiB), with the producer and consumer streaming
and scoring 50 tx/s in the background. The API runs as a **single uvicorn
worker**. Each Locust run lasted 120 s with realistic transactions for the
producer's own accounts. Server-side latency is measured inside the handler
(feature fetch + inference + enqueueing the log row).

### Scoring API (`POST /predict`)

| Scenario | Locust users | Throughput | Client p50 / p95 / p99 | Server p50 / p95 / p99 | Failures |
|---|---:|---:|---:|---:|---:|
| Paced traffic (0–0.2 s think time) | 20 | **189 req/s** | 1 / 3 / 4 ms | **0.46 / 0.86 / 1.2 ms** | 0 / 22,599 |
| Saturation (no think time) | 50 | **1,194 req/s** | 37 / 54 / 60 ms | 6 / 9 / 17 ms | 0 / 142,393 |
| Overload (no think time) | 200 | 878 req/s | 180 / 240 / 260 ms | 27 / 54 / 74 ms | 0 / 104,819 |

* Below saturation, latency is dominated by the single Redis round trip;
  ONNX inference itself is < 0.5 ms p99.
* At saturation, client latency is queueing in front of one event loop. The
  service scales horizontally (stateless, all state in Redis/Postgres), so
  throughput grows with API replicas behind a load balancer.
* The prediction log keeps up at full load: **0 rows dropped** across all three runs.

### Streaming ingest

| Stage | Events | Throughput |
|---|---:|---:|
| Producer → Redpanda (burst mode) | 200,000 | **20,100 events/s** |
| Redpanda → feature processor → Redis (Lua window updates) | 200,000 | **19,300 events/s** |

Run on an isolated topic, consumer group and Redis key prefix, with API scoring
switched off. Times include about 2 s of process start-up.

### Model quality (holdout = last 15% of the simulated stream)

| Metric | Value |
|---|---:|
| ROC AUC | 0.974 |
| Average precision (PR AUC) | 0.929 |
| Precision / Recall @ F1-optimal threshold | 0.940 / 0.860 |
| F1 | 0.898 |
| Alert rate | 1.3% (true fraud rate 1.4%) |
| Recall: card testing / account takeover / high-risk spend | 0.92 / 0.83 / 0.87 |
| Recall: friendly fraud | 0.00 (by design – indistinguishable from legit) |
| ONNX vs LightGBM | 0 decision flips on the holdout |

After drift, the retrained challenger reached AP **0.926** on the new holdout,
where the old champion scored **0.872**, so it was promoted.

---

## How it works

### 1. Synthetic stream with realistic fraud ([producer/stream.py](producer/stream.py))
A seeded discrete-event simulator over 10,000 accounts. Each account has a home
city, trusted devices, a personal spending level and category preferences.
Legit traffic includes deliberate "hard negatives": travel, big one-off
purchases, new phones, in-app purchase bursts, and customers who gamble or buy
crypto. Fraud is injected as episodes:

| Pattern | Signature |
|---|---|
| `card_testing` | bursts of tiny online charges from an unknown device, sometimes followed by a cash-out |
| `account_takeover` | new or hijacked device, far-away or proxied location, resellable goods |
| `high_risk_spend` | one very large charge in a high-risk category |
| `friendly_fraud` | an ordinary purchase later disputed (irreducible label noise) |

**Drift mode** inflates amounts, shifts spending toward online and digital
goods, increases travel, raises the fraud rate 2.5×, and makes takeover
fraudsters keep amounts low and proxy through the victim's city. You can turn
it on at start-up, after a timer, or live through a Redis key.

### 2. Online feature store ([common/features.py](common/features.py), [common/feature_store.py](common/feature_store.py))
The 16 features cover amount and log-amount, merchant risk, channel, transaction
counts over 1m/10m/1h, the 1h amount sum, distinct merchants in 1h, the amount
z-score and ratio to the running mean, time since the last transaction,
geo-distance and implied velocity, new device, and capped history depth.

* **One definition, three callers.** The consumer, the API and the training
  pipeline all call `compute_features`. A parity test replays thousands of
  events through Redis and through memory and requires identical vectors.
* **Writes:** one Lua script per event updates the Welford mean/variance,
  `ZADD NX` into a sliding window trimmed to 1h, `SADD` for the device and the
  TTLs. It is atomic, and Kafka redeliveries are idempotent.
* **Reads:** one pipelined round trip (`HGETALL` + `ZRANGEBYSCORE` + `SISMEMBER`).
* **Ordering:** the consumer scores each event *before* applying it, and events
  for one account are processed strictly in order. That is exactly how the
  training replay builds point-in-time-correct rows, so there is no leakage.

### 3. Training & registry ([training/train.py](training/train.py))
The pipeline replays 500k simulated events (the first simulated hour only warms
up state), splits chronologically 70/15/15, trains LightGBM with early stopping
and `scale_pos_weight`, and picks the threshold that maximises F1 on validation.
It exports ONNX via `onnxmltools` and gates the export on decision parity. It
logs parameters, metrics, gain importances, the ONNX model with its signature
and the drift reference sample to MLflow, then registers a new version with the
alias `challenger`. **Champion/challenger** scores the currently served model
on the *same* fresh holdout and promotes only if average precision does not get
worse. Promotion moves the `champion` alias and atomically publishes
`model.onnx` / `reference.parquet` / `metadata.json` to the shared volume.

### 4. Serving ([api/main.py](api/main.py))
`POST /predict` validates input with Pydantic, fetches features, runs ONNX
Runtime with single-threaded, fully optimised sessions, and appends a log row
to a buffer that a background task `COPY`s into PostgreSQL every 250 ms.
`GET /health` reports Redis, Postgres and model status, returning 503 until
ready. `GET /metrics` exposes latency histograms (request, feature fetch,
inference), predictions by decision and model version, the score
distribution, and logger health. The model hot-reloads when `metadata.json`
changes.

### 5. Drift monitoring ([monitoring/drift_check.py](monitoring/drift_check.py))
Every minute the monitor compares the last 10 minutes of live rows (by event
time) *from the served model version* against that version's reference sample.
It uses Evidently's `DataDriftPreset` (Wasserstein / Jensen-Shannon per
feature) plus `ColumnDriftMetric` on the model score. Metrics go to
Prometheus, and the HTML report goes to a volume. Two consecutive drifting
checks raise an alert: a `drift_events` row, an optional webhook (Slack-style
`{"text": ...}`) and a retraining request. A Redis `SET NX EX` cooldown
prevents retraining storms.

### 6. Observability ([infra/](infra/))
Prometheus scrapes all services every 5 s and evaluates alert rules: p99 latency
above 50 ms, error rate above 1%, feature-store lag, drift detected, and
anomalous flag rate. The Grafana dashboard *Sentinel – Real-time Fraud
Detection* covers:

* KPIs: requests/s, p99, flag rate, model version, drift share and stream lag
* latency percentiles and their breakdown
* stream throughput per stage and HTTP status codes
* flagged vs ground-truth fraud rate
* injected fraud by pattern
* drift share, prediction drift and per-feature drift statistics

---

## Configuration

All settings are environment variables (see [.env.example](.env.example)).

| Variable | Default | Purpose |
|---|---|---|
| `PRODUCER_RATE` / `PRODUCER_ACCOUNTS` | 50 / 10000 | Stream rate (tx/s) and account population |
| `PRODUCER_BACKFILL_SECONDS` | 3600 | History replayed on first start (warm windows) |
| `DRIFT_MODE` | false | Start the simulator in drift mode |
| `SCORING_URL` | `http://api:8000/predict` | Consumer scores each event through the API (empty = off) |
| `TRAIN_EVENTS` | 500000 | Simulated events per training run |
| `DRIFT_CHECK_INTERVAL` / `DRIFT_WINDOW_SECONDS` | 60 / 600 | Drift check cadence and live window |
| `DRIFT_SHARE_THRESHOLD` / `DRIFT_CONSECUTIVE` | 0.3 / 2 | Dataset-drift threshold, checks before alerting |
| `RETRAIN_COOLDOWN_SECONDS` | 1800 | Minimum time between automatic retrains |
| `ALERT_WEBHOOK_URL` | – | Optional Slack/Teams-compatible webhook |
| `MLFLOW_TRACKING_URI` / `REGISTERED_MODEL_NAME` | `http://mlflow:5000` / `sentinel-fraud-lgbm` | Tracking server and registry name |

---

## Project structure

```
sentinel-stream-ml/
├── common/                 # settings, schemas, feature definitions, Redis feature store
├── producer/stream.py      # synthetic transaction stream → Redpanda
├── consumer/feature_processor.py   # Redpanda → (score) → Redis sliding windows
├── training/               # dataset replay, LightGBM, MLflow, ONNX, promotion, retrain service
├── api/                    # FastAPI app, ONNX model manager, async Postgres logger
├── monitoring/drift_check.py       # Evidently drift worker + retraining trigger
├── infra/                  # Postgres DDL, Prometheus config & alerts, Grafana provisioning
├── tests/                  # pytest suite + locustfile.py
├── .github/workflows/ci.yml
└── docker-compose.yml
```

## Design decisions & trade-offs

* **Features are computed at request time from raw window state**, not
  precomputed, so windows are exact at the moment of scoring. That costs a
  single Redis round trip, measured at well under 1 ms.
* **The ONNX gate checks decisions, not bit-exactness.** ONNX evaluates trees
  in float32, so a few borderline rows differ in the 3rd decimal. The gate
  rejects any change in the fraud/legit decision at the operating threshold.
* **Stationarity matters for drift monitoring.** An early version flagged
  drift in steady state because lifetime counters grow forever in a live
  system and the live windows started cold. The fix: a capped history depth, a
  producer backfill matching the training burn-in, and selecting the window by
  event time.
* **The trainer is a long-lived service listening on a queue**, not a cron
  job, so retraining starts within seconds of a drift decision and the drift
  worker needs no ML dependencies.

## Limitations & roadmap

* The data is synthetic. Ground-truth labels are available immediately, while
  real chargebacks arrive weeks later, so a production system would retrain on
  delayed labels and track performance decay separately from drift.
* The API runs a single worker per container; scale out with replicas (and
  Prometheus multiprocess mode if running several workers in one container).
* Possible next steps: Feast as the feature registry, shadow deployment of the
  challenger, Kubernetes manifests with HPA on p99 latency, and SHAP reason
  codes in the API response.

## License

[MIT](LICENSE)
