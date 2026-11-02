# sentinel-stream-ml — project guide

Real-time streaming ML & MLOps platform for card-fraud detection:
Redpanda (Kafka API) → Redis online feature store → ONNX model served by FastAPI,
with MLflow for experiment tracking / registry, Evidently for drift, and
Prometheus + Grafana for observability.

## Commit rules (strict, apply to every commit)

- **No AI attribution anywhere.** Commit messages must not contain
  `Co-Authored-By` trailers, "generated with/by" lines, or any mention of an
  AI assistant or tool. The same applies to code comments and documentation.
- Use clean, conventional commit messages: a short imperative subject line
  (≤ 72 chars, e.g. `feat(api): add ONNX inference endpoint`), optionally
  followed by a blank line and a plain-prose body.
- One milestone = one commit. Stage files explicitly by path; never `git add -A`.
- Never commit secrets (`.env`), model binaries, MLflow runs or load-test output.

## Layout

| Path | Purpose |
|---|---|
| `common/` | Shared config, Pydantic schemas, feature definitions, Redis feature store |
| `producer/` | Synthetic transaction stream (fraud patterns + drift toggle) → Kafka |
| `consumer/` | Kafka consumer that maintains sliding-window features in Redis |
| `training/` | LightGBM training, MLflow tracking, ONNX export, registry promotion |
| `api/` | Async FastAPI scoring service (`/health`, `/predict`, `/metrics`) |
| `monitoring/` | Evidently drift worker, alerting and retraining trigger |
| `infra/` | Postgres init SQL, Prometheus config, Grafana provisioning |
| `tests/` | pytest unit tests and the Locust load test |

## Conventions

- Python 3.11, formatted and linted with `ruff` (config in `pyproject.toml`).
- Every service reads settings from environment variables via `common.config.Settings`;
  defaults target the docker-compose network. `.env.example` documents them.
- **Training/serving parity:** feature logic lives only in `common/features.py`.
  The consumer, the API and the training pipeline must all call it — never
  re-implement a feature elsewhere. `FEATURE_NAMES` order is the model input order.
- Dockerfiles use the repository root as build context so `common/` can be copied.
- Async I/O everywhere on the hot path (aiokafka, redis.asyncio, asyncpg).

## Common commands

```bash
docker compose up -d --build                 # full stack
docker compose logs -f trainer api           # watch first model being trained / loaded
docker compose exec redis redis-cli set sentinel:control:drift 1   # turn on drift
pytest -q                                    # unit tests
ruff check . && ruff format --check .        # lint
```
