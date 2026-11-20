"""LightGBM training pipeline with MLflow tracking, ONNX export and promotion.

Steps
-----
1. Build a point-in-time-correct dataset by replaying the simulated stream
   through the shared feature code (``training.features``).
2. Chronological train / validation / test split.
3. Train a LightGBM classifier with early stopping; pick the decision
   threshold that maximises F1 on the validation set.
4. Export to ONNX and verify the ONNX Runtime output matches LightGBM.
5. Log params, metrics, feature importances, the ONNX model and the drift
   reference sample to MLflow, and register a new model version.
6. Champion/challenger: score the *current* production model on the same
   fresh test set; promote the new version (MLflow alias ``champion`` + copy to
   the shared ``MODEL_DIR`` the API hot-reloads from) only if it is at least
   as good on average precision.

``--watch`` keeps the process alive as the ``trainer`` service: it trains an
initial model if none is deployed and then blocks on the Redis retraining
queue that the drift monitor pushes to.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from common.config import Settings, get_settings
from common.features import FEATURE_NAMES
from training.features import build_dataset, time_split

log = logging.getLogger("training")

MODEL_FILE = "model.onnx"
METADATA_FILE = "metadata.json"
REFERENCE_FILE = "reference.parquet"
REFERENCE_ROWS = 5000

LGBM_PARAMS = {
    "n_estimators": 600,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "verbose": -1,
}


# ---------------------------------------------------------------- modelling


def train_model(train: pd.DataFrame, valid: pd.DataFrame, seed: int = 42) -> lgb.LGBMClassifier:
    pos = max(1, int(train["label"].sum()))
    neg = len(train) - pos
    model = lgb.LGBMClassifier(
        **LGBM_PARAMS, random_state=seed, scale_pos_weight=float(np.sqrt(neg / pos))
    )
    model.fit(
        train[FEATURE_NAMES],
        train["label"],
        eval_set=[(valid[FEATURE_NAMES], valid["label"])],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return model


def best_f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def evaluate(
    y_true: np.ndarray, proba: np.ndarray, threshold: float, patterns: pd.Series | None = None
) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "average_precision": float(average_precision_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "alert_rate": float(pred.mean()),
    }
    if patterns is not None:
        for pattern in sorted(set(patterns) - {"legit"}):
            mask = (patterns == pattern).to_numpy()
            if mask.any():
                metrics[f"recall_{pattern}"] = float(pred[mask].mean())
    return metrics


# --------------------------------------------------------------------- ONNX


def export_onnx(model: lgb.LGBMClassifier):
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType

    return convert_lightgbm(
        model,
        name="sentinel_fraud_lgbm",
        initial_types=[("input", FloatTensorType([None, len(FEATURE_NAMES)]))],
        zipmap=False,
        target_opset=15,
    )


def onnx_predict(model_bytes: bytes, X: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    out = sess.run(["probabilities"], {"input": X.astype(np.float32)})[0]
    return np.asarray(out)[:, 1]


# ----------------------------------------------------------------- deploy


def current_champion(model_dir: Path) -> tuple[bytes, dict] | None:
    model_path, meta_path = model_dir / MODEL_FILE, model_dir / METADATA_FILE
    if not (model_path.exists() and meta_path.exists()):
        return None
    return model_path.read_bytes(), json.loads(meta_path.read_text())


def deploy(model_dir: Path, model_bytes: bytes, metadata: dict, reference: pd.DataFrame) -> None:
    """Atomically publish model + reference; metadata is written last (reload trigger)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=model_dir, prefix=".staging-"))
    try:
        (staging / MODEL_FILE).write_bytes(model_bytes)
        reference.to_parquet(staging / REFERENCE_FILE, index=False)
        (staging / METADATA_FILE).write_text(json.dumps(metadata, indent=2))
        for name in (MODEL_FILE, REFERENCE_FILE, METADATA_FILE):
            os.replace(staging / name, model_dir / name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


# --------------------------------------------------------------- pipeline


def run_training(
    settings: Settings,
    events: int,
    accounts: int,
    rate: float,
    seed: int,
    drift_fraction: float = 0.0,
    use_mlflow: bool = True,
    force_promote: bool = False,
    reason: str = "manual",
) -> dict:
    t0 = time.perf_counter()
    df = build_dataset(events, accounts, rate, seed, drift_fraction)
    train, valid, test = time_split(df)
    log.info(
        "dataset: %d rows (train %d / valid %d / test %d), fraud rate %.4f, built in %.1fs",
        len(df),
        len(train),
        len(valid),
        len(test),
        df["label"].mean(),
        time.perf_counter() - t0,
    )

    model = train_model(train, valid, seed)
    valid_proba = model.predict_proba(valid[FEATURE_NAMES])[:, 1]
    threshold = best_f1_threshold(valid["label"].to_numpy(), valid_proba)
    X_test = test[FEATURE_NAMES].to_numpy(np.float32)
    y_test = test["label"].to_numpy()
    test_proba = model.predict_proba(X_test)[:, 1]
    metrics = evaluate(y_test, test_proba, threshold, test["pattern"])
    metrics["best_iteration"] = float(model.best_iteration_ or LGBM_PARAMS["n_estimators"])
    log.info("test metrics: %s", {k: round(v, 4) for k, v in metrics.items()})

    onnx_model = export_onnx(model)
    model_bytes = onnx_model.SerializeToString()
    onnx_proba = onnx_predict(model_bytes, X_test)
    # ONNX evaluates trees in float32, so tiny numeric differences are expected;
    # what must not change is the decision at the operating threshold.
    # A handful of rows sit exactly on a split threshold where float32 and
    # float64 disagree, so gate on the 99.9th percentile rather than the max.
    abs_diff = np.abs(onnx_proba - test_proba)
    p999 = float(np.quantile(abs_diff, 0.999))
    flips = int(np.sum((onnx_proba >= threshold) != (test_proba >= threshold)))
    metrics["onnx_max_abs_diff"] = float(abs_diff.max())
    metrics["onnx_p999_abs_diff"] = p999
    metrics["onnx_decision_flips"] = float(flips)
    if p999 > 1e-3 or flips > max(1, len(test_proba) // 10_000):
        raise RuntimeError(
            f"ONNX output diverges from LightGBM (p99.9 abs diff {p999:.2e}, {flips} flips)"
        )

    reference = test.sample(min(REFERENCE_ROWS, len(test)), random_state=seed)
    reference = reference[FEATURE_NAMES].assign(
        prediction=onnx_predict(model_bytes, reference[FEATURE_NAMES].to_numpy(np.float32))
    )

    model_dir = Path(settings.model_dir)
    champion = current_champion(model_dir)
    champion_ap = None
    if champion is not None:
        champion_ap = float(average_precision_score(y_test, onnx_predict(champion[0], X_test)))
        metrics["champion_average_precision"] = champion_ap
    promote = force_promote or champion_ap is None or metrics["average_precision"] >= champion_ap
    log.info(
        "challenger AP %.4f vs champion AP %s -> %s",
        metrics["average_precision"],
        f"{champion_ap:.4f}" if champion_ap is not None else "n/a",
        "PROMOTE" if promote else "keep champion",
    )

    config = {
        "events": events,
        "accounts": accounts,
        "rate": rate,
        "seed": seed,
        "drift_fraction": drift_fraction,
        "reason": reason,
        "scale_pos_weight": model.get_params()["scale_pos_weight"],
        **LGBM_PARAMS,
    }
    importances = dict(
        zip(FEATURE_NAMES, model.booster_.feature_importance("gain").tolist(), strict=True)
    )

    version, run_id = datetime.now(UTC).strftime("local-%Y%m%d%H%M%S"), None
    if use_mlflow:
        version, run_id = _log_to_mlflow(
            settings,
            onnx_model,
            X_test,
            test_proba,
            config,
            metrics,
            importances,
            reference,
            promote,
            threshold,
        )

    metadata = {
        "model_version": version,
        "mlflow_run_id": run_id,
        "registered_model": settings.registered_model_name if use_mlflow else None,
        "trained_at": datetime.now(UTC).isoformat(),
        "feature_names": FEATURE_NAMES,
        "threshold": threshold,
        "metrics": metrics,
        "training_config": config,
        "promoted": promote,
    }
    if promote:
        deploy(model_dir, model_bytes, metadata, reference)
        log.info("deployed %s to %s", version, model_dir)
    log.info("training finished in %.1fs", time.perf_counter() - t0)
    return metadata


def _log_to_mlflow(
    settings: Settings,
    onnx_model,
    X_test,
    test_proba,
    config,
    metrics,
    importances,
    reference,
    promote,
    threshold,
) -> tuple[str, str]:
    import mlflow
    from mlflow import MlflowClient
    from mlflow.models import infer_signature

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
    client = MlflowClient()
    name = settings.registered_model_name
    with mlflow.start_run(run_name=f"lgbm-{config['reason']}") as run:
        mlflow.log_params(config)
        mlflow.log_param("threshold", round(threshold, 6))
        mlflow.log_metrics(metrics)
        mlflow.log_dict(importances, "feature_importance_gain.json")
        mlflow.log_dict({"feature_names": FEATURE_NAMES}, "features.json")
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = Path(tmp) / REFERENCE_FILE
            reference.to_parquet(ref_path, index=False)
            mlflow.log_artifact(str(ref_path), "drift_reference")
        signature = infer_signature(X_test[:100], test_proba[:100])
        mlflow.onnx.log_model(
            onnx_model, artifact_path="model", signature=signature, registered_model_name=name
        )
        run_id = run.info.run_id
    mv = max(client.search_model_versions(f"run_id='{run_id}'"), key=lambda v: int(v.version))
    client.set_registered_model_alias(name, "challenger", mv.version)
    client.set_model_version_tag(name, mv.version, "threshold", f"{threshold:.6f}")
    if promote:
        client.set_registered_model_alias(name, "champion", mv.version)
    log.info(
        "registered %s v%s (run %s)%s", name, mv.version, run_id, " as champion" if promote else ""
    )
    return f"v{mv.version}", run_id


# ------------------------------------------------------------------ watch


def watch(settings: Settings, args: argparse.Namespace) -> None:
    import redis

    client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    queue = settings.redis_key("control", "retrain")
    if current_champion(Path(settings.model_dir)) is None:
        log.info("no deployed model found - training initial model")
        _train_with_retry(settings, args, reason="bootstrap")
    log.info("waiting for retraining requests on %s", queue)
    while True:
        item = client.blpop([queue], timeout=0)
        if item is None:
            continue
        request = json.loads(item[1])
        log.warning("retraining requested: %s", request)
        _train_with_retry(
            settings,
            args,
            reason=request.get("reason", "drift"),
            drift_fraction=float(request.get("drift_fraction", 0.6)),
            seed=args.seed + int(time.time()) % 10_000,
        )
        client.set(
            settings.redis_key("control", "last_retrain"),
            json.dumps({"finished_at": time.time(), "request": request}),
        )


def _train_with_retry(settings, args, reason, drift_fraction=None, seed=None, attempts=5):
    for attempt in range(1, attempts + 1):
        try:
            return run_training(
                settings,
                args.events,
                args.accounts,
                args.rate,
                args.seed if seed is None else seed,
                args.drift_fraction if drift_fraction is None else drift_fraction,
                use_mlflow=not args.no_mlflow,
                force_promote=args.force_promote,
                reason=reason,
            )
        except Exception:
            log.exception("training attempt %d/%d failed", attempt, attempts)
            time.sleep(10 * attempt)
    raise RuntimeError("training failed repeatedly")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train, export and promote the fraud model")
    p.add_argument("--events", type=int, default=int(os.getenv("TRAIN_EVENTS", "500000")))
    p.add_argument("--accounts", type=int, default=get_settings().producer_accounts)
    p.add_argument("--rate", type=float, default=get_settings().producer_rate)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--drift-fraction", type=float, default=0.0)
    p.add_argument("--no-mlflow", action="store_true", help="skip MLflow logging/registry")
    p.add_argument("--force-promote", action="store_true")
    p.add_argument("--watch", action="store_true", help="run as a long-lived retraining service")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if args.watch:
        watch(settings, args)
    else:
        run_training(
            settings,
            args.events,
            args.accounts,
            args.rate,
            args.seed,
            args.drift_fraction,
            use_mlflow=not args.no_mlflow,
            force_promote=args.force_promote,
        )


if __name__ == "__main__":
    main()
