import json

import numpy as np
import pytest

from api.model import ModelManager
from common.features import FEATURE_NAMES
from training.features import build_dataset, time_split
from training.train import deploy, export_onnx, onnx_predict, run_training, train_model


@pytest.fixture(scope="module")
def dataset():
    return build_dataset(n_events=40_000, n_accounts=1000, rate=20, seed=9, burn_in_seconds=300)


def test_dataset_has_features_and_labels(dataset):
    assert list(dataset.columns[: len(FEATURE_NAMES)]) == FEATURE_NAMES
    assert dataset["label"].isin([0, 1]).all()
    assert 0.003 < dataset["label"].mean() < 0.05
    assert not dataset[FEATURE_NAMES].isna().any().any()


def test_time_split_is_chronological(dataset):
    train, valid, test = time_split(dataset)
    assert train["timestamp"].max() <= valid["timestamp"].min()
    assert valid["timestamp"].max() <= test["timestamp"].min()
    assert len(train) + len(valid) + len(test) == len(dataset)


def test_model_learns_and_onnx_matches(dataset):
    train, valid, test = time_split(dataset)
    model = train_model(train, valid)
    X = test[FEATURE_NAMES].to_numpy(np.float32)
    lgbm = model.predict_proba(X)[:, 1]
    onnx = onnx_predict(export_onnx(model).SerializeToString(), X)
    assert np.quantile(np.abs(lgbm - onnx), 0.999) < 1e-3
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(test["label"], lgbm) > 0.9


def test_end_to_end_training_deploys_loadable_model(settings):
    # rate 10/s x 60k events = 100 simulated minutes, 40 of them after the 1h burn-in
    meta = run_training(settings, events=60_000, accounts=800, rate=10, seed=1, use_mlflow=False)
    assert meta["promoted"] is True
    manager = ModelManager(settings.model_dir)
    assert manager.load_if_changed()
    proba, model = manager.predict_proba([0.0] * len(FEATURE_NAMES))
    assert 0.0 <= proba <= 1.0
    assert model.version == meta["model_version"]
    assert not manager.load_if_changed()  # unchanged -> no reload


def test_model_manager_rejects_feature_mismatch(tmp_path, dataset):
    train, valid, _ = time_split(dataset)
    model_bytes = export_onnx(train_model(train, valid)).SerializeToString()
    meta = {"model_version": "bad", "threshold": 0.5, "feature_names": ["something_else"]}
    deploy(tmp_path, model_bytes, meta, dataset[FEATURE_NAMES].head(10).assign(prediction=0.1))
    assert json.loads((tmp_path / "metadata.json").read_text())["model_version"] == "bad"
    assert ModelManager(tmp_path).load_if_changed() is False
