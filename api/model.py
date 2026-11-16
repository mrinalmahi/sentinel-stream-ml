"""ONNX Runtime model holder with hot reload from the shared model directory."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from common.features import FEATURE_NAMES

log = logging.getLogger("api.model")


@dataclass(frozen=True)
class LoadedModel:
    session: ort.InferenceSession
    version: str
    threshold: float
    metadata: dict
    mtime: float


class ModelManager:
    """Loads ``model.onnx`` + ``metadata.json`` and swaps them atomically on change.

    The trainer writes ``metadata.json`` last, so its mtime is the reload signal.
    """

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self._current: LoadedModel | None = None
        self._lock = threading.Lock()

    @property
    def current(self) -> LoadedModel | None:
        return self._current

    @property
    def ready(self) -> bool:
        return self._current is not None

    def load_if_changed(self) -> bool:
        meta_path = self.model_dir / "metadata.json"
        model_path = self.model_dir / "model.onnx"
        if not (meta_path.exists() and model_path.exists()):
            return False
        mtime = meta_path.stat().st_mtime
        if self._current is not None and mtime == self._current.mtime:
            return False
        with self._lock:
            metadata = json.loads(meta_path.read_text())
            if metadata.get("feature_names") != FEATURE_NAMES:
                log.error(
                    "model %s expects different features; refusing to load",
                    metadata.get("model_version"),
                )
                return False
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(
                model_path.read_bytes(), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._current = LoadedModel(
                session=session,
                version=str(metadata["model_version"]),
                threshold=float(metadata["threshold"]),
                metadata=metadata,
                mtime=mtime,
            )
        log.info("loaded model %s (threshold %.4f)", self._current.version, self._current.threshold)
        return True

    def predict_proba(self, features: list[float]) -> tuple[float, LoadedModel]:
        model = self._current
        if model is None:
            raise RuntimeError("no model loaded")
        x = np.asarray([features], dtype=np.float32)
        proba = model.session.run(["probabilities"], {"input": x})[0]
        return float(proba[0][1]), model
