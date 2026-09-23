"""Inference backends: the only part that differs between joblib and ONNX serving.

A backend knows how to load a verified artifact from the registry and how to
turn an ``(n_rows, n_features)`` matrix into class probabilities. Everything
else (contract, validation, logging, metrics, drift, shadowing, batch
scoring) is shared, so both backends expose the identical behaviour by
construction instead of by copy-paste.

Both loaders go through the registry's integrity checks: ``model.joblib`` is
verified against ``sha256`` and ``model.onnx`` against ``onnx_sha256`` before
either is deserialized.
"""

from __future__ import annotations

from typing import Any, Dict, List, Protocol, Tuple, Type

import numpy as np

from src.registry import ModelRecord, ModelRegistry


class Backend(Protocol):
    """What the serving core and the batch scorer need from an inference engine."""

    name: str
    artifact: str  # registry artifact kind: "joblib" or "onnx"
    dtype: Any  # numpy dtype the engine consumes

    def load(self, registry: ModelRegistry, model: str, version: str) -> Tuple[Any, ModelRecord]:
        """Resolve, verify and load (cached by the registry)."""

    def predict_proba(self, handle: Any, matrix: np.ndarray) -> np.ndarray:
        """``(n, n_features)`` -> ``(n, n_classes)`` probabilities."""


class SklearnBackend:
    """Unpickles the calibrated scikit-learn estimator (``model.joblib``)."""

    name = "sklearn-joblib"
    artifact = "joblib"
    dtype = np.float64

    def load(self, registry: ModelRegistry, model: str, version: str) -> Tuple[Any, ModelRecord]:
        return registry.load_model(model, version)

    def predict_proba(self, handle: Any, matrix: np.ndarray) -> np.ndarray:
        return np.asarray(handle.predict_proba(np.asarray(matrix, dtype=self.dtype)))


class OnnxBackend:
    """Runs ``model.onnx`` on onnxruntime; no scikit-learn import on the hot path."""

    name = "onnxruntime"
    artifact = "onnx"
    dtype = np.float32

    def load(self, registry: ModelRegistry, model: str, version: str) -> Tuple[Any, ModelRecord]:
        return registry.load_onnx(model, version)

    def predict_proba(self, handle: Any, matrix: np.ndarray) -> np.ndarray:
        input_name = handle.get_inputs()[0].name
        outputs = handle.run(None, {input_name: np.asarray(matrix, dtype=self.dtype)})
        # skl2onnx classifier outputs are [label, probabilities] (zipmap=False).
        return np.asarray(outputs[1], dtype=np.float64)


BACKENDS: Dict[str, Type] = {
    "sklearn": SklearnBackend,
    "joblib": SklearnBackend,
    "sklearn-joblib": SklearnBackend,
    "onnx": OnnxBackend,
    "onnxruntime": OnnxBackend,
}


def get_backend(backend: Any) -> Backend:
    """Accept a backend instance or a name (``sklearn`` / ``onnx``)."""
    if isinstance(backend, str):
        try:
            return BACKENDS[backend.lower()]()
        except KeyError:
            raise ValueError(f"unknown backend '{backend}', expected sklearn or onnx") from None
    return backend


def classes_of(record: ModelRecord, n_columns: int) -> List[int]:
    """Class labels in probability-column order (metadata is the source of truth)."""
    classes = record.metadata.get("classes")
    if not classes or len(classes) != n_columns:
        classes = list(range(n_columns))
    return [int(c) for c in classes]


def summarize_proba(record: ModelRecord, proba: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """``(labels, positive_probability, classes)`` for a probability matrix."""
    proba = np.asarray(proba, dtype=np.float64)
    classes = classes_of(record, proba.shape[1])
    positive = int(record.metadata.get("positive_class", 1))
    positive_idx = classes.index(positive) if positive in classes else proba.shape[1] - 1
    labels = np.asarray(classes)[np.argmax(proba, axis=1)]
    return labels, proba[:, positive_idx], classes
