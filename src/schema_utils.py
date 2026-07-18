"""Shared serving helpers.

These functions turn a model's ``metadata.json`` into a runtime input contract:

* ``build_request_model`` builds a Pydantic model *from the metadata* so the
  API validates exactly the features the model was trained on. Add a feature to
  training and the API contract updates itself the next time the model loads.
* ``input_to_array`` puts validated values into the feature order the model
  expects (order matters for both sklearn and ONNX inference).
* ``hash_input`` produces a stable digest so request logs can record *that* a
  request happened without storing the raw feature values.

Kept backend-agnostic on purpose: both ``serve_fastapi`` and ``serve_onnx``
import from here so their request contract is guaranteed identical.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Mapping, Type

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, create_model

# Map the dtype strings we persist in metadata to Python types Pydantic checks.
_DTYPE_TO_PY: Dict[str, type] = {
    "int8": int,
    "int16": int,
    "int32": int,
    "int64": int,
    "float16": float,
    "float32": float,
    "float64": float,
}


def feature_names(metadata: Mapping[str, Any]) -> List[str]:
    """Ordered feature names, as trained."""
    return [f["name"] for f in metadata["features"]]


def _py_type(dtype: str) -> type:
    return _DTYPE_TO_PY.get(dtype, float)


def build_request_model(metadata: Mapping[str, Any]) -> Type[BaseModel]:
    """Create a Pydantic request model from a model's metadata.

    Every feature becomes a required field with the correct Python type.
    ``extra="forbid"`` means unknown fields are rejected and *named* in the
    error, which is what you want when a client sends a stale schema.
    """
    fields: Dict[str, Any] = {}
    for f in metadata["features"]:
        pytype = _py_type(f["dtype"])
        description = f"{f['name']} [{f['dtype']}]"
        fields[f["name"]] = (pytype, Field(..., description=description))

    model_name = f"{str(metadata['name']).title()}{str(metadata['version']).upper()}Request"
    model = create_model(
        model_name,
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )
    return model


def input_to_array(
    payload: Mapping[str, Any],
    metadata: Mapping[str, Any],
    dtype: Any = np.float32,
) -> np.ndarray:
    """Build a ``(1, n_features)`` array in the model's feature order.

    ``dtype`` is ``float32`` for ONNX Runtime and ``float64`` for sklearn.
    Raises ``KeyError`` if a feature is missing (callers validate first).
    """
    names = feature_names(metadata)
    row = [float(payload[name]) for name in names]
    return np.asarray([row], dtype=dtype)


def hash_input(payload: Mapping[str, Any]) -> str:
    """Stable SHA-256 of a request payload.

    Privacy note: request logs store this digest, never the raw feature values.
    Canonical JSON (sorted keys, no whitespace) keeps the hash reproducible.
    """
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
