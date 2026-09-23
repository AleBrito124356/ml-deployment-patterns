"""The input contract, shared by the HTTP API and batch scoring.

These functions turn a model's ``metadata.json`` into a runtime contract:

* ``build_request_model`` builds a Pydantic model *from the metadata* so the
  API validates exactly the features the model was trained on. Add a feature to
  training and the API contract updates itself the next time the model loads.
  Unknown fields, wrong types, and non-finite numbers (``NaN``, ``Infinity``)
  are rejected with the offending field named.
* ``check_ranges`` compares validated values with the training range recorded
  in metadata (``min``/``max`` widened by ``margin_std`` standard deviations).
  What happens to an out-of-range value is a policy (``RangePolicy``):
  ``warn`` scores it and reports a warning, ``reject`` refuses it, ``off``
  skips the check.
* ``validate_frame`` applies the same rules to a pandas chunk for batch
  scoring, returning a per-row reason instead of raising, so one bad cell
  cannot kill a million-row job.
* ``input_to_array`` puts validated values into the feature order the model
  expects (order matters for both sklearn and ONNX inference).
* ``hash_input`` produces a stable digest (optionally a keyed HMAC) so request
  logs can record *that* a request happened without storing raw values.

Kept backend-agnostic on purpose: both servers and the batch scorer import
from here so their contract is identical by construction.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type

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

RANGE_POLICIES = ("warn", "reject", "off")
DEFAULT_RANGE_POLICY = "warn"
DEFAULT_RANGE_MARGIN_STD = 0.5


def feature_names(metadata: Mapping[str, Any]) -> List[str]:
    """Ordered feature names, as trained."""
    return [f["name"] for f in metadata["features"]]


def _py_type(dtype: str) -> type:
    return _DTYPE_TO_PY.get(dtype, float)


def is_int_dtype(dtype: str) -> bool:
    return _py_type(dtype) is int


def build_request_model(metadata: Mapping[str, Any]) -> Type[BaseModel]:
    """Create a Pydantic request model from a model's metadata.

    Every feature becomes a required field with the correct Python type.
    ``extra="forbid"`` means unknown fields are rejected and *named* in the
    error, which is what you want when a client sends a stale schema.
    ``allow_inf_nan=False`` rejects ``NaN`` / ``Infinity`` (Python's JSON
    parser accepts both), which would otherwise crash sklearn or be silently
    scored by onnxruntime.
    """
    fields: Dict[str, Any] = {}
    for f in metadata["features"]:
        pytype = _py_type(f["dtype"])
        description = f"{f['name']} [{f['dtype']}]"
        if "min" in f and "max" in f:
            description += f", training range [{f['min']:.6g}, {f['max']:.6g}]"
        fields[f["name"]] = (pytype, Field(..., description=description))

    model_name = f"{str(metadata['name']).title()}{str(metadata['version']).upper()}Request"
    model = create_model(
        model_name,
        __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
        **fields,
    )
    return model


# --------------------------------------------------------------------------- #
# Training-range policy
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RangePolicy:
    """What to do with a value outside the (widened) training range."""

    mode: str = DEFAULT_RANGE_POLICY
    margin_std: float = DEFAULT_RANGE_MARGIN_STD

    def __post_init__(self) -> None:
        if self.mode not in RANGE_POLICIES:
            raise ValueError(f"range policy must be one of {RANGE_POLICIES}, got '{self.mode}'")
        if not math.isfinite(self.margin_std) or self.margin_std < 0:
            raise ValueError(f"range margin must be a finite number >= 0, got {self.margin_std}")

    @classmethod
    def parse(cls, mode: Optional[str], margin_std: Optional[str | float] = None) -> "RangePolicy":
        mode_value = (mode or DEFAULT_RANGE_POLICY).strip().lower()
        margin_value = DEFAULT_RANGE_MARGIN_STD if margin_std in (None, "") else float(margin_std)
        return cls(mode=mode_value, margin_std=margin_value)


def allowed_ranges(metadata: Mapping[str, Any], margin_std: float) -> Dict[str, Tuple[float, float]]:
    """Per-feature ``(low, high)`` = training min/max widened by ``margin_std`` std."""
    out: Dict[str, Tuple[float, float]] = {}
    for f in metadata["features"]:
        if "min" not in f or "max" not in f:
            continue
        std = float(f.get("std", 0.0) or 0.0)
        out[f["name"]] = (float(f["min"]) - margin_std * std, float(f["max"]) + margin_std * std)
    return out


def check_ranges(
    values: Mapping[str, Any], metadata: Mapping[str, Any], policy: RangePolicy
) -> List[Dict[str, Any]]:
    """List every feature whose value lies outside its allowed range.

    Returns ``[]`` when the policy is ``off``. Each issue names the field, the
    value and the allowed interval, in the same shape as validation errors.
    """
    if policy.mode == "off":
        return []
    issues: List[Dict[str, Any]] = []
    for name, (low, high) in allowed_ranges(metadata, policy.margin_std).items():
        if name not in values:
            continue
        value = float(values[name])
        if value < low or value > high:
            issues.append(
                {
                    "field": name,
                    "error": (
                        f"value {value:.6g} is outside the training range "
                        f"[{low:.6g}, {high:.6g}] (min/max +/- {policy.margin_std:g} std)"
                    ),
                    "type": "out_of_training_range",
                    "value": value,
                    "allowed": [low, high],
                }
            )
    return issues


# --------------------------------------------------------------------------- #
# Batch (DataFrame) validation: same rules, row-level reasons instead of raising
# --------------------------------------------------------------------------- #


def validate_frame(
    frame: Any, metadata: Mapping[str, Any], policy: RangePolicy
) -> Tuple[Any, np.ndarray, List[str], List[str]]:
    """Validate a pandas chunk against the contract.

    Returns ``(features, valid_mask, reasons, out_of_range)`` where
    ``features`` is a float64 DataFrame of the coerced feature columns,
    ``valid_mask`` marks rows that may be scored, ``reasons[i]`` explains why
    row ``i`` was rejected (empty string if valid) and ``out_of_range[i]``
    lists out-of-range fields for rows scored under the ``warn`` policy.

    Raises ``ValueError`` only for problems that affect every row (a required
    column is missing entirely).
    """
    import pandas as pd

    names = feature_names(metadata)
    missing = [c for c in names if c not in frame.columns]
    if missing:
        raise ValueError(f"input is missing required feature columns: {missing}")

    n = len(frame)
    problems: List[List[str]] = [[] for _ in range(n)]
    warnings_: List[List[str]] = [[] for _ in range(n)]
    coerced: Dict[str, np.ndarray] = {}
    ranges = allowed_ranges(metadata, policy.margin_std) if policy.mode != "off" else {}
    dtypes = {f["name"]: f.get("dtype", "float64") for f in metadata["features"]}

    for name in names:
        raw = frame[name]
        blank = raw.isna().to_numpy()
        if raw.dtype == object:
            blank = blank | raw.astype(str).str.strip().eq("").to_numpy()
        numeric = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=np.float64)
        not_numeric = np.isnan(numeric) & ~blank
        non_finite = np.isinf(numeric)
        usable = np.isfinite(numeric)
        not_integer = np.zeros(n, dtype=bool)
        if is_int_dtype(dtypes[name]):
            not_integer = usable & (np.floor(numeric) != numeric)
        for idx in np.flatnonzero(blank):
            problems[idx].append(f"{name}: missing value")
        for idx in np.flatnonzero(not_numeric):
            problems[idx].append(f"{name}: not a number ({str(raw.iloc[idx])[:40]!r})")
        for idx in np.flatnonzero(non_finite):
            problems[idx].append(f"{name}: non-finite value")
        for idx in np.flatnonzero(not_integer):
            problems[idx].append(f"{name}: not an integer ({numeric[idx]:g})")
        if name in ranges:
            low, high = ranges[name]
            outside = usable & ((numeric < low) | (numeric > high))
            for idx in np.flatnonzero(outside):
                message = f"{name}: {numeric[idx]:.6g} outside training range [{low:.6g}, {high:.6g}]"
                if policy.mode == "reject":
                    problems[idx].append(message)
                else:
                    warnings_[idx].append(name)
        coerced[name] = numeric

    reasons = ["; ".join(p) for p in problems]
    valid = np.array([not p for p in problems], dtype=bool)
    out_of_range = [",".join(w) for w in warnings_]
    features = pd.DataFrame(coerced, index=frame.index)
    return features, valid, reasons, out_of_range


def input_to_array(
    payload: Mapping[str, Any],
    metadata: Mapping[str, Any],
    dtype: Any = np.float32,
) -> np.ndarray:
    """Build a ``(1, n_features)`` array in the model's feature order.

    ``dtype`` is ``float32`` for ONNX Runtime and ``float64`` for sklearn.
    Raises ``KeyError`` if a feature is missing (callers validate first).
    """
    return rows_to_array([payload], metadata, dtype=dtype)


def rows_to_array(
    rows: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any],
    dtype: Any = np.float64,
) -> np.ndarray:
    """Build an ``(n_rows, n_features)`` array in the model's feature order."""
    names = feature_names(metadata)
    return np.asarray([[float(row[name]) for name in names] for row in rows], dtype=dtype).reshape(
        len(rows), len(names)
    )


def hash_input(payload: Mapping[str, Any], salt: Optional[str] = None) -> str:
    """Stable digest of a request payload.

    Privacy note: request logs store this digest, never the raw feature values.
    Canonical JSON (sorted keys, no whitespace) keeps the hash reproducible.

    Without ``salt`` this is a plain SHA-256, which is reproducible but, for a
    low-entropy input space, can be brute-forced back to the inputs by anyone
    holding the log. With ``salt`` (``REQUEST_LOG_SALT``) it is an
    HMAC-SHA256: still stable for joins and de-duplication inside your
    systems, useless without the key.
    """
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    if salt:
        return hmac.new(salt.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256).hexdigest()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
