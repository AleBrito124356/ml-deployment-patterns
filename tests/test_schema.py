"""Dynamic request-schema generation and validation edge cases."""

import numpy as np
import pytest
from pydantic import ValidationError

from src.schema_utils import build_request_model, feature_names, hash_input, input_to_array

METADATA = {
    "name": "credit",
    "version": "v1",
    "features": [
        {"name": "age", "dtype": "float64", "min": 18.0, "max": 95.0, "mean": 42.0, "std": 13.0},
        {"name": "num_open_accounts", "dtype": "int64", "min": 0, "max": 40, "mean": 6, "std": 3},
    ],
}


def _valid_payload():
    return {"age": 37.5, "num_open_accounts": 4}


def test_valid_payload_passes():
    Model = build_request_model(METADATA)
    obj = Model(**_valid_payload())
    dumped = obj.model_dump()
    assert dumped["age"] == 37.5
    assert dumped["num_open_accounts"] == 4


def test_missing_field_names_the_field():
    Model = build_request_model(METADATA)
    payload = _valid_payload()
    del payload["age"]
    with pytest.raises(ValidationError) as excinfo:
        Model(**payload)
    fields = {".".join(str(p) for p in e["loc"]) for e in excinfo.value.errors()}
    assert "age" in fields


def test_wrong_type_names_the_field():
    Model = build_request_model(METADATA)
    payload = _valid_payload()
    payload["age"] = "not-a-number"
    with pytest.raises(ValidationError) as excinfo:
        Model(**payload)
    fields = {".".join(str(p) for p in e["loc"]) for e in excinfo.value.errors()}
    assert "age" in fields


def test_unknown_field_is_rejected():
    Model = build_request_model(METADATA)
    payload = _valid_payload()
    payload["ssn"] = "123-45-6789"
    with pytest.raises(ValidationError) as excinfo:
        Model(**payload)
    fields = {".".join(str(p) for p in e["loc"]) for e in excinfo.value.errors()}
    assert "ssn" in fields


def test_non_integer_float_rejected_for_int_field():
    Model = build_request_model(METADATA)
    payload = _valid_payload()
    payload["num_open_accounts"] = 3.7  # not a whole number
    with pytest.raises(ValidationError):
        Model(**payload)


def test_feature_names_order_preserved():
    assert feature_names(METADATA) == ["age", "num_open_accounts"]


def test_input_to_array_orders_and_types():
    arr = input_to_array(_valid_payload(), METADATA, dtype=np.float32)
    assert arr.shape == (1, 2)
    assert arr.dtype == np.float32
    np.testing.assert_allclose(arr[0], [37.5, 4.0])


def test_hash_input_is_stable_and_order_independent():
    a = hash_input({"age": 37.5, "num_open_accounts": 4})
    b = hash_input({"num_open_accounts": 4, "age": 37.5})
    assert a == b
    assert a != hash_input({"age": 38.0, "num_open_accounts": 4})
