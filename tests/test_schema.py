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


# --------------------------------------------------------------------------- #
# Non-finite values, training-range policy, batch validation, keyed hashing
# --------------------------------------------------------------------------- #

import math  # noqa: E402

import pandas as pd  # noqa: E402

from src.schema_utils import RangePolicy, check_ranges, validate_frame  # noqa: E402


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_values_are_rejected(value):
    Model = build_request_model(METADATA)
    with pytest.raises(ValidationError) as excinfo:
        Model(**{**_valid_payload(), "age": value})
    assert excinfo.value.errors()[0]["type"] == "finite_number"


def test_range_policy_parse_and_validation():
    assert RangePolicy.parse(None) == RangePolicy("warn", 0.5)
    assert RangePolicy.parse(" REJECT ", "1.5") == RangePolicy("reject", 1.5)
    with pytest.raises(ValueError):
        RangePolicy.parse("sometimes")
    with pytest.raises(ValueError):
        RangePolicy("warn", -1.0)


def test_check_ranges_uses_min_max_widened_by_std():
    # age: min 18, max 95, std 13 -> margin 1 std -> [5, 108]
    policy = RangePolicy("warn", 1.0)
    assert check_ranges({"age": 6.0, "num_open_accounts": 4}, METADATA, policy) == []
    issues = check_ranges({"age": 4.0, "num_open_accounts": 44}, METADATA, policy)
    assert [i["field"] for i in issues] == ["age", "num_open_accounts"]
    assert issues[0]["allowed"] == [5.0, 108.0]
    assert check_ranges({"age": -1e9}, METADATA, RangePolicy("off")) == []


def test_validate_frame_reports_row_level_reasons():
    frame = pd.DataFrame(
        {
            "age": [30, None, "abc", "inf", 40, 500, 25],
            "num_open_accounts": [3, 4, 5, 6, 2.5, 7, " "],
        }
    )
    features, valid, reasons, out_of_range = validate_frame(frame, METADATA, RangePolicy("warn", 0.0))
    assert valid.tolist() == [True, False, False, False, False, True, False]
    assert reasons[1] == "age: missing value"
    assert reasons[2].startswith("age: not a number")
    assert reasons[3] == "age: non-finite value"
    assert reasons[4] == "num_open_accounts: not an integer (2.5)"
    assert reasons[6] == "num_open_accounts: missing value"
    assert out_of_range[5] == "age"  # scored under warn, flagged
    assert features["age"].iloc[0] == 30.0 and math.isnan(features["age"].iloc[1])

    _, valid_reject, reasons_reject, _ = validate_frame(frame, METADATA, RangePolicy("reject", 0.0))
    assert not valid_reject[5]
    assert "outside training range" in reasons_reject[5]


def test_validate_frame_missing_column_is_fatal():
    with pytest.raises(ValueError, match="num_open_accounts"):
        validate_frame(pd.DataFrame({"age": [1.0]}), METADATA, RangePolicy())


def test_hash_input_with_salt_is_an_hmac():
    import hashlib
    import hmac as hmac_mod
    import json as json_mod

    payload = {"age": 37.5, "num_open_accounts": 4}
    canonical = json_mod.dumps(payload, sort_keys=True, separators=(",", ":"))
    expected = hmac_mod.new(b"k", canonical.encode(), hashlib.sha256).hexdigest()
    assert hash_input(payload, salt="k") == expected
    assert hash_input(payload, salt="k") != hash_input(payload)
