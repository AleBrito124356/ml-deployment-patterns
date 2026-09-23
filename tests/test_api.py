"""The HTTP contract, asserted identically against both backends.

Every test that takes the ``backend`` fixture runs twice, once for the
sklearn/joblib server and once for the ONNX server, which is what "same
contract" has to mean.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.monitoring import find_samples, parse_exposition
from src.schema_utils import RangePolicy
from src.serving import ServingSettings, create_app

BACKENDS = ("sklearn", "onnx")
BACKEND_NAMES = {"sklearn": "sklearn-joblib", "onnx": "onnxruntime"}


def make_client(root: Path, backend: str, log: Path | None = None, **overrides) -> TestClient:
    settings = ServingSettings(model_root=str(root), request_log=str(log) if log else "", **overrides)
    return TestClient(create_app(backend, settings))


@pytest.fixture(params=BACKENDS)
def backend(request) -> str:
    return request.param


@pytest.fixture
def client(trained_registry, backend) -> TestClient:
    return make_client(trained_registry, backend)


def _raw_post(client: TestClient, url: str, payload: dict, replace: tuple[str, str]) -> "object":
    body = json.dumps(payload).replace(*replace)
    return client.post(url, content=body, headers={"content-type": "application/json"})


def _fields(response) -> set[str]:
    return {item["field"] for item in response.json()["detail"]}


# --------------------------------------------------------------------------- #
# Happy path and parity
# --------------------------------------------------------------------------- #


def test_predict_ok(client, backend, payload):
    response = client.post("/predict/credit/latest", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model"] == "credit" and body["version"] == "v1"
    assert body["backend"] == BACKEND_NAMES[backend]
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert "warnings" not in body
    assert response.headers["x-request-id"]


def test_both_backends_return_the_same_score(trained_registry, payload):
    scores = {
        b: make_client(trained_registry, b).post("/predict/credit/v1", json=payload).json()
        for b in BACKENDS
    }
    assert scores["sklearn"]["prediction"] == scores["onnx"]["prediction"]
    assert scores["sklearn"]["probability"] == pytest.approx(scores["onnx"]["probability"], abs=1e-5)


def test_request_id_is_echoed(client, payload):
    response = client.post("/predict/credit/v1", json=payload, headers={"X-Request-ID": "abc-123"})
    assert response.headers["x-request-id"] == "abc-123"


# --------------------------------------------------------------------------- #
# Contract violations: 422 naming the field, on both backends
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_rejected(client, payload, token):
    response = _raw_post(client, "/predict/credit/latest", payload, ('"age": 34', f'"age": {token}'))
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail[0]["field"] == "age"
    assert detail[0]["type"] == "finite_number"


def test_non_finite_int_field_is_rejected(client, payload):
    response = _raw_post(
        client, "/predict/credit/latest", payload, ('"num_open_accounts": 5', '"num_open_accounts": NaN')
    )
    assert response.status_code == 422
    assert _fields(response) == {"num_open_accounts"}


def test_unknown_field_is_named(client, payload):
    response = client.post("/predict/credit/latest", json={**payload, "ssn": "123-45-6789"})
    assert response.status_code == 422
    assert _fields(response) == {"ssn"}


def test_wrong_type_is_named(client, payload):
    response = client.post("/predict/credit/latest", json={**payload, "age": "old"})
    assert response.status_code == 422
    assert _fields(response) == {"age"}
    assert response.json()["detail"][0]["type"] == "float_parsing"


def test_missing_field_is_named(client, payload):
    del payload["loan_amount"]
    response = client.post("/predict/credit/latest", json=payload)
    assert response.status_code == 422
    assert _fields(response) == {"loan_amount"}


def test_non_object_body_is_422(client):
    assert client.post("/predict/credit/latest", json=[1, 2, 3]).status_code == 422


@pytest.mark.parametrize("url", ["/predict/credit/v9", "/predict/fraud/latest"])
def test_unknown_model_or_version_is_404(client, payload, url):
    response = client.post(url, json=payload)
    assert response.status_code == 404
    assert "not found" in response.json()["detail"] or "no versions" in response.json()["detail"]


# --------------------------------------------------------------------------- #
# Integrity: a corrupted artifact is a clean 503 on both backends
# --------------------------------------------------------------------------- #


def test_tampered_artifact_is_503(registry_copy, backend, payload):
    artifact = registry_copy / "credit_v1" / ("model.joblib" if backend == "sklearn" else "model.onnx")
    blob = bytearray(artifact.read_bytes())
    blob[2000:2064] = b"\x00" * 64
    artifact.write_bytes(bytes(blob))
    response = make_client(registry_copy, backend).post("/predict/credit/v1", json=payload)
    assert response.status_code == 503
    assert "integrity check failed" in response.json()["detail"]


def test_missing_onnx_is_503_with_hint(registry_copy, payload):
    directory = registry_copy / "credit_v1"
    (directory / "model.onnx").unlink()
    meta_path = directory / "metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata.pop("onnx_sha256")
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    response = make_client(registry_copy, "onnx").post("/predict/credit/v1", json=payload)
    assert response.status_code == 503
    assert "onnx_export" in response.json()["detail"]


# --------------------------------------------------------------------------- #
# Training-range policy
# --------------------------------------------------------------------------- #


def test_range_policy_warn_scores_and_reports(trained_registry, backend, payload):
    client = make_client(trained_registry, backend, range_policy=RangePolicy("warn"))
    response = client.post("/predict/credit/v1", json={**payload, "age": -500})
    assert response.status_code == 200
    warnings = response.json()["warnings"]
    assert [w["field"] for w in warnings] == ["age"]
    assert warnings[0]["type"] == "out_of_training_range"


def test_range_policy_reject_is_422(trained_registry, backend, payload):
    client = make_client(trained_registry, backend, range_policy=RangePolicy("reject"))
    response = client.post("/predict/credit/v1", json={**payload, "age": -500, "loan_amount": 1e9})
    assert response.status_code == 422
    assert _fields(response) == {"age", "loan_amount"}
    assert client.post("/predict/credit/v1", json=payload).status_code == 200


def test_range_policy_off_skips_the_check(trained_registry, backend, payload):
    client = make_client(trained_registry, backend, range_policy=RangePolicy("off"))
    response = client.post("/predict/credit/v1", json={**payload, "age": -500})
    assert response.status_code == 200
    assert "warnings" not in response.json()


def test_schema_endpoint_exposes_ranges(client):
    body = client.get("/models/credit/latest/schema").json()
    assert body["version"] == "v1"
    assert "age" in body["input_schema"]["properties"]
    low, high = body["allowed_ranges"]["age"]["min"], body["allowed_ranges"]["age"]["max"]
    assert low < 18.0 + 1e-9 and high > 80.0
    assert body["range_policy"]["mode"] == "warn"


# --------------------------------------------------------------------------- #
# Batch endpoint
# --------------------------------------------------------------------------- #


def test_batch_scores_valid_rows_and_indexes_errors(client, payload):
    instances = [payload, {**payload, "age": "old"}, "not-an-object", {**payload, "age": 51}]
    response = client.post("/predict/credit/v1/batch", json={"instances": instances})
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["n_instances"], body["n_scored"], body["n_rejected"]) == (4, 2, 2)
    assert [p["index"] for p in body["predictions"]] == [0, 3]
    assert [e["index"] for e in body["errors"]] == [1, 2]
    assert body["errors"][0]["errors"][0]["field"] == "age"
    single = client.post("/predict/credit/v1", json=payload).json()
    # onnxruntime may sum trees in a different order for n>1 rows: 1e-6, not bit-exact.
    assert body["predictions"][0]["probability"] == pytest.approx(single["probability"], abs=1e-6)


def test_batch_strict_mode_rejects_the_whole_request(client, payload):
    response = client.post(
        "/predict/credit/v1/batch?strict=true", json={"instances": [payload, {**payload, "age": None}]}
    )
    assert response.status_code == 422
    assert response.json()["detail"]["errors"][0]["index"] == 1


def test_batch_limits(trained_registry, backend, payload):
    client = make_client(trained_registry, backend, max_batch_size=3)
    assert client.post("/predict/credit/v1/batch", json={"instances": [payload] * 4}).status_code == 413
    assert client.post("/predict/credit/v1/batch", json={"instances": []}).status_code == 422
    assert client.post("/predict/credit/v1/batch", json={"rows": [payload]}).status_code == 422
    assert client.post("/predict/credit/v9/batch", json={"instances": [payload]}).status_code == 404


def test_batch_reports_range_warnings_per_row(client, payload):
    body = client.post(
        "/predict/credit/v1/batch", json={"instances": [payload, {**payload, "months_employed": 5000}]}
    ).json()
    assert "warnings" not in body["predictions"][0]
    assert body["predictions"][1]["warnings"][0]["field"] == "months_employed"


# --------------------------------------------------------------------------- #
# Metrics: parse the real exposition and check it against what was sent
# --------------------------------------------------------------------------- #


def test_metrics_histograms_and_counters_match_traffic(trained_registry, backend, payload):
    client = make_client(trained_registry, backend)
    name = BACKEND_NAMES[backend]
    for _ in range(7):
        assert client.post("/predict/credit/v1", json=payload).status_code == 200
    for _ in range(3):
        assert client.post("/predict/credit/v1", json={**payload, "age": "x"}).status_code == 422
    client.post("/predict/credit/v1", json={**payload, "age": -500})  # warn -> scored
    client.post("/predict/credit/v1/batch", json={"instances": [payload] * 5})

    samples = parse_exposition(client.get("/metrics").text)

    def one(metric: str, **labels) -> float:
        found = find_samples(samples, metric, **labels)
        assert len(found) == 1, (metric, labels, found)
        return found[0][1]

    common = {"model": "credit", "version": "v1", "backend": name}
    assert one("ml_prediction_latency_seconds_count", endpoint="predict", **common) == 8
    assert one("ml_prediction_latency_seconds_count", endpoint="batch", **common) == 1
    buckets = find_samples(samples, "ml_prediction_latency_seconds_bucket", endpoint="predict", **common)
    counts = [value for _, value in buckets]
    assert counts == sorted(counts)  # cumulative
    assert buckets[-1][0]["le"] == "+Inf" and counts[-1] == 8
    assert one("ml_prediction_latency_seconds_sum", endpoint="predict", **common) > 0

    route = "/predict/{model}/{version}"
    assert one("ml_http_requests_total", method="POST", route=route, code="200") == 8
    assert one("ml_http_requests_total", method="POST", route=route, code="422") == 3
    assert one("ml_http_request_duration_seconds_count", method="POST", route=route) == 11
    assert one("ml_prediction_rows_total", model="credit", version="v1", endpoint="predict", outcome="rejected") == 3
    assert one("ml_prediction_rows_total", model="credit", version="v1", endpoint="batch", outcome="scored") == 5
    assert one("ml_input_out_of_range_total", model="credit", version="v1", feature="age") == 1
    assert one("ml_predictions_total", model="credit", version="v1") == 13
    assert one("ml_feature_samples", model="credit", version="v1", feature="age") == 13


def test_reload_picks_up_a_new_version(registry_copy, backend, payload):
    from src.onnx_export import export_onnx
    from src.train_demo import train_model

    client = make_client(registry_copy, backend)
    assert client.post("/predict/credit/latest", json=payload).json()["version"] == "v1"
    train_model(out=registry_copy, version="v2", rows=1500, n_estimators=15, quiet=True)
    export_onnx(root=registry_copy, version="v2", quiet=True)
    assert client.post("/predict/credit/latest", json=payload).json()["version"] == "v1"  # cached index
    assert client.post("/reload").json() == {"status": "reloaded", "versions": 2}
    assert client.post("/predict/credit/latest", json=payload).json()["version"] == "v2"


# --------------------------------------------------------------------------- #
# Request log privacy
# --------------------------------------------------------------------------- #


def _log_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_request_log_hashes_inputs(trained_registry, backend, payload, tmp_path):
    log = tmp_path / "requests.jsonl"
    client = make_client(trained_registry, backend, log=log)
    response = client.post("/predict/credit/v1", json=payload, headers={"X-Request-ID": "req-1"})
    (entry,) = _log_lines(log)
    assert entry["request_id"] == "req-1"
    assert entry["probability"] == response.json()["probability"]
    assert not set(entry) & set(payload)  # no raw feature values are logged
    canonical = json.dumps(
        {**payload, "age": 34.0, "annual_income": 48000.0, "loan_amount": 12000.0},
        sort_keys=True, separators=(",", ":"),
    )
    assert entry["input_hash"] == hashlib.sha256(canonical.encode()).hexdigest()


def test_request_log_salt_makes_hashes_keyed(trained_registry, payload, tmp_path):
    plain, salted = tmp_path / "plain.jsonl", tmp_path / "salted.jsonl"
    make_client(trained_registry, "sklearn", log=plain).post("/predict/credit/v1", json=payload)
    make_client(trained_registry, "sklearn", log=salted, request_log_salt="s3cret").post(
        "/predict/credit/v1", json=payload
    )
    (a,), (b,) = _log_lines(plain), _log_lines(salted)
    assert a["input_hash"] != b["input_hash"]
    assert len(b["input_hash"]) == 64


# --------------------------------------------------------------------------- #
# The module-level apps used by uvicorn / the Dockerfile still exist
# --------------------------------------------------------------------------- #


def test_module_apps_are_thin_wrappers():
    import src.serve_fastapi as joblib_server
    import src.serve_onnx as onnx_server

    assert joblib_server.app.state.serving.backend.name == "sklearn-joblib"
    assert onnx_server.app.state.serving.backend.name == "onnxruntime"
    assert callable(joblib_server.run) and callable(onnx_server.run)
