"""Shadow (champion/challenger) scoring: invisible to clients, visible to operators."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.monitoring import find_samples, parse_exposition
from src.registry import ModelRegistry
from src.serving import ServingSettings, create_app, parse_shadow_models


def _client(root: Path, backend: str, log: Path, shadow: str) -> TestClient:
    settings = ServingSettings(model_root=str(root), request_log=str(log), shadow_models=shadow)
    return TestClient(create_app(backend, settings))


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_parse_shadow_models():
    rules = parse_shadow_models(" credit:production=>staging , fraud:v3=>v4 ")
    assert [str(r) for r in rules] == ["credit:production=>staging", "fraud:v3=>v4"]
    assert parse_shadow_models("") == []
    with pytest.raises(ValueError, match="expected"):
        parse_shadow_models("credit:production->staging")


@pytest.mark.parametrize("backend", ["sklearn", "onnx"])
def test_shadow_leaves_the_response_unchanged_and_records_both(two_version_copy, backend, payload, tmp_path):
    registry = ModelRegistry(two_version_copy)
    registry.promote("credit", "v1", "production")
    registry.promote("credit", "v2", "staging")

    plain = _client(two_version_copy, backend, tmp_path / "plain.jsonl", shadow="")
    shadowed = _client(two_version_copy, backend, tmp_path / "shadow.jsonl", shadow="credit:production=>staging")
    challenger_alone = plain.post("/predict/credit/v2", json=payload).json()

    payloads = [payload, {**payload, "credit_utilization": 0.95, "debt_to_income": 0.6}, {**payload, "age": 70}]
    for body in payloads:
        expected = plain.post("/predict/credit/production", json=body).json()
        got = shadowed.post("/predict/credit/production", json=body).json()
        expected.pop("latency_ms"), got.pop("latency_ms")
        assert got == expected  # the client never sees the challenger
        assert got["version"] == "v1"

    lines = _lines(tmp_path / "shadow.jsonl")
    assert [line["event"] for line in lines] == ["predict", "shadow"] * 3
    first_predict, first_shadow = lines[0], lines[1]
    assert first_shadow["request_id"] == first_predict["request_id"]
    assert first_shadow["input_hashes"] == [first_predict["input_hash"]]
    assert (first_shadow["champion_version"], first_shadow["challenger_version"]) == ("v1", "v2")
    assert first_shadow["champion_probability"] == [pytest.approx(first_predict["probability"])]
    assert first_shadow["challenger_probability"] == [pytest.approx(challenger_alone["probability"], abs=1e-6)]
    diff = abs(first_shadow["champion_probability"][0] - first_shadow["challenger_probability"][0])
    assert first_shadow["abs_prob_diff"] == [pytest.approx(diff)]

    samples = parse_exposition(shadowed.get("/metrics").text)
    labels = {"model": "credit", "champion": "v1", "challenger": "v2"}
    assert find_samples(samples, "ml_shadow_predictions_total", **labels)[0][1] == 3
    assert find_samples(samples, "ml_shadow_abs_prob_diff_count", **labels)[0][1] == 3
    disagreements = sum(0 if all(line["agree"]) else 1 for line in lines if line["event"] == "shadow")
    assert find_samples(samples, "ml_shadow_disagreements_total", **labels)[0][1] == disagreements
    assert find_samples(samples, "ml_prediction_latency_seconds_count", endpoint="shadow", version="v2")[0][1] == 3


def test_shadow_applies_to_batch_and_only_to_the_champion(two_version_copy, payload, tmp_path):
    registry = ModelRegistry(two_version_copy)
    registry.promote("credit", "v1", "production")
    registry.promote("credit", "v2", "staging")
    client = _client(two_version_copy, "sklearn", tmp_path / "log.jsonl", shadow="credit:production=>staging")

    client.post("/predict/credit/v1/batch", json={"instances": [payload] * 4})  # v1 is the champion
    client.post("/predict/credit/v2", json=payload)  # the challenger itself: not shadowed
    events = [line["event"] for line in _lines(tmp_path / "log.jsonl")]
    assert events == ["batch", "shadow", "predict"]
    samples = parse_exposition(client.get("/metrics").text)
    assert find_samples(samples, "ml_shadow_predictions_total", champion="v1", challenger="v2")[0][1] == 4


def test_broken_challenger_never_affects_clients(two_version_copy, payload, tmp_path):
    registry = ModelRegistry(two_version_copy)
    registry.promote("credit", "v1", "production")
    registry.promote("credit", "v2", "staging")
    (two_version_copy / "credit_v2" / "model.joblib").write_bytes(b"corrupted")
    client = _client(two_version_copy, "sklearn", tmp_path / "log.jsonl", shadow="credit:production=>staging")

    response = client.post("/predict/credit/production", json=payload)
    assert response.status_code == 200 and response.json()["version"] == "v1"
    samples = parse_exposition(client.get("/metrics").text)
    assert find_samples(samples, "ml_shadow_errors_total", reason="IntegrityError")[0][1] == 1
    assert [line["event"] for line in _lines(tmp_path / "log.jsonl")] == ["predict"]


def test_unresolvable_challenger_is_counted(two_version_copy, payload, tmp_path):
    ModelRegistry(two_version_copy).promote("credit", "v1", "production")
    client = _client(two_version_copy, "sklearn", tmp_path / "log.jsonl", shadow="credit:production=>canary")
    assert client.post("/predict/credit/production", json=payload).status_code == 200
    samples = parse_exposition(client.get("/metrics").text)
    assert find_samples(samples, "ml_shadow_errors_total", challenger="canary", reason="unresolvable")[0][1] == 1


def test_invalid_shadow_spec_fails_at_startup(two_version_copy):
    with pytest.raises(ValueError):
        create_app("sklearn", ServingSettings(model_root=str(two_version_copy), shadow_models="nonsense"))
