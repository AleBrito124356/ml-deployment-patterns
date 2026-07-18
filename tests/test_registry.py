"""Registry discovery, version resolution and integrity checks."""

import json
from pathlib import Path

import pytest

from src.registry import (
    IntegrityError,
    ModelNotFoundError,
    ModelRegistry,
    compute_sha256,
)


def _write_model(root: Path, name: str, version: str, body: bytes, sha_override: str | None = None):
    directory = root / f"{name}_{version}"
    directory.mkdir(parents=True)
    model_path = directory / "model.joblib"
    model_path.write_bytes(body)
    sha = sha_override if sha_override is not None else compute_sha256(model_path)
    metadata = {
        "name": name,
        "version": version,
        "positive_class": 1,
        "classes": [0, 1],
        "features": [
            {"name": "age", "dtype": "float64", "min": 18.0, "max": 95.0, "mean": 42.0, "std": 13.0}
        ],
        "metrics": {"roc_auc": 0.8},
        "sha256": sha,
        "trained_at": "2026-01-15T12:00:00Z",
    }
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return directory


def test_discovers_versions_and_resolves_latest(tmp_path):
    _write_model(tmp_path, "credit", "v1", b"model-one")
    _write_model(tmp_path, "credit", "v2", b"model-two")

    registry = ModelRegistry(root=tmp_path)
    assert registry.names() == ["credit"]
    assert registry.versions("credit") == ["v1", "v2"]
    assert registry.latest_version("credit") == "v2"
    assert registry.resolve("credit", "latest").version == "v2"
    assert registry.resolve("credit", "v1").version == "v1"


def test_list_models_marks_latest(tmp_path):
    _write_model(tmp_path, "credit", "v1", b"a")
    _write_model(tmp_path, "credit", "v2", b"b")
    registry = ModelRegistry(root=tmp_path)
    listing = {(m["version"], m["latest"]) for m in registry.list_models()}
    assert ("v1", False) in listing
    assert ("v2", True) in listing


def test_ignores_non_conforming_directories(tmp_path):
    (tmp_path / "not_a_model").mkdir()
    (tmp_path / "credit_vX").mkdir()  # bad version token
    _write_model(tmp_path, "credit", "v1", b"a")
    registry = ModelRegistry(root=tmp_path)
    assert registry.versions("credit") == ["v1"]


def test_missing_model_raises(tmp_path):
    _write_model(tmp_path, "credit", "v1", b"a")
    registry = ModelRegistry(root=tmp_path)
    with pytest.raises(ModelNotFoundError):
        registry.resolve("fraud", "latest")
    with pytest.raises(ModelNotFoundError):
        registry.resolve("credit", "v9")


def test_integrity_passes_when_hash_matches(tmp_path):
    _write_model(tmp_path, "credit", "v1", b"consistent-bytes")
    registry = ModelRegistry(root=tmp_path)
    record = registry.resolve("credit", "v1")
    record.verify_integrity()  # should not raise


def test_integrity_fails_on_tampered_artifact(tmp_path):
    _write_model(tmp_path, "credit", "v1", b"original-bytes")
    registry = ModelRegistry(root=tmp_path)
    record = registry.resolve("credit", "v1")
    # Tamper with the artifact after the hash was recorded.
    record.joblib_path.write_bytes(b"tampered-bytes")
    with pytest.raises(IntegrityError):
        record.verify_integrity()


def test_integrity_fails_when_artifact_missing(tmp_path):
    _write_model(tmp_path, "credit", "v1", b"bytes")
    registry = ModelRegistry(root=tmp_path)
    record = registry.resolve("credit", "v1")
    record.joblib_path.unlink()
    with pytest.raises(IntegrityError):
        record.verify_integrity()


def test_reload_picks_up_new_version(tmp_path):
    _write_model(tmp_path, "credit", "v1", b"a")
    registry = ModelRegistry(root=tmp_path)
    assert registry.versions("credit") == ["v1"]
    _write_model(tmp_path, "credit", "v2", b"b")
    count = registry.reload()
    assert count == 2
    assert registry.latest_version("credit") == "v2"
