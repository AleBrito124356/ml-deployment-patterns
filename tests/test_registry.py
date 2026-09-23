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


# --------------------------------------------------------------------------- #
# Integrity for both artifact kinds, skew warning
# --------------------------------------------------------------------------- #

from src.registry import ArtifactMissingError, ModelVersionSkewWarning, parse_version  # noqa: E402


def test_onnx_integrity_requires_a_recorded_hash(tmp_path):
    directory = _write_model(tmp_path, "credit", "v1", b"joblib-bytes")
    (directory / "model.onnx").write_bytes(b"graph-bytes")
    record = ModelRegistry(root=tmp_path).resolve("credit", "v1")
    with pytest.raises(IntegrityError, match="onnx_sha256"):
        record.verify_integrity("onnx")


def test_onnx_integrity_detects_a_swapped_graph(tmp_path):
    directory = _write_model(tmp_path, "credit", "v1", b"joblib-bytes")
    onnx_path = directory / "model.onnx"
    onnx_path.write_bytes(b"graph-bytes")
    meta_path = directory / "metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["onnx_sha256"] = compute_sha256(onnx_path)
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")

    record = ModelRegistry(root=tmp_path).resolve("credit", "v1")
    assert record.verify_integrity("onnx") == metadata["onnx_sha256"]
    onnx_path.write_bytes(b"other-graph")
    with pytest.raises(IntegrityError, match="mismatch"):
        record.verify_integrity("onnx")


def test_missing_onnx_is_a_distinct_error(tmp_path):
    _write_model(tmp_path, "credit", "v1", b"joblib-bytes")
    record = ModelRegistry(root=tmp_path).resolve("credit", "v1")
    with pytest.raises(ArtifactMissingError, match="onnx_export"):
        record.verify_integrity("onnx")


def test_sklearn_version_skew_warns(tmp_path):
    directory = _write_model(tmp_path, "credit", "v1", b"joblib-bytes")
    meta_path = directory / "metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["sklearn_version"] = "0.24.2"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    record = ModelRegistry(root=tmp_path).resolve("credit", "v1")
    with pytest.warns(ModelVersionSkewWarning, match="0.24.2"):
        assert record.check_runtime_skew() is not None


def test_no_skew_warning_on_matching_version(tmp_path, recwarn):
    import sklearn

    directory = _write_model(tmp_path, "credit", "v1", b"joblib-bytes")
    meta_path = directory / "metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["sklearn_version"] = sklearn.__version__
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    assert ModelRegistry(root=tmp_path).resolve("credit", "v1").check_runtime_skew() is None
    assert not [w for w in recwarn if issubclass(w.category, ModelVersionSkewWarning)]


def test_parse_version():
    assert parse_version("v12") == 12
    for bad in ("12", "latest", "v1.2", "production"):
        with pytest.raises(ValueError):
            parse_version(bad)
