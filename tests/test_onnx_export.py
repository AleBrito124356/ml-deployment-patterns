"""ONNX export is a release gate: parity, exit codes, recorded hash."""

import json

import numpy as np
import pytest

from src.onnx_export import ParityError, export_onnx, main
from src.registry import IntegrityError, ModelRegistry, compute_sha256


def test_export_records_hash_and_parity_in_metadata(trained_registry):
    directory = trained_registry / "credit_v1"
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["onnx_sha256"] == compute_sha256(directory / "model.onnx")
    parity = metadata["onnx_parity"]
    assert parity["max_abs_diff"] < 1e-5
    assert parity["label_mismatches"] == 0
    report = json.loads((directory / "onnx_export.json").read_text(encoding="utf-8"))
    assert report["passed"] is True


def test_onnx_matches_sklearn_on_generated_traffic(trained_registry):
    from src.train_demo import features_to_matrix, generate_features

    registry = ModelRegistry(trained_registry)
    estimator, _ = registry.load_model("credit", "v1")
    session, _ = registry.load_onnx("credit", "v1")
    features, _ = generate_features(400, seed=5)
    X = features_to_matrix(features)
    onnx_proba = session.run(None, {session.get_inputs()[0].name: X.astype(np.float32)})[1]
    assert np.max(np.abs(onnx_proba - estimator.predict_proba(X))) < 1e-5


def test_tiny_tolerance_exits_1_and_keeps_the_good_artifact(registry_copy, capsys):
    directory = registry_copy / "credit_v1"
    before = compute_sha256(directory / "model.onnx")
    code = main(["--root", str(registry_copy), "--tolerance", "1e-15"])
    assert code == 1
    assert "parity failed" in capsys.readouterr().err
    assert compute_sha256(directory / "model.onnx") == before  # untouched
    assert (directory / "model.onnx.rejected").exists()
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["onnx_sha256"] == before
    # The previously verified artifact still loads.
    ModelRegistry(registry_copy).load_onnx("credit", "v1")


def test_export_onnx_raises_parity_error(registry_copy):
    with pytest.raises(ParityError) as excinfo:
        export_onnx(root=registry_copy, tolerance=0.0, quiet=True)
    assert excinfo.value.report["passed"] is False


def test_cli_success_exit_code(registry_copy):
    assert main(["--root", str(registry_copy), "--samples", "64"]) == 0


def test_tampered_onnx_fails_integrity(registry_copy):
    path = registry_copy / "credit_v1" / "model.onnx"
    blob = bytearray(path.read_bytes())
    blob[2000:2064] = b"\x00" * 64
    path.write_bytes(bytes(blob))
    with pytest.raises(IntegrityError):
        ModelRegistry(registry_copy).load_onnx("credit", "v1")


def test_cli_unknown_model_exit_code(registry_copy, capsys):
    assert main(["--root", str(registry_copy), "--model", "fraud"]) == 2
    assert "no versions registered" in capsys.readouterr().err
