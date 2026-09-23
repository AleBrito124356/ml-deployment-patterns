"""Training pipeline on the scikit-learn that requirements.txt installs today."""

import json

import joblib
import numpy as np
import pytest

from src.registry import ModelRegistry, compute_sha256
from src.train_demo import (
    calibrate_prefit,
    features_to_matrix,
    generate_dataset,
    generate_features,
    main,
    train_model,
)


def test_train_writes_a_complete_registry_entry(trained_registry):
    directory = trained_registry / "credit_v1"
    for name in ("model.joblib", "metadata.json", "metrics.json"):
        assert (directory / name).is_file(), name
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["sha256"] == compute_sha256(directory / "model.joblib")
    assert [f["name"] for f in metadata["features"]][:2] == ["age", "annual_income"]
    assert set(metadata["reference_distributions"]) == {f["name"] for f in metadata["features"]}
    assert metadata["hyperparameters"]["n_estimators"] == 200


def test_boosting_beats_the_linear_baseline_on_the_shipped_config(trained_registry):
    """The module docstring claims boosting beats a linear baseline: check it."""
    metrics = json.loads((trained_registry / "credit_v1" / "metrics.json").read_text(encoding="utf-8"))
    assert "baseline_logreg_roc_auc" in metrics
    assert metrics["roc_auc"] > metrics["baseline_logreg_roc_auc"] + 0.02
    assert metrics["roc_auc_lift_vs_baseline"] == pytest.approx(
        metrics["roc_auc"] - metrics["baseline_logreg_roc_auc"]
    )
    assert metrics["roc_auc"] > 0.8  # what the README reports


def test_pickled_model_contains_no_frozen_wrapper(trained_registry):
    """skl2onnx cannot convert FrozenEstimator, so it must be unwrapped."""
    model = joblib.load(trained_registry / "credit_v1" / "model.joblib")
    assert type(model.estimator).__name__ == "GradientBoostingClassifier"
    for calibrated in model.calibrated_classifiers_:
        assert type(calibrated.estimator).__name__ == "GradientBoostingClassifier"


def test_calibrate_prefit_unwrapping_changes_no_probability():
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.frozen import FrozenEstimator

    features, y = generate_dataset(1500, seed=3)
    X = features_to_matrix(features)
    base = GradientBoostingClassifier(n_estimators=20, random_state=0).fit(X[:1000], y[:1000])
    ours = calibrate_prefit(base, X[1000:1300], y[1000:1300])
    reference = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid").fit(X[1000:1300], y[1000:1300])
    np.testing.assert_array_equal(ours.predict_proba(X[1300:]), reference.predict_proba(X[1300:]))
    # The base model was not refitted by calibration.
    np.testing.assert_array_equal(
        ours.calibrated_classifiers_[0].estimator.predict_proba(X[1300:]), base.predict_proba(X[1300:])
    )


def test_generator_is_deterministic_and_features_match_dataset():
    a, ya = generate_dataset(500, seed=11)
    b, yb = generate_dataset(500, seed=11)
    feats, _ = generate_features(500, seed=11)
    np.testing.assert_array_equal(ya, yb)
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])
        np.testing.assert_array_equal(a[name], feats[name])
    assert 0.2 < ya.mean() < 0.45


def test_retraining_removes_a_stale_onnx(tmp_path):
    train_model(out=tmp_path, version="v1", rows=1200, n_estimators=10, quiet=True)
    stale = tmp_path / "credit_v1" / "model.onnx"
    stale.write_bytes(b"old graph")
    train_model(out=tmp_path, version="v1", rows=1200, n_estimators=10, quiet=True)
    assert not stale.exists()


def test_cli_rejects_a_malformed_version(tmp_path, capsys):
    assert main(["--out", str(tmp_path), "--version", "latest", "--rows", "500"]) == 2
    assert "invalid version" in capsys.readouterr().err
    assert ModelRegistry(tmp_path).names() == []
