"""Train the demo credit-scoring model and write a versioned registry entry.

This is deliberately a *real* model, not a toy: a gradient-boosting classifier
on a generated tabular dataset with named, credit-flavored features and a
non-linear signal. The generator contains effects a linear model cannot
express (a U-shaped age risk, a utilisation cliff, an affordability ratio, a
short-tenure threshold and two interactions), so boosting beats a logistic
regression baseline. The baseline is trained on the same rows and its AUC is
written next to the model's, so that claim is checked on every training run
instead of asserted in a docstring.

The pipeline does the things production pipelines do:

* a proper train / calibration / validation split,
* probability calibration (Platt scaling on a held-out calibration set),
* a metrics report (ROC AUC, accuracy, Brier, log loss, precision/recall/F1)
  plus a logistic-regression baseline AUC on the same split,
* reference feature distributions for drift monitoring (decile bins),
* a SHA-256 of the serialized artifact for integrity checks.

Everything lands in ``models/<name>_<version>/``::

    model.joblib     the calibrated estimator
    metadata.json    features, dtypes, metrics, reference dists, sha256, ...
    metrics.json     the full metrics report

Run:  python -m src.train_demo                     # credit_v1
      python -m src.train_demo --version v2 --seed 7 --n-estimators 300
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ``trained_at`` is a fixed placeholder on purpose: this repo ships reproducible
# artifacts, not wall-clock-stamped ones. Pass ``--trained-at now`` (or replace
# this in a real pipeline) to record the actual training time.
PLACEHOLDER_TRAINED_AT = "2026-01-15T12:00:00Z"

# (name, dtype) in the exact order the model consumes them.
FEATURE_SPEC: List[Tuple[str, str]] = [
    ("age", "float64"),
    ("annual_income", "float64"),
    ("debt_to_income", "float64"),
    ("credit_utilization", "float64"),
    ("num_open_accounts", "int64"),
    ("num_delinquencies_2y", "int64"),
    ("credit_history_length", "float64"),
    ("num_recent_inquiries", "int64"),
    ("loan_amount", "float64"),
    ("months_employed", "int64"),
]

TARGET = "default"
POSITIVE_CLASS = 1
PSI_BINS = 10

# Default hyperparameters of the shipped model.
DEFAULT_ROWS = 8000
DEFAULT_SEED = 42
DEFAULT_N_ESTIMATORS = 200
DEFAULT_LEARNING_RATE = 0.05
DEFAULT_MAX_DEPTH = 3


def generate_features(n_rows: int, seed: int) -> Tuple[Dict[str, np.ndarray], np.random.Generator]:
    """Draw the raw applicant features (no target).

    Kept separate from the target so ``simulate.py`` can produce live traffic
    from exactly the same distribution the model was trained on. Returns the
    feature dict and the generator (so callers can keep drawing from the same
    stream, which keeps the target reproducible).
    """
    rng = np.random.default_rng(seed)

    age = rng.normal(42.0, 13.0, n_rows).clip(18.0, 95.0)
    annual_income = np.exp(rng.normal(np.log(52_000.0), 0.5, n_rows)).clip(8_000.0, 500_000.0)
    debt_to_income = (rng.beta(2.0, 5.0, n_rows) * 0.9).clip(0.0, 0.95)
    credit_utilization = rng.beta(2.0, 3.0, n_rows).clip(0.0, 1.0)
    num_open_accounts = rng.poisson(6.0, n_rows).clip(0, 40)
    num_delinquencies_2y = rng.poisson(0.4, n_rows).clip(0, 15)
    # Credit history cannot exceed adult years; scale by a random fraction.
    credit_history_length = ((age - 18.0) * rng.uniform(0.3, 1.0, n_rows)).clip(0.0, 77.0)
    num_recent_inquiries = rng.poisson(1.2, n_rows).clip(0, 20)
    loan_amount = np.exp(rng.normal(np.log(12_000.0), 0.6, n_rows)).clip(500.0, 200_000.0)
    months_employed = rng.poisson(60.0, n_rows).clip(0, 480)

    features: Dict[str, np.ndarray] = {
        "age": age,
        "annual_income": annual_income,
        "debt_to_income": debt_to_income,
        "credit_utilization": credit_utilization,
        "num_open_accounts": num_open_accounts.astype(np.int64),
        "num_delinquencies_2y": num_delinquencies_2y.astype(np.int64),
        "credit_history_length": credit_history_length,
        "num_recent_inquiries": num_recent_inquiries.astype(np.int64),
        "loan_amount": loan_amount,
        "months_employed": months_employed.astype(np.int64),
    }
    return features, rng


def default_log_odds(features: Dict[str, np.ndarray]) -> np.ndarray:
    """Latent log-odds of default (before noise). Signs match credit intuition."""
    age = features["age"]
    annual_income = features["annual_income"]
    debt_to_income = features["debt_to_income"]
    credit_utilization = features["credit_utilization"]
    num_delinquencies_2y = features["num_delinquencies_2y"]
    num_recent_inquiries = features["num_recent_inquiries"]
    months_employed = features["months_employed"]
    loan_amount = features["loan_amount"]
    credit_history_length = features["credit_history_length"]

    z = (
        -2.2
        + 3.0 * debt_to_income
        + 1.8 * credit_utilization
        + 0.35 * num_delinquencies_2y
        + 0.15 * num_recent_inquiries
        - 0.9 * np.log(annual_income / 50_000.0)
        - 0.02 * (months_employed / 12.0)
        - 0.03 * (age - 40.0) / 10.0
        + 0.000004 * loan_amount
        - 0.05 * credit_history_length
    )
    # Non-linear terms a linear model cannot capture but gradient boosting can:
    # an interaction, a joint threshold, a U-shaped age effect, a utilisation
    # cliff, an affordability ratio (loan vs income) and a short-tenure step.
    z = z + 2.5 * (credit_utilization * debt_to_income)
    z = z + np.where((num_delinquencies_2y >= 2) & (credit_utilization > 0.6), 1.2, 0.0)
    z = z + 1.2 * ((age - 45.0) / 15.0) ** 2 - 1.6
    z = z + np.where(credit_utilization > 0.75, 1.5, 0.0)
    z = z + 1.5 * np.clip(np.log(4.0 * loan_amount / annual_income), 0.0, None)
    z = z + np.where(months_employed < 24, 0.8, 0.0)
    return z


def generate_dataset(n_rows: int, seed: int) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Generated credit dataset with a non-linear default signal.

    Returns a dict of feature arrays (ints kept as ints) and the 0/1 target.
    """
    features, rng = generate_features(n_rows, seed)
    z = default_log_odds(features) + rng.normal(0.0, 0.5, n_rows)
    prob_default = 1.0 / (1.0 + np.exp(-z))
    y = (rng.uniform(0.0, 1.0, n_rows) < prob_default).astype(int)
    return features, y


def features_to_matrix(features: Dict[str, np.ndarray]) -> np.ndarray:
    """Stack the feature dict into a 2D matrix in FEATURE_SPEC order."""
    columns = [np.asarray(features[name], dtype=float) for name, _ in FEATURE_SPEC]
    return np.column_stack(columns)


def reference_distribution(values: np.ndarray, bins: int = PSI_BINS) -> Dict[str, List[float]]:
    """Decile bin edges and reference proportions for PSI drift monitoring."""
    values = np.asarray(values, dtype=float)
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(values, quantiles))
    if edges.size < 2:
        # Degenerate (constant) feature: build a trivial two-edge histogram.
        edges = np.array([values.min() - 1e-9, values.max() + 1e-9])
    counts, edges = np.histogram(values, bins=edges)
    total = counts.sum()
    freqs = (counts / total) if total else np.zeros(counts.shape[0])
    return {"bin_edges": edges.tolist(), "ref_freqs": freqs.tolist()}


def build_metadata(
    name: str,
    version: str,
    X_train: np.ndarray,
    metrics: Dict[str, float],
    training_rows: int,
    seed: int,
    sklearn_version: str,
    hyperparameters: Optional[Dict[str, Any]] = None,
    trained_at: str = PLACEHOLDER_TRAINED_AT,
) -> Dict[str, Any]:
    """Assemble the metadata document (sha256 filled in after the artifact is written)."""
    features: List[Dict[str, Any]] = []
    reference: Dict[str, Any] = {}
    for idx, (fname, dtype) in enumerate(FEATURE_SPEC):
        column = X_train[:, idx]
        features.append(
            {
                "name": fname,
                "dtype": dtype,
                "min": float(np.min(column)),
                "max": float(np.max(column)),
                "mean": float(np.mean(column)),
                "std": float(np.std(column)),
            }
        )
        reference[fname] = reference_distribution(column)

    return {
        "name": name,
        "version": version,
        "task": "binary_classification",
        "target": TARGET,
        "positive_class": POSITIVE_CLASS,
        "classes": [0, 1],
        "features": features,
        "reference_distributions": reference,
        "metrics": metrics,
        "sha256": None,  # filled after model.joblib is written
        "trained_at": trained_at,
        "sklearn_version": sklearn_version,
        "python_version": platform.python_version(),
        "training_rows": int(training_rows),
        "seed": int(seed),
        "psi_bins": PSI_BINS,
        "hyperparameters": dict(hyperparameters or {}),
    }


def calibrate_prefit(base: Any, X_calib: np.ndarray, y_calib: np.ndarray, method: str = "sigmoid") -> Any:
    """Calibrate an already-fitted classifier on a held-out calibration set.

    scikit-learn 1.6 deprecated ``CalibratedClassifierCV(cv="prefit")`` and 1.8
    removed it; the replacement is wrapping the fitted model in
    ``sklearn.frozen.FrozenEstimator``. That wrapper is a problem downstream:
    skl2onnx has no converter for it, and a pickle containing it cannot be
    loaded by older scikit-learn. So after fitting we unwrap it, leaving the
    exact object layout ``cv="prefit"`` used to produce (one calibrated pair
    whose ``estimator`` is the plain fitted model). The frozen model is never
    refitted, so unwrapping changes no probability.

    Falls back to ``cv="prefit"`` on scikit-learn versions without
    ``FrozenEstimator``.
    """
    from sklearn.calibration import CalibratedClassifierCV

    try:
        from sklearn.frozen import FrozenEstimator
    except ImportError:  # scikit-learn < 1.6
        model = CalibratedClassifierCV(base, method=method, cv="prefit")
        model.fit(X_calib, y_calib)
        return model

    model = CalibratedClassifierCV(FrozenEstimator(base), method=method)
    model.fit(X_calib, y_calib)
    for calibrated in model.calibrated_classifiers_:
        if isinstance(calibrated.estimator, FrozenEstimator):
            calibrated.estimator = calibrated.estimator.estimator
    if isinstance(model.estimator, FrozenEstimator):
        model.estimator = model.estimator.estimator
    return model


def _log(quiet: bool, message: str) -> None:
    if not quiet:
        print(message)


def train_model(
    out: str | Path = "models",
    name: str = "credit",
    version: str = "v1",
    rows: int = DEFAULT_ROWS,
    seed: int = DEFAULT_SEED,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    max_depth: int = DEFAULT_MAX_DEPTH,
    trained_at: str = PLACEHOLDER_TRAINED_AT,
    quiet: bool = False,
) -> Path:
    """Train, calibrate, evaluate and register one model version.

    Returns the registry directory that was written (``<out>/<name>_<version>``).
    """
    # Imports are local so the rest of the repo does not require sklearn just to
    # start the ONNX server or run the PSI tests.
    import joblib
    import sklearn
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        brier_score_loss,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from src.registry import compute_sha256, parse_version

    parse_version(version)  # fail before training on a malformed version tag

    _log(quiet, f"Generating {rows} rows (seed={seed}) ...")
    features, y = generate_dataset(rows, seed)
    X = features_to_matrix(features)
    _log(quiet, f"  default rate: {y.mean():.3f}")

    # train (fit) / calibration / validation split.
    X_fit_all, X_val, y_fit_all, y_val = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    X_fit, X_calib, y_fit, y_calib = train_test_split(
        X_fit_all, y_fit_all, test_size=0.25, random_state=seed, stratify=y_fit_all
    )
    _log(quiet, f"  fit={len(y_fit)}  calib={len(y_calib)}  val={len(y_val)}")

    hyperparameters = {
        "n_estimators": int(n_estimators),
        "learning_rate": float(learning_rate),
        "max_depth": int(max_depth),
        "subsample": 0.9,
        "calibration": "sigmoid (Platt) on a held-out calibration split",
    }
    _log(quiet, "Fitting GradientBoostingClassifier ...")
    base = GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=0.9,
        random_state=seed,
    )
    base.fit(X_fit, y_fit)

    _log(quiet, "Calibrating probabilities (Platt scaling on the calibration split) ...")
    model = calibrate_prefit(base, X_calib, y_calib, method="sigmoid")

    # Linear baseline on the same fit rows: the reason to ship a boosted model
    # at all. If this ever wins, the complexity is not paying for itself.
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    baseline.fit(X_fit, y_fit)
    baseline_auc = float(roc_auc_score(y_val, baseline.predict_proba(X_val)[:, 1]))

    # Evaluate the calibrated model on the held-out validation set.
    proba_val = model.predict_proba(X_val)[:, POSITIVE_CLASS]
    pred_val = (proba_val >= 0.5).astype(int)
    metrics: Dict[str, Any] = {
        "roc_auc": float(roc_auc_score(y_val, proba_val)),
        "accuracy": float(accuracy_score(y_val, pred_val)),
        "brier_score": float(brier_score_loss(y_val, proba_val)),
        "log_loss": float(log_loss(y_val, proba_val)),
        "precision": float(precision_score(y_val, pred_val, zero_division=0)),
        "recall": float(recall_score(y_val, pred_val, zero_division=0)),
        "f1": float(f1_score(y_val, pred_val, zero_division=0)),
        "val_rows": int(len(y_val)),
        "val_positive_rate": float(y_val.mean()),
        "baseline_logreg_roc_auc": baseline_auc,
    }
    metrics["roc_auc_lift_vs_baseline"] = metrics["roc_auc"] - baseline_auc
    _log(quiet, "Validation metrics:")
    for key in ("roc_auc", "accuracy", "brier_score", "log_loss", "precision", "recall", "f1"):
        _log(quiet, f"  {key:<12} {metrics[key]:.4f}")
    _log(
        quiet,
        f"  baseline     logistic regression roc_auc {baseline_auc:.4f} "
        f"(boosting lift {metrics['roc_auc_lift_vs_baseline']:+.4f})",
    )

    # Write artifact and metadata.
    out_dir = Path(out) / f"{name}_{version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.joblib"
    joblib.dump(model, model_path)
    # A model.onnx left over from an earlier training run would no longer match
    # this estimator; remove it (and its report) so nobody serves it by accident.
    for stale in (
        out_dir / "model.onnx",
        out_dir / "onnx_export.json",
        out_dir / "model.onnx.rejected",
        out_dir / "model.onnx.candidate",
    ):
        if stale.exists():
            stale.unlink()
            _log(quiet, f"Removed stale {stale} (re-run onnx_export)")

    metadata = build_metadata(
        name=name,
        version=version,
        X_train=X_fit_all,
        metrics=metrics,
        training_rows=len(y_fit_all),
        seed=seed,
        sklearn_version=sklearn.__version__,
        hyperparameters=hyperparameters,
        trained_at=trained_at,
    )
    metadata["sha256"] = compute_sha256(model_path)

    with open(out_dir / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    _log(quiet, f"\nWrote {model_path}")
    _log(quiet, f"Wrote {out_dir / 'metadata.json'}  (sha256 {metadata['sha256'][:12]}...)")
    return out_dir


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train the demo credit model.")
    parser.add_argument("--out", default="models", help="registry root directory")
    parser.add_argument("--name", default="credit", help="model name")
    parser.add_argument("--version", default="v1", help="model version, e.g. v1")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="rows to generate")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    parser.add_argument("--n-estimators", type=int, default=DEFAULT_N_ESTIMATORS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH)
    parser.add_argument(
        "--trained-at",
        default=PLACEHOLDER_TRAINED_AT,
        help="timestamp to record; 'now' uses the current UTC time",
    )
    args = parser.parse_args(argv)

    trained_at = args.trained_at
    if trained_at == "now":
        from datetime import datetime, timezone

        trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        train_model(
            out=args.out,
            name=args.name,
            version=args.version,
            rows=args.rows,
            seed=args.seed,
            n_estimators=args.n_estimators,
            learning_rate=args.learning_rate,
            max_depth=args.max_depth,
            trained_at=trained_at,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("Next: python -m src.onnx_export   (then python -m src.serve_fastapi)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
