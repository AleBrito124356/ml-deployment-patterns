"""Train the demo credit-scoring model and write a versioned registry entry.

This is deliberately a *real* model, not a toy: a gradient-boosting classifier
on a hand-generated tabular dataset with named, credit-flavored features and a
non-linear signal (so boosting beats a linear baseline). The pipeline does the
things production pipelines do:

* a proper train / calibration / validation split,
* probability calibration (Platt scaling via CalibratedClassifierCV),
* a metrics report (ROC AUC, accuracy, Brier, log loss, precision/recall/F1),
* reference feature distributions for drift monitoring (decile bins),
* a SHA-256 of the serialized artifact for integrity checks.

Everything lands in ``models/<name>_<version>/``::

    model.joblib     the calibrated estimator
    metadata.json    features, dtypes, metrics, reference dists, sha256, ...
    metrics.json     the full metrics report

Run:  python -m src.train_demo
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# ``trained_at`` is a fixed placeholder on purpose: this repo ships reproducible
# artifacts, not wall-clock-stamped ones. Replace with a real timestamp in a
# real pipeline (e.g. datetime.now(timezone.utc).isoformat()).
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


def generate_dataset(n_rows: int, seed: int) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Hand-rolled credit dataset with a non-linear default signal.

    Returns a dict of feature arrays (ints kept as ints) and the 0/1 target.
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

    # Latent log-odds of default. Signs match credit intuition.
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
    # Non-linear terms: an interaction and a threshold effect that a linear
    # model cannot capture but gradient boosting can.
    z = z + 2.5 * (credit_utilization * debt_to_income)
    z = z + np.where((num_delinquencies_2y >= 2) & (credit_utilization > 0.6), 1.2, 0.0)
    z = z + rng.normal(0.0, 0.5, n_rows)

    prob_default = 1.0 / (1.0 + np.exp(-z))
    y = (rng.uniform(0.0, 1.0, n_rows) < prob_default).astype(int)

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
        "trained_at": PLACEHOLDER_TRAINED_AT,
        "sklearn_version": sklearn_version,
        "python_version": platform.python_version(),
        "training_rows": int(training_rows),
        "seed": int(seed),
        "psi_bins": PSI_BINS,
    }


def main() -> None:
    # Imports are local so the rest of the repo does not require sklearn just to
    # start the FastAPI server or run the PSI tests.
    import sklearn
    import joblib
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import GradientBoostingClassifier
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

    from src.registry import compute_sha256

    parser = argparse.ArgumentParser(description="Train the demo credit model.")
    parser.add_argument("--out", default="models", help="registry root directory")
    parser.add_argument("--name", default="credit", help="model name")
    parser.add_argument("--version", default="v1", help="model version, e.g. v1")
    parser.add_argument("--rows", type=int, default=8000, help="rows to generate")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()

    print(f"Generating {args.rows} rows (seed={args.seed}) ...")
    features, y = generate_dataset(args.rows, args.seed)
    X = features_to_matrix(features)
    print(f"  default rate: {y.mean():.3f}")

    # train (fit) / calibration / validation split.
    X_fit_all, X_val, y_fit_all, y_val = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=y
    )
    X_fit, X_calib, y_fit, y_calib = train_test_split(
        X_fit_all, y_fit_all, test_size=0.25, random_state=args.seed, stratify=y_fit_all
    )
    print(f"  fit={len(y_fit)}  calib={len(y_calib)}  val={len(y_val)}")

    print("Fitting GradientBoostingClassifier ...")
    base = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        random_state=args.seed,
    )
    base.fit(X_fit, y_fit)

    print("Calibrating probabilities (Platt scaling, cv=prefit) ...")
    model = CalibratedClassifierCV(base, method="sigmoid", cv="prefit")
    model.fit(X_calib, y_calib)

    # Evaluate the calibrated model on the held-out validation set.
    proba_val = model.predict_proba(X_val)[:, POSITIVE_CLASS]
    pred_val = (proba_val >= 0.5).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_val, proba_val)),
        "accuracy": float(accuracy_score(y_val, pred_val)),
        "brier_score": float(brier_score_loss(y_val, proba_val)),
        "log_loss": float(log_loss(y_val, proba_val)),
        "precision": float(precision_score(y_val, pred_val, zero_division=0)),
        "recall": float(recall_score(y_val, pred_val, zero_division=0)),
        "f1": float(f1_score(y_val, pred_val, zero_division=0)),
        "val_rows": int(len(y_val)),
        "val_positive_rate": float(y_val.mean()),
    }
    print("Validation metrics:")
    for key in ("roc_auc", "accuracy", "brier_score", "log_loss", "precision", "recall", "f1"):
        print(f"  {key:<12} {metrics[key]:.4f}")

    # Write artifact and metadata.
    out_dir = Path(args.out) / f"{args.name}_{args.version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.joblib"
    joblib.dump(model, model_path)

    metadata = build_metadata(
        name=args.name,
        version=args.version,
        X_train=X_fit_all,
        metrics=metrics,
        training_rows=len(y_fit_all),
        seed=args.seed,
        sklearn_version=sklearn.__version__,
    )
    metadata["sha256"] = compute_sha256(model_path)

    with open(out_dir / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print(f"\nWrote {model_path}")
    print(f"Wrote {out_dir / 'metadata.json'}  (sha256 {metadata['sha256'][:12]}...)")
    print("Next: python -m src.serve_fastapi   (or: python -m src.onnx_export)")


if __name__ == "__main__":
    main()
