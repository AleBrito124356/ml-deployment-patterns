"""Convert a registered scikit-learn model to ONNX and gate it on parity.

Why ONNX: a self-contained graph that runs on onnxruntime with no sklearn /
Python object graph to unpickle, smaller and faster cold starts, and the same
artifact runs in C++, C#, Java or the browser. The catch is that the converted
graph must produce the *same* numbers as the original, so the export is a
release gate, not a best-effort conversion:

1. the graph is written to a candidate file next to the model,
2. the candidate and the verified joblib estimator score the same random
   sample; the maximum absolute probability difference is printed,
3. only if it is below ``--tolerance`` does the candidate become
   ``model.onnx`` and its SHA-256 get recorded in ``metadata.json``
   (``onnx_sha256``), which is what ``serve_onnx`` verifies on load,
4. otherwise the candidate is kept as ``model.onnx.rejected`` for inspection,
   any previously exported ``model.onnx`` is left untouched, and the process
   exits with status 1 so a release script can stop.

Run:  python -m src.onnx_export --model credit --version v1 [--tolerance 1e-4]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from src.registry import ModelRegistry, RegistryError, compute_sha256
from src.schema_utils import feature_names

DEFAULT_TOLERANCE = 1e-4


class ParityError(RuntimeError):
    """The ONNX graph does not reproduce the sklearn probabilities."""

    def __init__(self, message: str, report: Dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


def _sample_from_metadata(metadata: Dict[str, Any], n: int, seed: int) -> np.ndarray:
    """Uniform random rows within each feature's recorded [min, max] range."""
    rng = np.random.default_rng(seed)
    columns = []
    for feature in metadata["features"]:
        low, high = float(feature["min"]), float(feature["max"])
        if high <= low:
            high = low + 1.0
        column = rng.uniform(low, high, n)
        if str(feature.get("dtype", "")).startswith("int"):
            column = np.round(column)
        columns.append(column)
    return np.column_stack(columns)


def write_json_atomic(path: Path, document: Dict[str, Any]) -> None:
    """Write JSON via a temp file + rename so readers never see half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(document, fh, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def export_onnx(
    root: str | Path = "models",
    model: str = "credit",
    version: str = "latest",
    samples: int = 512,
    seed: int = 7,
    tolerance: float = DEFAULT_TOLERANCE,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Convert, verify parity, and (only on success) publish ``model.onnx``.

    Returns the parity report. Raises ``ParityError`` when the maximum
    absolute probability difference is not below ``tolerance``.
    """
    # Local imports so the base server does not require skl2onnx / onnxruntime.
    import onnxruntime as ort
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    def log(message: str) -> None:
        if not quiet:
            print(message)

    registry = ModelRegistry(root=root)
    estimator, record = registry.load_model(model, version)  # verifies model.joblib
    metadata = record.metadata
    n_features = len(feature_names(metadata))

    log(f"Converting {record.name}_{record.version} ({n_features} features) to ONNX ...")
    initial_types = [("input", FloatTensorType([None, n_features]))]
    onnx_model = convert_sklearn(
        estimator,
        initial_types=initial_types,
        # zipmap=False makes 'probabilities' a plain float tensor instead of a
        # list-of-dicts, which is what we want for array-based serving.
        options={id(estimator): {"zipmap": False}},
    )

    onnx_path = record.onnx_path
    candidate = onnx_path.with_name("model.onnx.candidate")
    candidate.write_bytes(onnx_model.SerializeToString())

    # Parity check: same inputs through both backends.
    sample = _sample_from_metadata(metadata, samples, seed)
    sklearn_proba = estimator.predict_proba(sample.astype(np.float64))
    session = ort.InferenceSession(str(candidate), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    onnx_outputs = session.run(None, {input_name: sample.astype(np.float32)})
    del session  # release the file handle before renaming (Windows)
    # Output order from skl2onnx classifiers: [label, probabilities].
    onnx_proba = np.asarray(onnx_outputs[1])
    onnx_labels = np.asarray(onnx_outputs[0]).reshape(-1)
    sklearn_labels = np.asarray(estimator.classes_)[np.argmax(sklearn_proba, axis=1)]

    abs_diff = np.abs(onnx_proba - sklearn_proba)
    max_abs_diff = float(np.max(abs_diff))
    mean_abs_diff = float(np.mean(abs_diff))
    label_mismatches = int(np.sum(onnx_labels != sklearn_labels))
    passed = bool(max_abs_diff < tolerance)

    log(f"Parity over {samples} samples:")
    log(f"  max abs prob diff : {max_abs_diff:.3e}")
    log(f"  mean abs prob diff: {mean_abs_diff:.3e}")
    log(f"  label mismatches  : {label_mismatches}")
    log(f"  tolerance         : {tolerance:.1e}")
    log(f"  verdict           : {'OK' if passed else 'FAIL - diff above tolerance'}")

    report: Dict[str, Any] = {
        "model": record.name,
        "version": record.version,
        "n_features": n_features,
        "samples": samples,
        "seed": seed,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "label_mismatches": label_mismatches,
        "tolerance": tolerance,
        "passed": passed,
        "onnx_path": str(onnx_path),
    }

    if not passed:
        rejected = onnx_path.with_name("model.onnx.rejected")
        os.replace(candidate, rejected)
        report["rejected_path"] = str(rejected)
        write_json_atomic(Path(record.directory) / "onnx_export.json", report)
        raise ParityError(
            f"ONNX parity failed for {record.name}_{record.version}: max abs diff "
            f"{max_abs_diff:.3e} >= tolerance {tolerance:.1e}. Candidate kept at "
            f"{rejected}; model.onnx was not changed.",
            report,
        )

    os.replace(candidate, onnx_path)
    onnx_sha = compute_sha256(onnx_path)
    report["onnx_sha256"] = onnx_sha
    log(f"Wrote {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KiB, sha256 {onnx_sha[:12]}...)")

    # Record the hash + parity stats in metadata so serve_onnx can verify the
    # artifact exactly the way serve_fastapi verifies model.joblib.
    meta_path = Path(record.directory) / "metadata.json"
    with open(meta_path, encoding="utf-8") as fh:
        on_disk = json.load(fh)
    on_disk["onnx_sha256"] = onnx_sha
    on_disk["onnx_parity"] = {
        "samples": samples,
        "seed": seed,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "label_mismatches": label_mismatches,
        "tolerance": tolerance,
    }
    write_json_atomic(meta_path, on_disk)
    write_json_atomic(Path(record.directory) / "onnx_export.json", report)
    log(f"Recorded onnx_sha256 + parity stats in {meta_path}")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export a registered model to ONNX (parity-gated).")
    parser.add_argument("--root", default="models", help="registry root directory")
    parser.add_argument("--model", default="credit", help="model name")
    parser.add_argument("--version", default="latest", help="model version or 'latest'")
    parser.add_argument("--samples", type=int, default=512, help="verification sample size")
    parser.add_argument("--seed", type=int, default=7, help="verification seed")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help="maximum allowed absolute probability difference (default 1e-4)",
    )
    args = parser.parse_args(argv)

    try:
        export_onnx(
            root=args.root,
            model=args.model,
            version=args.version,
            samples=args.samples,
            seed=args.seed,
            tolerance=args.tolerance,
        )
    except ParityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except RegistryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("Next: python -m src.serve_onnx")
    return 0


if __name__ == "__main__":
    sys.exit(main())
