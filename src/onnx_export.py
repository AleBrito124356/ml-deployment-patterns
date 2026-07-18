"""Convert a registered scikit-learn model to ONNX and verify parity.

Why ONNX: a self-contained graph that runs on onnxruntime with no sklearn /
Python object graph to unpickle, smaller and faster cold starts, and the same
artifact runs in C++, C#, Java or the browser. The catch is that the converted
graph must produce the *same* numbers as the original, so this script always
prints the maximum absolute probability difference on a random sample. Treat a
large diff as a conversion bug, not a rounding detail.

Run:  python -m src.onnx_export --model credit --version v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from src.registry import ModelRegistry
from src.schema_utils import feature_names


def _sample_from_metadata(metadata: Dict[str, Any], n: int, seed: int) -> np.ndarray:
    """Uniform random rows within each feature's recorded [min, max] range."""
    rng = np.random.default_rng(seed)
    columns = []
    for feature in metadata["features"]:
        low, high = float(feature["min"]), float(feature["max"])
        if high <= low:
            high = low + 1.0
        columns.append(rng.uniform(low, high, n))
    return np.column_stack(columns)


def main() -> None:
    # Local imports so the base server does not require skl2onnx / onnxruntime.
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description="Export a registered model to ONNX.")
    parser.add_argument("--root", default="models", help="registry root directory")
    parser.add_argument("--model", default="credit", help="model name")
    parser.add_argument("--version", default="latest", help="model version or 'latest'")
    parser.add_argument("--samples", type=int, default=512, help="verification sample size")
    parser.add_argument("--seed", type=int, default=7, help="verification seed")
    args = parser.parse_args()

    registry = ModelRegistry(root=args.root)
    estimator, record = registry.load_model(args.model, args.version)
    metadata = record.metadata
    n_features = len(feature_names(metadata))

    print(f"Converting {record.name}_{record.version} ({n_features} features) to ONNX ...")
    initial_types = [("input", FloatTensorType([None, n_features]))]
    onnx_model = convert_sklearn(
        estimator,
        initial_types=initial_types,
        # zipmap=False makes 'probabilities' a plain float tensor instead of a
        # list-of-dicts, which is what we want for array-based serving.
        options={id(estimator): {"zipmap": False}},
    )

    onnx_path = record.onnx_path
    with open(onnx_path, "wb") as fh:
        fh.write(onnx_model.SerializeToString())
    print(f"Wrote {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KiB)")

    # Parity check: same inputs through both backends.
    sample = _sample_from_metadata(metadata, args.samples, args.seed)
    sklearn_proba = estimator.predict_proba(sample.astype(np.float64))

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    onnx_outputs = session.run(None, {input_name: sample.astype(np.float32)})
    # Output order from skl2onnx classifiers: [label, probabilities].
    onnx_proba = np.asarray(onnx_outputs[1])

    max_abs_diff = float(np.max(np.abs(onnx_proba - sklearn_proba)))
    mean_abs_diff = float(np.mean(np.abs(onnx_proba - sklearn_proba)))
    print(f"Parity over {args.samples} samples:")
    print(f"  max abs prob diff : {max_abs_diff:.3e}")
    print(f"  mean abs prob diff: {mean_abs_diff:.3e}")
    verdict = "OK" if max_abs_diff < 1e-4 else "REVIEW - diff larger than expected"
    print(f"  verdict           : {verdict}")

    report = {
        "model": record.name,
        "version": record.version,
        "n_features": n_features,
        "samples": args.samples,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "onnx_path": str(onnx_path),
    }
    report_path = Path(record.directory) / "onnx_export.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"Wrote {report_path}")
    print("Next: python -m src.serve_onnx")


if __name__ == "__main__":
    main()
