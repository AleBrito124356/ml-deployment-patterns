"""Chunked, resumable batch scoring for large CSV inputs.

Reads the input CSV in pandas chunks, scores each chunk with a registered
model, and writes results to CSV or Parquet (chosen by output extension). Each
completed chunk is written to a part file and recorded in a sidecar state file,
so an interrupted run resumes from the last completed chunk instead of
restarting. When every chunk is done the parts are concatenated into the final
output.

Run::

    python -m src.batch_predict --input data/applicants.csv --output out/scored.parquet
    # ... interrupt with Ctrl-C ...
    python -m src.batch_predict --input data/applicants.csv --output out/scored.parquet --resume
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.registry import ModelRegistry
from src.schema_utils import feature_names


def _state_path(output: Path) -> Path:
    return output.with_suffix(output.suffix + ".state.json")


def _parts_dir(output: Path) -> Path:
    return output.with_suffix(output.suffix + ".parts")


def _load_state(path: Path) -> Dict[str, Any]:
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _save_state(path: Path, state: Dict[str, Any]) -> None:
    """Atomic write so a crash mid-save cannot corrupt the state file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def score_chunk(chunk: pd.DataFrame, estimator, metadata: Dict[str, Any]) -> pd.DataFrame:
    """Add prediction / probability columns to one chunk."""
    names = feature_names(metadata)
    missing = [c for c in names if c not in chunk.columns]
    if missing:
        raise ValueError(f"input is missing required feature columns: {missing}")
    matrix = chunk[names].to_numpy(dtype=np.float64)
    proba = estimator.predict_proba(matrix)
    classes = [int(c) for c in estimator.classes_]
    positive = int(metadata.get("positive_class", 1))
    positive_idx = classes.index(positive) if positive in classes else proba.shape[1] - 1
    result = chunk.copy()
    result["prediction"] = np.asarray(classes)[np.argmax(proba, axis=1)]
    result["probability"] = proba[:, positive_idx]
    return result


def _write_part(df: pd.DataFrame, path: Path, fmt: str) -> None:
    if fmt == "parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def _finalize(parts: List[Path], output: Path, fmt: str) -> int:
    """Concatenate part files into the final output. Returns total rows."""
    total = 0
    if fmt == "parquet":
        import pyarrow.parquet as pq

        writer = None
        try:
            for part in parts:
                table = pq.read_table(part)
                total += table.num_rows
                if writer is None:
                    writer = pq.ParquetWriter(str(output), table.schema)
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
    else:
        with open(output, "w", encoding="utf-8", newline="") as out_fh:
            for idx, part in enumerate(parts):
                with open(part, "r", encoding="utf-8") as part_fh:
                    lines = part_fh.readlines()
                if not lines:
                    continue
                if idx == 0:
                    out_fh.writelines(lines)  # includes header
                else:
                    out_fh.writelines(lines[1:])  # skip header
                total += max(len(lines) - 1, 0)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunked, resumable batch scoring.")
    parser.add_argument("--input", required=True, help="input CSV path")
    parser.add_argument("--output", required=True, help="output .csv or .parquet path")
    parser.add_argument("--root", default="models", help="registry root")
    parser.add_argument("--model", default="credit", help="model name")
    parser.add_argument("--version", default="latest", help="model version or 'latest'")
    parser.add_argument("--chunksize", type=int, default=50_000, help="rows per chunk")
    parser.add_argument("--resume", action="store_true", help="resume from saved state")
    args = parser.parse_args()

    output = Path(args.output)
    fmt = "parquet" if output.suffix.lower() == ".parquet" else "csv"
    parts_dir = _parts_dir(output)
    state_path = _state_path(output)
    parts_dir.mkdir(parents=True, exist_ok=True)

    registry = ModelRegistry(root=args.root)
    estimator, record = registry.load_model(args.model, args.version)

    state = _load_state(state_path) if args.resume else {}
    completed = set(state.get("completed", [])) if args.resume else set()
    if not args.resume:
        # Fresh run: clear any stale parts.
        for old in parts_dir.glob(f"chunk_*.{fmt}"):
            old.unlink()

    state.update(
        {
            "input": str(args.input),
            "output": str(output),
            "model": record.name,
            "version": record.version,
            "chunksize": args.chunksize,
            "format": fmt,
        }
    )

    print(f"Scoring {args.input} with {record.name}_{record.version} -> {output} ({fmt})")
    if completed:
        print(f"Resuming: {len(completed)} chunk(s) already complete.")

    total_written = 0
    reader = pd.read_csv(args.input, chunksize=args.chunksize)
    for idx, chunk in enumerate(reader):
        part_path = parts_dir / f"chunk_{idx:06d}.{fmt}"
        if idx in completed and part_path.exists():
            print(f"  chunk {idx}: skip (already complete)")
            continue
        scored = score_chunk(chunk, estimator, record.metadata)
        _write_part(scored, part_path, fmt)
        completed.add(idx)
        total_written += len(scored)
        state["completed"] = sorted(completed)
        _save_state(state_path, state)
        print(f"  chunk {idx}: scored {len(scored)} rows (cumulative new: {total_written})")

    part_files = sorted(parts_dir.glob(f"chunk_*.{fmt}"))
    if not part_files:
        print("No chunks were produced (empty input?).")
        return

    print("Finalizing output ...")
    total_rows = _finalize(part_files, output, fmt)
    print(f"Wrote {output} ({total_rows} rows)")

    # Clean up parts + state on success.
    for part in part_files:
        part.unlink()
    parts_dir.rmdir()
    if state_path.exists():
        state_path.unlink()
    print("Done. Removed part files and state.")


if __name__ == "__main__":
    main()
