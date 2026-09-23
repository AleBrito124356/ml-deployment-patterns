"""Chunked, resumable, validating batch scoring for large CSV inputs.

Reads the input CSV in pandas chunks, validates every row against the same
contract as the API (``schema_utils.validate_frame``), scores the valid rows
with a registered model on the sklearn or ONNX backend, and writes results to
CSV or Parquet (chosen by the output extension).

Guarantees:

* **Resume never silently loses or mixes data.** Each completed chunk is
  written to a part file and recorded in a sidecar state file together with a
  fingerprint of the run: input size + SHA-256, the resolved model version and
  its artifact SHA-256, backend, chunk size, output format, input columns and
  range policy. ``--resume`` refuses (exit 2, parts kept) if anything differs,
  and pins the model version stored in the state instead of re-resolving
  ``latest`` or an alias, so a new model registered mid-run cannot sneak into
  the second half of the output.
* **One bad cell does not kill the job.** Blank, non-numeric, non-finite and
  non-integer (for int features) cells, and out-of-range values under the
  ``reject`` policy, send the row to ``<output>.rejects.csv`` with its row
  number and the reason; every other row is scored.
* **Every run leaves an audit trail**: ``<output>.summary.json`` with row
  counts, rejects, timing, and the exact model/artifact used.

Output columns: the input columns (features coerced to their trained dtype),
then ``prediction``, ``probability``, ``model_version`` and ``out_of_range``
(comma-separated features outside the training range under the ``warn``
policy, empty otherwise).

Run::

    python -m src.batch_predict --input data/sample_applicants.csv --output out/scored.parquet
    # ... interrupt with Ctrl-C ...
    python -m src.batch_predict --input data/sample_applicants.csv --output out/scored.parquet --resume

Exit codes: 0 done; 1 unexpected error; 2 bad input / state mismatch /
unknown model; 3 reject rate above ``--max-reject-rate``; 130 interrupted.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.backends import get_backend, summarize_proba
from src.registry import ModelRecord, ModelRegistry, RegistryError, compute_sha256
from src.schema_utils import RangePolicy, feature_names, is_int_dtype, validate_frame

STATE_SCHEMA = 2
_PINNED_VERSION_RE = re.compile(r"^v\d+$")


class BatchError(Exception):
    """A batch run cannot proceed (exit code 2)."""


class StateMismatchError(BatchError):
    """``--resume`` found a state file from a different run."""


class RejectRateExceeded(BatchError):
    """More rows were rejected than ``--max-reject-rate`` allows (exit code 3)."""

    def __init__(self, message: str, summary: Dict[str, Any]) -> None:
        super().__init__(message)
        self.summary = summary


# --------------------------------------------------------------------------- #
# Paths and state
# --------------------------------------------------------------------------- #


def _sidecar(output: Path, suffix: str) -> Path:
    return output.with_name(output.name + suffix)


def state_path(output: Path) -> Path:
    return _sidecar(output, ".state.json")


def parts_dir(output: Path) -> Path:
    return _sidecar(output, ".parts")


def rejects_path(output: Path) -> Path:
    return _sidecar(output, ".rejects.csv")


def summary_path(output: Path) -> Path:
    return _sidecar(output, ".summary.json")


def _load_state(path: Path) -> Dict[str, Any]:
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _save_json_atomic(path: Path, document: Dict[str, Any]) -> None:
    """Atomic write so a crash mid-save cannot corrupt the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(document, fh, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def input_fingerprint(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime": stat.st_mtime,
        "sha256": compute_sha256(path),
    }


def _fingerprint(
    input_fp: Dict[str, Any],
    record: ModelRecord,
    requested_version: str,
    backend: Any,
    artifact_sha: str,
    chunksize: int,
    fmt: str,
    columns: List[str],
    policy: RangePolicy,
) -> Dict[str, Any]:
    return {
        "schema": STATE_SCHEMA,
        "input": input_fp,
        "model": {
            "name": record.name,
            "version": record.version,
            "requested": requested_version,
            "artifact": backend.artifact,
            "sha256": artifact_sha,
        },
        "backend": backend.name,
        "chunksize": chunksize,
        "format": fmt,
        "columns": columns,
        "range_policy": {"mode": policy.mode, "margin_std": policy.margin_std},
    }


def _differences(saved: Dict[str, Any], current: Dict[str, Any]) -> List[str]:
    """Human-readable list of fingerprint fields that changed."""
    checks = [
        ("schema", lambda d: d.get("schema")),
        ("input size", lambda d: d.get("input", {}).get("size")),
        ("input sha256", lambda d: d.get("input", {}).get("sha256")),
        ("model name", lambda d: d.get("model", {}).get("name")),
        ("model version", lambda d: d.get("model", {}).get("version")),
        ("model artifact", lambda d: d.get("model", {}).get("artifact")),
        ("model artifact sha256", lambda d: d.get("model", {}).get("sha256")),
        ("backend", lambda d: d.get("backend")),
        ("chunksize", lambda d: d.get("chunksize")),
        ("format", lambda d: d.get("format")),
        ("columns", lambda d: d.get("columns")),
        ("range policy", lambda d: d.get("range_policy")),
    ]
    out = []
    for label, get in checks:
        before, now = get(saved), get(current)
        if before != now:
            show = lambda v: (str(v)[:16] + "...") if isinstance(v, str) and len(v) > 20 else v  # noqa: E731
            out.append(f"{label}: saved={show(before)!r} now={show(now)!r}")
    return out


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def score_chunk(
    chunk: pd.DataFrame,
    handle: Any,
    record: ModelRecord,
    backend: Any,
    policy: RangePolicy,
    row_offset: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Validate and score one chunk: ``(scored_rows, rejected_rows)``."""
    metadata = record.metadata
    names = feature_names(metadata)
    features, valid, reasons, out_of_range = validate_frame(chunk, metadata, policy)

    row_numbers = row_offset + np.arange(len(chunk)) + 1
    rejected_idx = np.flatnonzero(~valid)
    rejects = chunk.iloc[rejected_idx].astype(str).where(chunk.iloc[rejected_idx].notna(), "")
    rejects.insert(0, "reason", [reasons[i] for i in rejected_idx])
    rejects.insert(0, "row_number", row_numbers[rejected_idx])

    scored = chunk.loc[valid].copy()
    clean = features.loc[valid]
    dtypes = {f["name"]: f.get("dtype", "float64") for f in metadata["features"]}
    for name in names:
        scored[name] = clean[name].astype(np.int64 if is_int_dtype(dtypes[name]) else np.float64)

    if len(scored):
        proba = backend.predict_proba(handle, clean[names].to_numpy(dtype=np.float64))
        labels, positive, _ = summarize_proba(record, proba)
        scored["prediction"] = labels.astype(np.int64)
        scored["probability"] = positive.astype(np.float64)
    else:
        scored["prediction"] = pd.Series(dtype=np.int64)
        scored["probability"] = pd.Series(dtype=np.float64)
    scored["model_version"] = pd.Series([record.version] * len(scored), index=scored.index, dtype=object)
    scored["out_of_range"] = pd.Series(
        [out_of_range[i] for i in np.flatnonzero(valid)], index=scored.index, dtype=object
    )
    return scored, rejects


def _write_part(df: pd.DataFrame, path: Path, fmt: str) -> None:
    """Write via a temp name + rename so a crash never leaves a half part."""
    tmp = path.with_name(path.name + ".tmp")
    if fmt == "parquet":
        df.to_parquet(tmp, index=False)
    else:
        df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _finalize(parts: List[Path], output: Path, fmt: str) -> int:
    """Concatenate part files into the final output. Returns total rows."""
    total = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    if fmt == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        # Chunks can infer different types for pass-through columns (e.g. all
        # nulls in one chunk); unify before streaming them into one file.
        schema = pa.unify_schemas([pq.read_schema(p) for p in parts], promote_options="permissive")
        schema = schema.remove_metadata()
        with pq.ParquetWriter(str(tmp), schema) as writer:
            for part in parts:
                table = pq.read_table(part).replace_schema_metadata(None)
                table = table.select(schema.names).cast(schema)
                total += table.num_rows
                writer.write_table(table)
    else:
        with open(tmp, "w", encoding="utf-8", newline="") as out_fh:
            for idx, part in enumerate(parts):
                with open(part, "r", encoding="utf-8", newline="") as part_fh:
                    lines = part_fh.readlines()
                if not lines:
                    continue
                out_fh.writelines(lines if idx == 0 else lines[1:])
                total += max(len(lines) - 1, 0)
    os.replace(tmp, output)
    return total


def _concat_rejects(parts: List[Path], target: Path) -> int:
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in parts if p.stat().st_size]
    frames = [f for f in frames if len(f)]
    if not frames:
        if target.exists():
            target.unlink()
        return 0
    rejects = pd.concat(frames, ignore_index=True)
    tmp = target.with_name(target.name + ".tmp")
    rejects.to_csv(tmp, index=False)
    os.replace(tmp, target)
    return len(rejects)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def run_batch(
    input_path: str | Path,
    output_path: str | Path,
    root: str | Path = "models",
    model: str = "credit",
    version: str = "latest",
    chunksize: int = 50_000,
    resume: bool = False,
    backend: str = "sklearn",
    range_policy: Optional[RangePolicy] = None,
    max_reject_rate: Optional[float] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Score ``input_path`` into ``output_path``; returns the run summary.

    Raises ``BatchError`` (including ``StateMismatchError``) for problems the
    caller must fix, ``RejectRateExceeded`` after writing the outputs when the
    reject rate is too high, and lets ``KeyboardInterrupt`` through after the
    last completed chunk has been recorded.
    """

    def log(message: str) -> None:
        if not quiet:
            print(message)

    started = time.perf_counter()
    input_path, output = Path(input_path), Path(output_path)
    if chunksize < 1:
        raise BatchError("--chunksize must be >= 1")
    if not input_path.is_file():
        raise BatchError(f"input file not found: {input_path}")
    fmt = "parquet" if output.suffix.lower() == ".parquet" else "csv"
    policy = range_policy or RangePolicy()
    engine = get_backend(backend)
    parts, state_file = parts_dir(output), state_path(output)

    registry = ModelRegistry(root=root)
    saved = _load_state(state_file) if resume else {}
    if resume and not saved:
        log(f"No saved state at {state_file}; starting a fresh run.")

    # Pin the version recorded in the state unless the caller named a
    # different concrete version (which is then a mismatch, reported below).
    target_version = version
    if saved:
        pinned = saved.get("model", {}).get("version")
        if pinned and not _PINNED_VERSION_RE.match(str(version)):
            target_version = pinned
            try:
                now_resolves = registry.resolve(model, version).version
            except RegistryError:
                now_resolves = None
            if now_resolves and now_resolves != pinned:
                log(f"Resuming pinned to {model}_{pinned} (state); '{version}' now resolves to {now_resolves}.")

    try:
        handle, record = engine.load(registry, model, target_version)
    except RegistryError as exc:
        raise BatchError(str(exc)) from exc
    artifact_sha = record.verify_integrity(engine.artifact)

    columns = [str(c) for c in pd.read_csv(input_path, nrows=0).columns]
    missing = [c for c in feature_names(record.metadata) if c not in columns]
    if missing:
        raise BatchError(f"input is missing required feature columns: {missing}")

    fingerprint = _fingerprint(
        input_fingerprint(input_path), record, version, engine, artifact_sha, chunksize, fmt, columns, policy
    )

    completed: set[int] = set()
    chunk_stats: Dict[str, Dict[str, int]] = {}
    if saved:
        diffs = _differences(saved, fingerprint)
        if diffs:
            raise StateMismatchError(
                "refusing to resume: this run differs from the saved one\n  - "
                + "\n  - ".join(diffs)
                + f"\nParts were kept in {parts}. Re-run with the original settings, "
                "or without --resume to start over."
            )
        completed = {int(i) for i in saved.get("completed", [])}
        chunk_stats = dict(saved.get("chunks", {}))
    else:
        # Fresh run: clear any stale parts and state from an earlier attempt.
        if parts.exists():
            for old in parts.iterdir():
                old.unlink()
        if state_file.exists():
            state_file.unlink()
    parts.mkdir(parents=True, exist_ok=True)

    state = {**fingerprint, "completed": sorted(completed), "chunks": chunk_stats}
    log(
        f"Scoring {input_path} with {record.name}_{record.version} [{engine.name}] -> {output} "
        f"({fmt}, chunksize={chunksize}, range policy={policy.mode})"
    )
    if completed:
        log(f"Resuming: {len(completed)} chunk(s) already complete.")

    row_offset = 0
    n_chunks = 0
    resumed_chunks = 0
    reader = pd.read_csv(input_path, chunksize=chunksize)
    for idx, chunk in enumerate(reader):
        n_chunks = idx + 1
        part = parts / f"chunk_{idx:06d}.{fmt}"
        reject_part = parts / f"rejects_{idx:06d}.csv"
        if idx in completed and part.exists() and reject_part.exists():
            log(f"  chunk {idx}: skip (already complete)")
            resumed_chunks += 1
            row_offset += len(chunk)
            continue
        scored, rejects = score_chunk(chunk, handle, record, engine, policy, row_offset)
        _write_part(scored, part, fmt)
        _write_part(rejects, reject_part, "csv")
        completed.add(idx)
        chunk_stats[str(idx)] = {
            "rows": int(len(chunk)),
            "scored": int(len(scored)),
            "rejected": int(len(rejects)),
            "out_of_range": int((scored["out_of_range"] != "").sum()),
        }
        state["completed"] = sorted(completed)
        state["chunks"] = chunk_stats
        _save_json_atomic(state_file, state)
        row_offset += len(chunk)
        log(f"  chunk {idx}: scored {len(scored)}, rejected {len(rejects)}")

    expected = list(range(n_chunks))
    missing_parts = [i for i in expected if not (parts / f"chunk_{i:06d}.{fmt}").exists()]
    if missing_parts:  # pragma: no cover - defensive, every chunk is written above
        raise BatchError(f"internal error: missing part files for chunks {missing_parts}")

    rows_scored = sum(chunk_stats[str(i)]["scored"] for i in expected)
    rows_rejected = sum(chunk_stats[str(i)]["rejected"] for i in expected)
    rows_warned = sum(chunk_stats[str(i)]["out_of_range"] for i in expected)

    if n_chunks == 0:
        log("Input has a header but no rows; writing an empty output.")
        empty = pd.DataFrame(columns=columns + ["prediction", "probability", "model_version", "out_of_range"])
        empty_part = parts / f"chunk_000000.{fmt}"
        _write_part(empty, empty_part, fmt)
        part_files = [empty_part]
    else:
        part_files = [parts / f"chunk_{i:06d}.{fmt}" for i in expected]

    log("Finalizing output ...")
    total_rows = _finalize(part_files, output, fmt)
    n_rejects = _concat_rejects([parts / f"rejects_{i:06d}.csv" for i in expected], rejects_path(output))
    if total_rows != rows_scored or n_rejects != rows_rejected:  # pragma: no cover - defensive
        raise BatchError(
            f"row accounting mismatch: wrote {total_rows} scored / {n_rejects} rejected, "
            f"state says {rows_scored} / {rows_rejected}; parts kept in {parts}"
        )

    seconds = time.perf_counter() - started
    rows_total = rows_scored + rows_rejected
    summary: Dict[str, Any] = {
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input": fingerprint["input"],
        "output": str(output),
        "format": fmt,
        "rejects_file": str(rejects_path(output)) if n_rejects else None,
        "model": fingerprint["model"],
        "backend": engine.name,
        "range_policy": fingerprint["range_policy"],
        "chunksize": chunksize,
        "chunks": n_chunks,
        "chunks_resumed": resumed_chunks,
        "rows_total": rows_total,
        "rows_scored": rows_scored,
        "rows_rejected": rows_rejected,
        "rows_out_of_range_scored": rows_warned,
        "reject_rate": (rows_rejected / rows_total) if rows_total else 0.0,
        "seconds": round(seconds, 4),
        "rows_per_second": round(rows_total / seconds, 1) if seconds > 0 else None,
    }
    _save_json_atomic(summary_path(output), summary)

    for path in parts.iterdir():
        path.unlink()
    parts.rmdir()
    if state_file.exists():
        state_file.unlink()

    log(
        f"Wrote {output} ({rows_scored} rows scored, {rows_rejected} rejected"
        + (f" -> {rejects_path(output)}" if n_rejects else "")
        + f") in {seconds:.2f}s"
    )
    log(f"Summary: {summary_path(output)}")

    if max_reject_rate is not None and summary["reject_rate"] > max_reject_rate:
        raise RejectRateExceeded(
            f"reject rate {summary['reject_rate']:.2%} is above --max-reject-rate {max_reject_rate:.2%}",
            summary,
        )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Chunked, resumable, validating batch scoring.")
    parser.add_argument("--input", required=True, help="input CSV path")
    parser.add_argument("--output", required=True, help="output .csv or .parquet path")
    parser.add_argument("--root", default="models", help="registry root")
    parser.add_argument("--model", default="credit", help="model name")
    parser.add_argument("--version", default="latest", help="model version, alias or 'latest'")
    parser.add_argument("--backend", default="sklearn", choices=["sklearn", "onnx"])
    parser.add_argument("--chunksize", type=int, default=50_000, help="rows per chunk")
    parser.add_argument("--resume", action="store_true", help="resume from saved state")
    parser.add_argument(
        "--range-policy",
        default=os.environ.get("INPUT_RANGE_POLICY", "warn"),
        choices=["warn", "reject", "off"],
        help="out-of-training-range values: score+flag (warn), reject the row, or skip the check",
    )
    parser.add_argument(
        "--range-margin-std",
        type=float,
        default=float(os.environ.get("INPUT_RANGE_MARGIN_STD") or 0.5),
        help="widen the training min/max by this many standard deviations",
    )
    parser.add_argument(
        "--max-reject-rate",
        type=float,
        default=None,
        help="exit 3 (after writing outputs) if more than this fraction of rows is rejected",
    )
    args = parser.parse_args(argv)

    try:
        run_batch(
            input_path=args.input,
            output_path=args.output,
            root=args.root,
            model=args.model,
            version=args.version,
            chunksize=args.chunksize,
            resume=args.resume,
            backend=args.backend,
            range_policy=RangePolicy(args.range_policy, args.range_margin_std),
            max_reject_rate=args.max_reject_rate,
        )
    except KeyboardInterrupt:
        print(
            f"\nInterrupted. Completed chunks are recorded in {state_path(Path(args.output))}; "
            "re-run with --resume to continue.",
            file=sys.stderr,
        )
        return 130
    except RejectRateExceeded as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except (BatchError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
