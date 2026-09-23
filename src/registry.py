"""Filesystem model registry.

Convention: every model version lives in its own directory named
``<name>_<version>`` under a registry root (default ``models/``), e.g.::

    models/
      credit_v1/
        model.joblib      # the serialized estimator
        model.onnx        # optional, produced by onnx_export.py
        metadata.json     # features, dtypes, metrics, reference dists, hashes

The registry discovers versions from the directory names, resolves ``latest``
by numeric version, verifies artifact integrity via the SHA-256 recorded in
metadata (``sha256`` for ``model.joblib``, ``onnx_sha256`` for
``model.onnx``), and caches loaded estimators and ONNX sessions. ``reload()``
supports the hot-reload endpoint in the servers.

Run ``python -m src.registry`` to print what is currently registered.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_VERSION_RE = re.compile(r"^v(\d+)$")

ARTIFACT_KINDS = ("joblib", "onnx")
# Metadata key that stores each artifact kind's SHA-256.
_HASH_KEYS = {"joblib": "sha256", "onnx": "onnx_sha256"}


class RegistryError(Exception):
    """Base class for registry problems."""


class ModelNotFoundError(RegistryError):
    """Requested model or version is not registered."""


class IntegrityError(RegistryError):
    """Artifact on disk does not match the SHA-256 recorded in metadata."""


class ArtifactMissingError(RegistryError):
    """The requested artifact kind was never produced for this version."""


class ModelVersionSkewWarning(UserWarning):
    """The runtime library version differs from the one the model was trained with."""


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file (works on large artifacts)."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_version(version: str) -> int:
    """``"v12"`` -> ``12``. Raises ``ValueError`` for anything else."""
    match = _VERSION_RE.match(str(version))
    if not match:
        raise ValueError(f"invalid version '{version}': expected v<integer>, e.g. v1")
    return int(match.group(1))


def _version_key(version: str) -> int:
    match = _VERSION_RE.match(version)
    return int(match.group(1)) if match else -1


def _parse_dir_name(dirname: str) -> Optional[Tuple[str, str]]:
    """Split ``credit_v1`` into ``("credit", "v1")``; ``None`` if it does not fit."""
    if "_" not in dirname:
        return None
    name, version = dirname.rsplit("_", 1)
    if not name or not _VERSION_RE.match(version):
        return None
    return name, version


def _major_minor(version: str) -> Tuple[int, ...]:
    parts = re.findall(r"\d+", str(version))[:2]
    return tuple(int(p) for p in parts)


@dataclass
class ModelRecord:
    """A single registered model version and its metadata."""

    name: str
    version: str
    directory: Path
    metadata: Dict[str, Any]

    @property
    def joblib_path(self) -> Path:
        return self.directory / "model.joblib"

    @property
    def onnx_path(self) -> Path:
        return self.directory / "model.onnx"

    def artifact_path(self, kind: str = "joblib") -> Path:
        if kind not in ARTIFACT_KINDS:
            raise ValueError(f"unknown artifact kind '{kind}', expected one of {ARTIFACT_KINDS}")
        return self.joblib_path if kind == "joblib" else self.onnx_path

    def expected_sha256(self, kind: str = "joblib") -> Optional[str]:
        return self.metadata.get(_HASH_KEYS[kind]) if kind in _HASH_KEYS else None

    def verify_integrity(self, kind: str = "joblib") -> str:
        """Recompute an artifact's hash and compare it to metadata.

        ``kind`` is ``"joblib"`` (``model.joblib`` vs ``sha256``) or ``"onnx"``
        (``model.onnx`` vs ``onnx_sha256``). Returns the verified digest.

        Raises ``ArtifactMissingError`` if an ONNX artifact was never exported,
        and ``IntegrityError`` if the file is missing, the metadata has no
        hash, or the hashes differ (a corrupted or swapped artifact).
        """
        path = self.artifact_path(kind)
        label = f"{self.name}_{self.version}"
        if kind == "onnx" and not path.exists() and not self.expected_sha256("onnx"):
            raise ArtifactMissingError(
                f"{label} has no model.onnx. Run: python -m src.onnx_export "
                f"--model {self.name} --version {self.version}"
            )
        expected = self.expected_sha256(kind)
        if not expected:
            hint = " (re-run python -m src.onnx_export)" if kind == "onnx" else ""
            raise IntegrityError(
                f"{label}: metadata has no {_HASH_KEYS[kind]} to verify {path.name} against{hint}"
            )
        if not path.exists():
            raise IntegrityError(f"{label}: {path.name} is missing")
        actual = compute_sha256(path)
        if actual != expected:
            raise IntegrityError(
                f"{label}: {path.name} sha256 mismatch "
                f"(expected {expected[:12]}..., got {actual[:12]}...)"
            )
        return actual

    def check_runtime_skew(self) -> Optional[str]:
        """Warn when the running scikit-learn differs from the training one.

        A pickle from another scikit-learn minor version may load and still
        predict differently (or not load at all). Returns the warning text, or
        ``None`` if versions match or cannot be compared.
        """
        trained = self.metadata.get("sklearn_version")
        if not trained:
            return None
        try:
            import sklearn
        except ImportError:  # pragma: no cover - sklearn is a hard dependency
            return None
        if _major_minor(trained) == _major_minor(sklearn.__version__):
            return None
        message = (
            f"{self.name}_{self.version} was trained with scikit-learn {trained} but "
            f"this process runs {sklearn.__version__}; retrain or pin the version"
        )
        warnings.warn(message, ModelVersionSkewWarning, stacklevel=3)
        return message


class ModelRegistry:
    """Discovers, resolves, verifies and caches model versions on disk."""

    def __init__(self, root: str | Path = "models") -> None:
        self.root = Path(root)
        self._records: Dict[Tuple[str, str], ModelRecord] = {}
        self._loaded: Dict[Tuple[str, str], Any] = {}
        self._sessions: Dict[Tuple[str, str], Any] = {}
        self.discover()

    def discover(self) -> None:
        """Scan the registry root and (re)build the record index."""
        self._records.clear()
        if not self.root.exists():
            return
        for directory in sorted(self.root.iterdir()):
            if not directory.is_dir():
                continue
            parsed = _parse_dir_name(directory.name)
            if parsed is None:
                continue
            meta_path = directory / "metadata.json"
            if not meta_path.exists():
                continue
            with open(meta_path, encoding="utf-8") as fh:
                metadata = json.load(fh)
            name = metadata.get("name", parsed[0])
            version = metadata.get("version", parsed[1])
            self._records[(name, version)] = ModelRecord(
                name=name, version=version, directory=directory, metadata=metadata
            )

    def reload(self) -> int:
        """Drop cached estimators/sessions and re-scan disk. Returns the version count."""
        self._loaded.clear()
        self._sessions.clear()
        self.discover()
        return len(self._records)

    def names(self) -> List[str]:
        return sorted({name for (name, _) in self._records})

    def versions(self, name: str) -> List[str]:
        vs = [v for (n, v) in self._records if n == name]
        return sorted(vs, key=_version_key)

    def latest_version(self, name: str) -> str:
        vs = self.versions(name)
        if not vs:
            raise ModelNotFoundError(f"no versions registered for model '{name}'")
        return vs[-1]

    def resolve(self, name: str, version: str = "latest") -> ModelRecord:
        """Return the record for ``name`` at ``version`` (``latest`` allowed)."""
        if version in ("latest", "", None):
            version = self.latest_version(name)
        record = self._records.get((name, version))
        if record is None:
            available = ", ".join(f"{n}_{v}" for (n, v) in sorted(self._records)) or "none"
            raise ModelNotFoundError(
                f"model '{name}' version '{version}' not found. Registered: {available}"
            )
        return record

    def load_model(
        self, name: str, version: str = "latest", verify: bool = True
    ) -> Tuple[Any, ModelRecord]:
        """Load (and cache) the estimator, verifying integrity by default."""
        import joblib  # lazy: registry discovery/integrity does not need joblib

        record = self.resolve(name, version)
        key = (record.name, record.version)
        if key not in self._loaded:
            if verify:
                record.verify_integrity("joblib")
            record.check_runtime_skew()
            self._loaded[key] = joblib.load(record.joblib_path)
        return self._loaded[key], record

    def load_onnx(
        self, name: str, version: str = "latest", verify: bool = True
    ) -> Tuple[Any, ModelRecord]:
        """Load (and cache) an onnxruntime session, verifying ``onnx_sha256`` first.

        A corrupted or swapped ``model.onnx`` raises ``IntegrityError`` before
        onnxruntime ever parses it, the same fail-fast behaviour as joblib.
        """
        import onnxruntime as ort  # lazy: only the ONNX paths need it

        record = self.resolve(name, version)
        key = (record.name, record.version)
        if key not in self._sessions:
            if verify:
                record.verify_integrity("onnx")
            elif not record.onnx_path.exists():
                raise ArtifactMissingError(f"{record.name}_{record.version} has no model.onnx")
            self._sessions[key] = ort.InferenceSession(
                str(record.onnx_path), providers=["CPUExecutionProvider"]
            )
        return self._sessions[key], record

    def list_models(self) -> List[Dict[str, Any]]:
        """A JSON-serializable summary of every registered version."""
        out: List[Dict[str, Any]] = []
        for name in self.names():
            latest = self.latest_version(name)
            for version in self.versions(name):
                record = self._records[(name, version)]
                out.append(
                    {
                        "name": name,
                        "version": version,
                        "latest": version == latest,
                        "features": len(record.metadata.get("features", [])),
                        "metrics": record.metadata.get("metrics", {}),
                        "trained_at": record.metadata.get("trained_at"),
                        "has_onnx": record.onnx_path.exists(),
                    }
                )
        return out


def _print_listing(registry: ModelRegistry) -> int:
    models = registry.list_models()
    if not models:
        print(f"No models found under '{registry.root}'. Run: python -m src.train_demo")
        return 0
    print(f"Registered models under '{registry.root}':\n")
    for entry in models:
        tag = "latest" if entry["latest"] else "      "
        auc = entry["metrics"].get("roc_auc")
        auc_str = f"auc={auc:.3f}" if isinstance(auc, (int, float)) else "auc=n/a"
        onnx = "onnx" if entry["has_onnx"] else "----"
        print(
            f"  [{tag}] {entry['name']}_{entry['version']:<4} "
            f"{entry['features']} features  {auc_str}  {onnx}  "
            f"trained_at={entry['trained_at']}"
        )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect the model registry.")
    parser.add_argument("--root", default="models", help="registry root directory")
    args = parser.parse_args(argv)
    return _print_listing(ModelRegistry(root=args.root))


if __name__ == "__main__":
    sys.exit(main())
