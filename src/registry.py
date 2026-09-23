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

Aliases (stages)
----------------
``latest`` is for development. Deployments address a *stage alias* such as
``production`` or ``staging``, stored in ``<root>/aliases.json``::

    {"schema": 1, "models": {"credit": {"production": {
        "version": "v2", "stack": ["v1", "v2"], "updated_at": "...",
        "history": [{"action": "promote", "from": null, "to": "v1", ...}, ...]}}}}

``promote`` verifies the target's artifacts and pushes it on the alias stack;
``rollback`` pops back to the previous version. Both append to an audit
history and rewrite the file atomically under a lock file, so rolling back is
a registry operation plus ``POST /reload``, not a redeploy or a client change.

CLI::

    python -m src.registry                                  # list (default)
    python -m src.registry promote credit v2 --alias production
    python -m src.registry rollback credit --alias production
    python -m src.registry history credit --alias production
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

_VERSION_RE = re.compile(r"^v(\d+)$")
_ALIAS_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
ALIASES_FILE = "aliases.json"
ALIASES_SCHEMA = 1
RESERVED_REFS = ("latest",)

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


class AliasError(RegistryError):
    """Invalid alias name, alias operation, or aliases.json content."""


class ModelVersionSkewWarning(UserWarning):
    """The runtime library version differs from the one the model was trained with."""


def validate_alias_name(alias: str) -> str:
    """Aliases are lowercase names that cannot be confused with a version."""
    if alias in RESERVED_REFS or _VERSION_RE.match(str(alias)) or not _ALIAS_RE.match(str(alias)):
        raise AliasError(
            f"invalid alias '{alias}': use a lowercase name such as 'production' or 'staging' "
            "(not 'latest' and not a version like 'v2')"
        )
    return alias


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
        self._aliases: Dict[str, Any] = {"schema": ALIASES_SCHEMA, "models": {}}
        self.discover()

    # -- discovery ------------------------------------------------------------ #

    @property
    def aliases_path(self) -> Path:
        return self.root / ALIASES_FILE

    def discover(self) -> None:
        """Scan the registry root and (re)build the record index and aliases."""
        self._records.clear()
        if not self.root.exists():
            self._aliases = {"schema": ALIASES_SCHEMA, "models": {}}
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
        self._aliases = self._read_aliases()

    def _read_aliases(self) -> Dict[str, Any]:
        path = self.aliases_path
        if not path.exists():
            return {"schema": ALIASES_SCHEMA, "models": {}}
        try:
            with open(path, encoding="utf-8") as fh:
                document = json.load(fh)
        except (OSError, ValueError) as exc:
            raise AliasError(f"cannot read {path}: {exc}") from exc
        if not isinstance(document, dict) or not isinstance(document.get("models"), dict):
            raise AliasError(f"{path} is not a valid aliases file (missing 'models')")
        return document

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

    # -- aliases ---------------------------------------------------------------- #

    def aliases(self, name: Optional[str] = None) -> Dict[str, Dict[str, str]]:
        """``{model: {alias: version}}`` (or only ``name``'s aliases)."""
        models = self._aliases.get("models", {})
        selected = {name: models.get(name, {})} if name is not None else models
        return {
            model: {alias: entry["version"] for alias, entry in sorted(entries.items())}
            for model, entries in sorted(selected.items())
            if entries
        }

    def alias_history(self, name: str, alias: str) -> List[Dict[str, Any]]:
        entry = self._aliases.get("models", {}).get(name, {}).get(alias)
        if entry is None:
            raise AliasError(f"model '{name}' has no alias '{alias}'")
        return list(entry.get("history", []))

    def resolve_ref(self, name: str, ref: Optional[str] = "latest") -> str:
        """Turn ``latest`` / an alias / ``vN`` into a concrete version string."""
        if ref in ("latest", "", None):
            return self.latest_version(name)
        if _VERSION_RE.match(str(ref)):
            return str(ref)
        entry = self._aliases.get("models", {}).get(name, {}).get(ref)
        if entry is not None:
            return entry["version"]
        known = sorted(self._aliases.get("models", {}).get(name, {}))
        raise ModelNotFoundError(
            f"model '{name}' version or alias '{ref}' not found. "
            f"Aliases: {', '.join(known) or 'none'}; versions: {', '.join(self.versions(name)) or 'none'}"
        )

    def resolve(self, name: str, version: str = "latest") -> ModelRecord:
        """Return the record for ``name`` at ``version`` (``latest``, an alias, or ``vN``)."""
        concrete = self.resolve_ref(name, version)
        record = self._records.get((name, concrete))
        if record is None:
            available = ", ".join(f"{n}_{v}" for (n, v) in sorted(self._records)) or "none"
            via = ""
            if concrete != version and version not in ("latest", "", None):
                via = f" (alias '{version}' points to it)"
            raise ModelNotFoundError(
                f"model '{name}' version '{concrete}' not found{via}. Registered: {available}"
            )
        return record

    @contextmanager
    def _alias_lock(self, timeout: float = 10.0, stale_after: float = 60.0) -> Iterator[None]:
        """Cross-process lock around read-modify-write of aliases.json."""
        self.root.mkdir(parents=True, exist_ok=True)
        lock = self.aliases_path.with_name(ALIASES_FILE + ".lock")
        deadline = time.monotonic() + timeout
        while True:
            try:
                fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                break
            except FileExistsError:
                try:
                    if time.time() - lock.stat().st_mtime > stale_after:
                        lock.unlink()  # left behind by a crashed process
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() > deadline:
                    raise AliasError(f"timed out waiting for {lock}; another promotion is running")
                time.sleep(0.05)
        try:
            yield
        finally:
            try:
                lock.unlink()
            except FileNotFoundError:
                pass

    def _write_aliases(self, document: Dict[str, Any]) -> None:
        fd, tmp = tempfile.mkstemp(dir=str(self.root), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(document, fh, indent=2)
            os.replace(tmp, self.aliases_path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        self._aliases = document

    def promote(
        self,
        name: str,
        version: str,
        alias: str,
        note: Optional[str] = None,
        verify: bool = True,
    ) -> Dict[str, Any]:
        """Point ``alias`` at ``version`` (``vN``, ``latest`` or another alias).

        Verifies every artifact the version has (``model.joblib`` always,
        ``model.onnx`` when exported) before touching the alias, so a
        corrupted model can never be promoted. Returns the history event.
        """
        validate_alias_name(alias)
        with self._alias_lock():
            self.discover()  # promote against the current state on disk
            record = self.resolve(name, version)
            if verify:
                record.verify_integrity("joblib")
                if record.onnx_path.exists() or record.expected_sha256("onnx"):
                    record.verify_integrity("onnx")
            document = json.loads(json.dumps(self._aliases))  # deep copy
            document["schema"] = ALIASES_SCHEMA
            entries = document["models"].setdefault(name, {})
            entry = entries.setdefault(alias, {"version": None, "stack": [], "history": []})
            previous = entry.get("version")
            event = {
                "action": "promote",
                "from": previous,
                "to": record.version,
                "at": _utc_now(),
                "note": note,
                "changed": previous != record.version,
            }
            if previous != record.version:
                entry["stack"].append(record.version)
                entry["version"] = record.version
            entry["updated_at"] = event["at"]
            entry["history"].append(event)
            self._write_aliases(document)
            return event

    def rollback(self, name: str, alias: str, note: Optional[str] = None) -> Dict[str, Any]:
        """Point ``alias`` back at the version it had before the last promotion."""
        validate_alias_name(alias)
        with self._alias_lock():
            self.discover()
            document = json.loads(json.dumps(self._aliases))
            entry = document["models"].get(name, {}).get(alias)
            if entry is None:
                raise AliasError(f"model '{name}' has no alias '{alias}' to roll back")
            stack = entry.get("stack", [])
            if len(stack) < 2:
                raise AliasError(
                    f"alias '{alias}' of '{name}' has no previous version to roll back to "
                    f"(history: {', '.join(stack) or 'empty'})"
                )
            target = stack[-2]
            if (name, target) not in self._records:
                raise AliasError(
                    f"cannot roll back '{alias}' to {name}_{target}: it is no longer registered"
                )
            current = stack.pop()
            event = {
                "action": "rollback",
                "from": current,
                "to": target,
                "at": _utc_now(),
                "note": note,
                "changed": True,
            }
            entry["version"] = target
            entry["updated_at"] = event["at"]
            entry.setdefault("history", []).append(event)
            self._write_aliases(document)
            return event

    # -- loading ---------------------------------------------------------------- #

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
        all_aliases = self.aliases()
        for name in self.names():
            latest = self.latest_version(name)
            by_version: Dict[str, List[str]] = {}
            for alias, version in all_aliases.get(name, {}).items():
                by_version.setdefault(version, []).append(alias)
            for version in self.versions(name):
                record = self._records[(name, version)]
                out.append(
                    {
                        "name": name,
                        "version": version,
                        "latest": version == latest,
                        "aliases": sorted(by_version.get(version, [])),
                        "features": len(record.metadata.get("features", [])),
                        "metrics": record.metadata.get("metrics", {}),
                        "trained_at": record.metadata.get("trained_at"),
                        "has_onnx": record.onnx_path.exists(),
                    }
                )
        return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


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
        aliases = f"  aliases={','.join(entry['aliases'])}" if entry["aliases"] else ""
        print(
            f"  [{tag}] {entry['name']}_{entry['version']:<4} "
            f"{entry['features']} features  {auc_str}  {onnx}  "
            f"trained_at={entry['trained_at']}{aliases}"
        )
    for model, entries in registry.aliases().items():
        for alias, version in entries.items():
            if version not in registry.versions(model):
                print(f"  WARNING: alias {model}:{alias} points to {model}_{version}, which is not registered")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default=argparse.SUPPRESS, help="registry root directory")

    parser = argparse.ArgumentParser(description="Inspect the model registry and manage stage aliases.")
    parser.add_argument("--root", default="models", help="registry root directory")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("list", parents=[common], help="list registered versions and aliases (default)")

    promote = sub.add_parser("promote", parents=[common], help="point an alias at a version")
    promote.add_argument("model")
    promote.add_argument("version", help="vN, latest, or another alias")
    promote.add_argument("--alias", required=True)
    promote.add_argument("--note", default=None, help="free text stored in the alias history")
    promote.add_argument("--no-verify", action="store_true", help="skip artifact hash verification")

    rollback = sub.add_parser("rollback", parents=[common], help="revert an alias to its previous version")
    rollback.add_argument("model")
    rollback.add_argument("--alias", required=True)
    rollback.add_argument("--note", default=None)

    history = sub.add_parser("history", parents=[common], help="show an alias' promotion history")
    history.add_argument("model")
    history.add_argument("--alias", required=True)

    args = parser.parse_args(argv)
    try:
        registry = ModelRegistry(root=args.root)
        if args.command in (None, "list"):
            return _print_listing(registry)
        if args.command == "promote":
            event = registry.promote(
                args.model, args.version, args.alias, note=args.note, verify=not args.no_verify
            )
            if event["changed"]:
                print(f"{args.model}:{args.alias} {event['from'] or '(unset)'} -> {event['to']}")
            else:
                print(f"{args.model}:{args.alias} already at {event['to']} (recorded, no change)")
            print("Servers pick this up on POST /reload.")
            return 0
        if args.command == "rollback":
            event = registry.rollback(args.model, args.alias, note=args.note)
            print(f"{args.model}:{args.alias} rolled back {event['from']} -> {event['to']}")
            print("Servers pick this up on POST /reload.")
            return 0
        if args.command == "history":
            for event in registry.alias_history(args.model, args.alias):
                note = f"  ({event['note']})" if event.get("note") else ""
                print(f"  {event['at']}  {event['action']:<8} {event['from'] or '-'} -> {event['to']}{note}")
            return 0
    except RegistryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
