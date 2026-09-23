"""Stage aliases: promote / rollback with history, atomic file, CLI, HTTP."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.registry import (
    AliasError,
    IntegrityError,
    ModelNotFoundError,
    ModelRegistry,
    validate_alias_name,
)
from src.serving import ServingSettings, create_app

REPO = Path(__file__).resolve().parents[1]


def test_promote_resolve_and_rollback_history(two_version_copy):
    registry = ModelRegistry(two_version_copy)
    first = registry.promote("credit", "v1", "production", note="initial")
    assert first == {**first, "action": "promote", "from": None, "to": "v1", "changed": True}
    assert registry.resolve("credit", "production").version == "v1"

    registry.promote("credit", "latest", "production")  # 'latest' resolves to v2
    assert registry.resolve("credit", "production").version == "v2"
    registry.promote("credit", "production", "staging")  # alias of an alias
    assert registry.aliases() == {"credit": {"production": "v2", "staging": "v2"}}

    event = registry.rollback("credit", "production", note="bad canary")
    assert (event["from"], event["to"]) == ("v2", "v1")
    assert registry.resolve("credit", "production").version == "v1"
    actions = [(e["action"], e["from"], e["to"]) for e in registry.alias_history("credit", "production")]
    assert actions == [("promote", None, "v1"), ("promote", "v1", "v2"), ("rollback", "v2", "v1")]

    with pytest.raises(AliasError, match="no previous version"):
        registry.rollback("credit", "production")

    # A fresh registry instance (another process) sees the same state.
    other = ModelRegistry(two_version_copy)
    assert other.resolve("credit", "production").version == "v1"
    assert {m["version"]: m["aliases"] for m in other.list_models()} == {"v1": ["production"], "v2": ["staging"]}


def test_aliases_file_is_valid_json_and_lock_is_released(two_version_copy):
    registry = ModelRegistry(two_version_copy)
    registry.promote("credit", "v1", "production")
    registry.promote("credit", "v2", "production")
    document = json.loads((two_version_copy / "aliases.json").read_text(encoding="utf-8"))
    assert document["models"]["credit"]["production"]["stack"] == ["v1", "v2"]
    assert not (two_version_copy / "aliases.json.lock").exists()
    assert not list(two_version_copy.glob("*.tmp"))


def test_promoting_the_same_version_is_recorded_without_change(two_version_copy):
    registry = ModelRegistry(two_version_copy)
    registry.promote("credit", "v1", "production")
    event = registry.promote("credit", "v1", "production")
    assert event["changed"] is False
    assert json.loads((two_version_copy / "aliases.json").read_text())["models"]["credit"]["production"]["stack"] == ["v1"]


def test_promote_refuses_a_corrupted_version(two_version_copy):
    (two_version_copy / "credit_v2" / "model.onnx").write_bytes(b"corrupted")
    registry = ModelRegistry(two_version_copy)
    with pytest.raises(IntegrityError):
        registry.promote("credit", "v2", "production")
    assert registry.aliases() == {}


@pytest.mark.parametrize("bad", ["latest", "v3", "Production", "has space", ""])
def test_invalid_alias_names(bad):
    with pytest.raises(AliasError):
        validate_alias_name(bad)


def test_unknown_refs_and_dangling_aliases(two_version_copy):
    registry = ModelRegistry(two_version_copy)
    with pytest.raises(ModelNotFoundError, match="Aliases: none"):
        registry.resolve("credit", "production")
    registry.promote("credit", "v2", "production")
    import shutil

    shutil.rmtree(two_version_copy / "credit_v2")
    registry.reload()
    with pytest.raises(ModelNotFoundError, match="alias 'production' points to it"):
        registry.resolve("credit", "production")


def test_corrupt_aliases_file_is_a_clear_error(two_version_copy):
    (two_version_copy / "aliases.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(AliasError, match="cannot read"):
        ModelRegistry(two_version_copy)


def _cli(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "src.registry", "--root", str(root), *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_promote_rollback_history_list(two_version_copy):
    result = _cli(two_version_copy, "promote", "credit", "v1", "--alias", "production")
    assert result.returncode == 0, result.stderr
    assert "credit:production (unset) -> v1" in result.stdout
    assert _cli(two_version_copy, "promote", "credit", "v2", "--alias", "production", "--note", "canary ok").returncode == 0

    listing = _cli(two_version_copy, "list")
    assert "credit_v2" in listing.stdout and "aliases=production" in listing.stdout

    rolled = _cli(two_version_copy, "rollback", "credit", "--alias", "production")
    assert rolled.returncode == 0 and "rolled back v2 -> v1" in rolled.stdout

    history = _cli(two_version_copy, "history", "credit", "--alias", "production")
    lines = [line for line in history.stdout.splitlines() if line.strip()]
    assert len(lines) == 3 and "(canary ok)" in lines[1] and "rollback" in lines[2]

    failed = _cli(two_version_copy, "promote", "credit", "v9", "--alias", "production")
    assert failed.returncode == 2 and "not found" in failed.stderr
    # Bare invocation still lists (backwards compatible).
    assert "Registered models" in _cli(two_version_copy).stdout


@pytest.mark.parametrize("backend", ["sklearn", "onnx"])
def test_promote_and_rollback_through_the_api(two_version_copy, backend, payload):
    registry = ModelRegistry(two_version_copy)
    registry.promote("credit", "v1", "production")
    client = TestClient(create_app(backend, ServingSettings(model_root=str(two_version_copy), request_log="")))

    assert client.post("/predict/credit/production", json=payload).json()["version"] == "v1"
    registry.promote("credit", "v2", "production")
    assert client.post("/predict/credit/production", json=payload).json()["version"] == "v1"  # until reload
    client.post("/reload")
    assert client.post("/predict/credit/production", json=payload).json()["version"] == "v2"

    registry.rollback("credit", "production")
    client.post("/reload")
    assert client.post("/predict/credit/production", json=payload).json()["version"] == "v1"
    assert client.get("/models").json()["aliases"] == {"credit": {"production": "v1"}}
    assert client.get("/models/credit/production/schema").json()["version"] == "v1"
    assert client.post("/predict/credit/staging", json=payload).status_code == 404
