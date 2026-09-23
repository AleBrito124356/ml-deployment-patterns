"""Shared fixtures: real models trained once per test session.

Training the shipped configuration takes a few seconds, so it happens once
into a session temp directory; tests that mutate a registry (tampering,
promotions, batch state) get their own copy.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict

import pytest

from src.onnx_export import export_onnx
from src.train_demo import train_model

README_PAYLOAD: Dict[str, Any] = {
    "age": 34,
    "annual_income": 48000,
    "debt_to_income": 0.22,
    "credit_utilization": 0.41,
    "num_open_accounts": 5,
    "num_delinquencies_2y": 0,
    "credit_history_length": 9.5,
    "num_recent_inquiries": 1,
    "loan_amount": 12000,
    "months_employed": 48,
}


@pytest.fixture(scope="session")
def trained_registry(tmp_path_factory) -> Path:
    """credit_v1 with the default (shipped) configuration, ONNX exported."""
    root = tmp_path_factory.mktemp("registry_v1")
    train_model(out=root, version="v1", quiet=True)
    export_onnx(root=root, version="v1", quiet=True)
    return root


@pytest.fixture(scope="session")
def two_version_registry(tmp_path_factory, trained_registry) -> Path:
    """credit_v1 (shipped config) plus a smaller, different credit_v2."""
    root = tmp_path_factory.mktemp("registry_v1_v2") / "models"
    shutil.copytree(trained_registry, root)
    train_model(out=root, version="v2", seed=7, rows=4000, n_estimators=60, max_depth=2, quiet=True)
    export_onnx(root=root, version="v2", quiet=True)
    return root


@pytest.fixture
def registry_copy(tmp_path, trained_registry) -> Path:
    """A private, mutable copy of the v1 registry."""
    root = tmp_path / "models"
    shutil.copytree(trained_registry, root)
    return root


@pytest.fixture
def two_version_copy(tmp_path, two_version_registry) -> Path:
    """A private, mutable copy of the v1+v2 registry."""
    root = tmp_path / "models"
    shutil.copytree(two_version_registry, root)
    return root


@pytest.fixture
def payload() -> Dict[str, Any]:
    return dict(README_PAYLOAD)
