"""Configuration: .env loading and environment parsing."""

import os

import pytest

from src.schema_utils import RangePolicy
from src.serving import ServingSettings, load_env_file


def test_load_env_file_does_not_override_existing_vars(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nMLDP_TEST_A=from-file\nMLDP_TEST_B='quoted value'\nexport MLDP_TEST_C=3\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MLDP_TEST_A", "from-env")
    for key in ("MLDP_TEST_B", "MLDP_TEST_C"):
        monkeypatch.delenv(key, raising=False)
    try:
        assert load_env_file(env_file) == env_file
        assert os.environ["MLDP_TEST_A"] == "from-env"
        assert os.environ["MLDP_TEST_B"] == "quoted value"
        assert os.environ["MLDP_TEST_C"] == "3"
    finally:
        for key in ("MLDP_TEST_B", "MLDP_TEST_C"):
            os.environ.pop(key, None)


def test_load_env_file_missing_is_a_no_op(tmp_path, monkeypatch):
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "nope.env"))
    assert load_env_file() is None


def test_env_file_configures_a_served_app(tmp_path, monkeypatch, trained_registry):
    """The documented `cp .env.example .env` flow actually changes behaviour."""
    from src.serving import create_app

    env_file = tmp_path / ".env"
    env_file.write_text(
        f"MODEL_ROOT={trained_registry}\nINPUT_RANGE_POLICY=reject\nREQUEST_LOG=\n", encoding="utf-8"
    )
    for key in ("MODEL_ROOT", "INPUT_RANGE_POLICY", "REQUEST_LOG"):
        monkeypatch.delenv(key, raising=False)
    try:
        load_env_file(env_file)
        app = create_app("sklearn")
        settings = app.state.serving.settings
        assert settings.model_root == str(trained_registry)
        assert settings.range_policy.mode == "reject"
        assert settings.request_log == ""
        assert app.state.serving.registry.versions("credit") == ["v1"]
    finally:
        for key in ("MODEL_ROOT", "INPUT_RANGE_POLICY", "REQUEST_LOG"):
            os.environ.pop(key, None)


def test_settings_from_env():
    settings = ServingSettings.from_env(
        {
            "MODEL_ROOT": "registry",
            "REQUEST_LOG": "",
            "DRIFT_WINDOW": "900",
            "DRIFT_MIN_SAMPLES": "300",
            "PSI_ALERT_THRESHOLD": "0.2",
            "INPUT_RANGE_POLICY": "reject",
            "INPUT_RANGE_MARGIN_STD": "1",
            "MAX_BATCH_SIZE": "50",
            "REQUEST_LOG_SALT": "k",
            "SHADOW_MODELS": "credit:production=>staging",
        }
    )
    assert settings.model_root == "registry"
    assert settings.request_log == ""
    assert (settings.drift_window, settings.drift_min_samples, settings.psi_threshold) == (900, 300, 0.2)
    assert settings.range_policy == RangePolicy("reject", 1.0)
    assert settings.max_batch_size == 50
    assert settings.request_log_salt == "k"
    assert "k" not in settings.public().values()
    assert settings.public()["request_log_hmac"] is True


def test_settings_defaults_and_onnx_log_variable():
    default = ServingSettings.from_env({})
    assert default.request_log == "logs/requests.jsonl"
    assert default.range_policy.mode == "warn"
    onnx = ServingSettings.from_env(
        {"REQUEST_LOG": "logs/requests.jsonl"},
        request_log_var="ONNX_REQUEST_LOG",
        request_log_default="logs/requests_onnx.jsonl",
    )
    assert onnx.request_log == "logs/requests_onnx.jsonl"


def test_invalid_policy_in_env_fails_fast():
    with pytest.raises(ValueError):
        ServingSettings.from_env({"INPUT_RANGE_POLICY": "maybe"})
