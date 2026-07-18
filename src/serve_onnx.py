"""FastAPI server for the ONNX Runtime backend.

Same HTTP contract as ``serve_fastapi`` (identical request/response shapes and
the same dynamic validation) but inference runs on onnxruntime instead of
loading a pickled sklearn object. Point ``benchmark.py`` at both servers to
compare latency honestly.

Requires ``model.onnx`` in the registry directory (produce it with
``python -m src.onnx_export``).

Run:  python -m src.serve_onnx   (or)   uvicorn src.serve_onnx:app --port 8001
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ValidationError

from src.monitoring import DriftMonitor, prometheus_exposition
from src.registry import ModelNotFoundError, ModelRegistry
from src.schema_utils import build_request_model, hash_input, input_to_array

BACKEND = "onnxruntime"

MODEL_ROOT = os.environ.get("MODEL_ROOT", "models")
REQUEST_LOG = os.environ.get("REQUEST_LOG", "logs/requests_onnx.jsonl")
DRIFT_WINDOW = int(os.environ.get("DRIFT_WINDOW", "500"))
PSI_ALERT_THRESHOLD = float(os.environ.get("PSI_ALERT_THRESHOLD", "0.25"))

app = FastAPI(
    title="ml-deployment-patterns (onnxruntime)",
    version="1.0.0",
    description="Serve ONNX models with the same contract as the sklearn server.",
)

registry = ModelRegistry(root=MODEL_ROOT)
_request_models: Dict[Tuple[str, str], type] = {}
_monitors: Dict[Tuple[str, str], DriftMonitor] = {}
_sessions: Dict[Tuple[str, str], Any] = {}


def _get_request_model(record) -> type:
    key = (record.name, record.version)
    if key not in _request_models:
        _request_models[key] = build_request_model(record.metadata)
    return _request_models[key]


def _get_monitor(record) -> DriftMonitor:
    key = (record.name, record.version)
    if key not in _monitors:
        _monitors[key] = DriftMonitor(
            record.metadata, window=DRIFT_WINDOW, psi_threshold=PSI_ALERT_THRESHOLD
        )
    return _monitors[key]


def _get_session(record):
    import onnxruntime as ort

    key = (record.name, record.version)
    if key not in _sessions:
        if not record.onnx_path.exists():
            raise HTTPException(
                status_code=503,
                detail=(
                    f"{record.name}_{record.version} has no model.onnx. "
                    "Run: python -m src.onnx_export"
                ),
            )
        _sessions[key] = ort.InferenceSession(
            str(record.onnx_path), providers=["CPUExecutionProvider"]
        )
    return _sessions[key]


def _format_validation_errors(exc: ValidationError):
    details = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        details.append({"field": loc, "error": err.get("msg"), "type": err.get("type")})
    return details


def _log_request(model: str, version: str, payload: Dict[str, Any], response: Dict[str, Any]) -> None:
    entry = {
        "ts": time.time(),
        "model": model,
        "version": version,
        "input_hash": hash_input(payload),
        "prediction": response["prediction"],
        "probability": response["probability"],
        "backend": BACKEND,
    }
    log_path = Path(REQUEST_LOG)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


class HealthResponse(BaseModel):
    status: str
    backend: str
    models: int


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "service": "ml-deployment-patterns",
        "backend": BACKEND,
        "model_root": MODEL_ROOT,
        "endpoints": ["/health", "/models", "/predict/{model}/{version}", "/reload", "/metrics"],
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", backend=BACKEND, models=len(registry.list_models()))


@app.get("/models")
def list_models() -> Dict[str, Any]:
    return {"models": registry.list_models()}


@app.get("/models/{model}/{version}/schema")
def model_schema(model: str, version: str) -> Dict[str, Any]:
    try:
        record = registry.resolve(model, version)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    request_model = _get_request_model(record)
    return {
        "model": record.name,
        "version": record.version,
        "input_schema": request_model.model_json_schema(),
    }


@app.post("/predict/{model}/{version}")
def predict(model: str, version: str, payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    try:
        record = registry.resolve(model, version)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    request_model = _get_request_model(record)
    try:
        validated = request_model(**payload)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=_format_validation_errors(exc))

    clean = validated.model_dump()
    features = input_to_array(clean, record.metadata, dtype=np.float32)

    session = _get_session(record)
    input_name = session.get_inputs()[0].name

    start = time.perf_counter()
    outputs = session.run(None, {input_name: features})
    latency_ms = (time.perf_counter() - start) * 1000.0
    proba_row = np.asarray(outputs[1])[0]

    classes = [int(c) for c in record.metadata.get("classes", list(range(len(proba_row))))]
    positive = int(record.metadata.get("positive_class", 1))
    positive_idx = classes.index(positive) if positive in classes else int(np.argmax(proba_row))
    label = classes[int(np.argmax(proba_row))]

    response: Dict[str, Any] = {
        "model": record.name,
        "version": record.version,
        "backend": BACKEND,
        "prediction": label,
        "probability": float(proba_row[positive_idx]),
        "probabilities": {str(c): float(p) for c, p in zip(classes, proba_row)},
        "latency_ms": round(latency_ms, 3),
    }

    _get_monitor(record).observe(clean, latency_ms=latency_ms)
    _log_request(record.name, record.version, clean, response)
    return response


@app.post("/reload")
def reload() -> Dict[str, Any]:
    count = registry.reload()
    _request_models.clear()
    _monitors.clear()
    _sessions.clear()
    return {"status": "reloaded", "versions": count}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    return prometheus_exposition(_monitors)


def run() -> None:
    import uvicorn

    host = os.environ.get("API_HOST", "0.0.0.0")
    port = int(os.environ.get("ONNX_API_PORT", os.environ.get("API_PORT", "8001")))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run()
