"""FastAPI server for the ONNX Runtime backend.

Same application as ``serve_fastapi`` (built by ``serving.create_app``), with
inference on onnxruntime instead of an unpickled sklearn object. The artifact
is verified against ``onnx_sha256`` in metadata before onnxruntime parses it,
so a corrupted or swapped ``model.onnx`` answers 503 exactly like a bad
``model.joblib`` does on the other server.

Requires ``model.onnx`` in the registry directory (produce it with
``python -m src.onnx_export``). Request logs go to ``$ONNX_REQUEST_LOG``
(default ``logs/requests_onnx.jsonl``) so the two servers never append to the
same file.

Run:  python -m src.serve_onnx   (or)   uvicorn src.serve_onnx:app --port 8001
"""

from __future__ import annotations

from src.backends import OnnxBackend
from src.serving import ServingSettings, create_app, load_env_file, run_server

BACKEND = OnnxBackend.name

load_env_file()
settings = ServingSettings.from_env(
    request_log_var="ONNX_REQUEST_LOG", request_log_default="logs/requests_onnx.jsonl"
)
app = create_app(OnnxBackend(), settings, title="ml-deployment-patterns (onnxruntime)")
registry = app.state.serving.registry


def run() -> None:
    run_server(app, port_var="ONNX_API_PORT", default_port=8001)


if __name__ == "__main__":
    run()
