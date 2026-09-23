"""FastAPI server for the joblib (scikit-learn) backend.

A thin wrapper: all routes, validation, integrity checks, logging and metrics
live in ``src/serving.py`` and are shared with ``serve_onnx``. See that module
for the endpoint list and status codes.

Configuration is read from the environment; a ``.env`` file in the working
directory (or ``$ENV_FILE``) is loaded first without overriding variables that
are already set. See ``.env.example``.

Run:  python -m src.serve_fastapi   (or)   uvicorn src.serve_fastapi:app
"""

from __future__ import annotations

from src.backends import SklearnBackend
from src.serving import ServingSettings, create_app, load_env_file, run_server

BACKEND = SklearnBackend.name

load_env_file()
settings = ServingSettings.from_env()
app = create_app(SklearnBackend(), settings, title="ml-deployment-patterns (sklearn/joblib)")
registry = app.state.serving.registry


def run() -> None:
    run_server(app, port_var="API_PORT", default_port=8000)


if __name__ == "__main__":
    run()
