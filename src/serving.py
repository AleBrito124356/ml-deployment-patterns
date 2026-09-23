"""One serving core for every backend.

``create_app(backend)`` builds the complete FastAPI application; the joblib
and ONNX servers are thin wrappers that only choose the backend. Because the
contract, validation, error handling, integrity checks, logging and metrics
live here once, "same HTTP contract" is true by construction.

Endpoints::

    GET  /                                  info + effective settings
    GET  /health                            liveness + model count
    GET  /models                            registry listing
    GET  /models/{model}/{version}/schema   JSON schema + training ranges
    POST /predict/{model}/{version}         validate -> range policy -> predict -> log -> observe
    POST /predict/{model}/{version}/batch   {"instances": [...]} with per-row indexed errors
    POST /reload                            hot-reload the registry from disk
    GET  /metrics                           Prometheus text exposition

Status codes: 200 scored; 404 unknown model/version/alias; 413 batch too
large; 422 contract violation (field named: wrong type, unknown field,
NaN/Infinity, out-of-range under the ``reject`` policy); 503 artifact missing
or failing its SHA-256 integrity check.

``{version}`` may be ``vN``, ``latest`` or a registry alias such as
``production`` (see ``registry.py``); ``POST /reload`` picks up promotions and
rollbacks.

Shadow deployment: ``SHADOW_MODELS="credit:production=>staging"`` makes every
request served by the champion (the version ``production`` resolves to) also
be scored by the challenger (``staging``) *after* the response is sent. The
client response never changes; the request log gets an ``event: shadow``
line with both versions, both probabilities, their absolute difference and
label agreement, and ``/metrics`` exports ``ml_shadow_abs_prob_diff``
(histogram), ``ml_shadow_predictions_total``, ``ml_shadow_disagreements_total``
and ``ml_shadow_errors_total``. A failing challenger is counted, never raised.

Configuration comes from environment variables (``ServingSettings.from_env``);
``load_env_file`` reads a ``.env`` file into the environment first, without
overriding variables that are already set.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
from fastapi import BackgroundTasks, Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ValidationError

from src.backends import Backend, get_backend, summarize_proba
from src.monitoring import (
    DEFAULT_MIN_SAMPLES,
    LATENCY_BUCKETS,
    PROB_DIFF_BUCKETS,
    DriftMonitor,
    MetricsRegistry,
    prometheus_exposition,
)
from src.registry import (
    ArtifactMissingError,
    IntegrityError,
    ModelNotFoundError,
    ModelRecord,
    ModelRegistry,
    RegistryError,
)
from src.schema_utils import (
    RangePolicy,
    allowed_ranges,
    build_request_model,
    check_ranges,
    hash_input,
    rows_to_array,
)

SERVICE_NAME = "ml-deployment-patterns"
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def load_env_file(path: Optional[str | Path] = None) -> Optional[Path]:
    """Load ``KEY=VALUE`` lines from a ``.env`` file into ``os.environ``.

    Variables already present in the environment win (a real deployment's
    environment must not be overridden by a stray file). The path defaults to
    ``$ENV_FILE`` or ``.env`` in the working directory. Uses python-dotenv
    when installed and a minimal parser otherwise. Returns the loaded path, or
    ``None`` when there is no file.
    """
    target = Path(path) if path is not None else Path(os.environ.get("ENV_FILE", ".env"))
    if not target.is_file():
        return None
    try:
        from dotenv import load_dotenv
    except ImportError:
        for raw in target.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            elif " #" in value:
                value = value.split(" #", 1)[0].rstrip()
            os.environ.setdefault(key, value)
    else:
        load_dotenv(target, override=False)
    return target


@dataclass(frozen=True)
class ShadowRule:
    """Mirror traffic served by ``model:champion`` to ``model:challenger``."""

    model: str
    champion: str
    challenger: str

    def __str__(self) -> str:
        return f"{self.model}:{self.champion}=>{self.challenger}"


_SHADOW_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*:\s*([A-Za-z0-9_.-]+)\s*=>\s*([A-Za-z0-9_.-]+)\s*$")


def parse_shadow_models(spec: Optional[str]) -> List[ShadowRule]:
    """Parse ``"credit:production=>staging, fraud:v3=>v4"`` into rules."""
    rules: List[ShadowRule] = []
    for part in (spec or "").split(","):
        if not part.strip():
            continue
        match = _SHADOW_RE.match(part)
        if not match:
            raise ValueError(
                f"invalid SHADOW_MODELS entry '{part.strip()}': expected <model>:<champion>=><challenger>"
            )
        rules.append(ShadowRule(*match.groups()))
    return rules


def _env_int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = env.get(key, "")
    return int(raw) if str(raw).strip() else default


def _env_float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = env.get(key, "")
    return float(raw) if str(raw).strip() else default


@dataclass
class ServingSettings:
    """Everything the serving core reads from the environment."""

    model_root: str = "models"
    request_log: str = "logs/requests.jsonl"  # empty string disables the log
    request_log_salt: Optional[str] = None
    drift_window: int = 500
    drift_min_samples: int = DEFAULT_MIN_SAMPLES
    psi_threshold: float = 0.25
    range_policy: RangePolicy = field(default_factory=RangePolicy)
    max_batch_size: int = 1000
    shadow_models: str = ""

    @classmethod
    def from_env(
        cls,
        env: Optional[Mapping[str, str]] = None,
        request_log_var: str = "REQUEST_LOG",
        request_log_default: str = "logs/requests.jsonl",
    ) -> "ServingSettings":
        env = os.environ if env is None else env
        return cls(
            model_root=env.get("MODEL_ROOT", "models") or "models",
            request_log=env.get(request_log_var, request_log_default),
            request_log_salt=env.get("REQUEST_LOG_SALT") or None,
            drift_window=_env_int(env, "DRIFT_WINDOW", 500),
            drift_min_samples=_env_int(env, "DRIFT_MIN_SAMPLES", DEFAULT_MIN_SAMPLES),
            psi_threshold=_env_float(env, "PSI_ALERT_THRESHOLD", 0.25),
            range_policy=RangePolicy.parse(
                env.get("INPUT_RANGE_POLICY"), env.get("INPUT_RANGE_MARGIN_STD")
            ),
            max_batch_size=_env_int(env, "MAX_BATCH_SIZE", 1000),
            shadow_models=env.get("SHADOW_MODELS", ""),
        )

    def public(self) -> Dict[str, Any]:
        """Settings safe to show on ``GET /`` (never the salt)."""
        return {
            "model_root": self.model_root,
            "request_log": self.request_log or None,
            "request_log_hmac": bool(self.request_log_salt),
            "drift_window": self.drift_window,
            "drift_min_samples": self.drift_min_samples,
            "psi_alert_threshold": self.psi_threshold,
            "input_range_policy": self.range_policy.mode,
            "input_range_margin_std": self.range_policy.margin_std,
            "max_batch_size": self.max_batch_size,
            "shadow_models": self.shadow_models or None,
        }


# --------------------------------------------------------------------------- #
# Runtime state
# --------------------------------------------------------------------------- #


class RequestLog:
    """Append-only JSON-lines audit log. Inputs are hashed, never stored raw."""

    def __init__(self, path: str, salt: Optional[str] = None) -> None:
        self.path = Path(path) if path else None
        self.salt = salt
        self._lock = threading.Lock()

    def digest(self, payload: Mapping[str, Any]) -> str:
        return hash_input(payload, salt=self.salt)

    def write(self, entry: Dict[str, Any]) -> None:
        if self.path is None:
            return
        line = json.dumps(entry) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line)


class ServingState:
    """Registry, caches, monitors and metrics for one application instance."""

    def __init__(self, backend: Backend, settings: ServingSettings) -> None:
        self.backend = backend
        self.settings = settings
        self.registry = ModelRegistry(root=settings.model_root)
        self.log = RequestLog(settings.request_log, settings.request_log_salt)
        self._request_models: Dict[Tuple[str, str], type] = {}
        self.monitors: Dict[Tuple[str, str], DriftMonitor] = {}
        self._lock = threading.Lock()

        self.metrics = MetricsRegistry()
        self.http_requests = self.metrics.counter(
            "ml_http_requests_total",
            "HTTP requests by route template and status code.",
            ("method", "route", "code"),
        )
        self.http_duration = self.metrics.histogram(
            "ml_http_request_duration_seconds",
            "End-to-end request handling time (validation + inference + logging).",
            ("method", "route"),
            LATENCY_BUCKETS,
        )
        self.inference_latency = self.metrics.histogram(
            "ml_prediction_latency_seconds",
            "Model inference time per call (one row for predict, n rows for batch).",
            ("model", "version", "backend", "endpoint"),
            LATENCY_BUCKETS,
        )
        self.rows = self.metrics.counter(
            "ml_prediction_rows_total",
            "Rows received by the prediction endpoints, by outcome (scored or rejected).",
            ("model", "version", "endpoint", "outcome"),
        )
        self.out_of_range = self.metrics.counter(
            "ml_input_out_of_range_total",
            "Values outside the training range (min/max +/- margin std), per feature.",
            ("model", "version", "feature"),
        )
        self.shadow_rules = parse_shadow_models(settings.shadow_models)
        shadow_labels = ("model", "champion", "challenger")
        self.shadow_predictions = self.metrics.counter(
            "ml_shadow_predictions_total", "Rows scored by a shadow challenger.", shadow_labels
        )
        self.shadow_disagreements = self.metrics.counter(
            "ml_shadow_disagreements_total",
            "Rows where the challenger's label differs from the champion's.",
            shadow_labels,
        )
        self.shadow_diff = self.metrics.histogram(
            "ml_shadow_abs_prob_diff",
            "|champion probability - challenger probability| per shadowed row.",
            shadow_labels,
            PROB_DIFF_BUCKETS,
        )
        self.shadow_errors = self.metrics.counter(
            "ml_shadow_errors_total",
            "Shadow scoring failures (never visible to clients), by reason.",
            ("model", "challenger", "reason"),
        )

    # -- caches ------------------------------------------------------------ #

    def load(self, model: str, version: str) -> Tuple[Any, ModelRecord]:
        """Resolve + load through the registry, mapping failures to HTTP errors."""
        try:
            return self.backend.load(self.registry, model, version)
        except ModelNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ArtifactMissingError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except IntegrityError as exc:
            raise HTTPException(status_code=503, detail=f"integrity check failed: {exc}")
        except RegistryError as exc:
            raise HTTPException(status_code=503, detail=f"model unavailable: {exc}")
        except Exception as exc:  # the artifact passed its hash but cannot be loaded
            raise HTTPException(
                status_code=503,
                detail=f"failed to load {model}/{version}: {type(exc).__name__}: {exc}",
            )

    def request_model(self, record: ModelRecord) -> type:
        key = (record.name, record.version)
        with self._lock:
            if key not in self._request_models:
                self._request_models[key] = build_request_model(record.metadata)
            return self._request_models[key]

    def monitor(self, record: ModelRecord) -> DriftMonitor:
        key = (record.name, record.version)
        with self._lock:
            if key not in self.monitors:
                self.monitors[key] = DriftMonitor(
                    record.metadata,
                    window=self.settings.drift_window,
                    psi_threshold=self.settings.psi_threshold,
                    min_samples=self.settings.drift_min_samples,
                )
            return self.monitors[key]

    def reload(self) -> int:
        count = self.registry.reload()
        with self._lock:
            self._request_models.clear()
            self.monitors.clear()
        return count

    # -- contract ------------------------------------------------------------ #

    def validate(self, record: ModelRecord, payload: Any) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Validate one instance: ``(clean, errors, warnings)``.

        ``errors`` is non-empty when the instance must be refused (contract
        violation, or out-of-range under the ``reject`` policy); ``warnings``
        lists out-of-range fields under the ``warn`` policy.
        """
        if not isinstance(payload, dict):
            return None, [{"field": "<root>", "error": "instance must be a JSON object", "type": "dict_type"}], []
        try:
            validated = self.request_model(record).model_validate(payload)
        except ValidationError as exc:
            return None, format_validation_errors(exc), []
        clean = validated.model_dump()
        issues = check_ranges(clean, record.metadata, self.settings.range_policy)
        for issue in issues:
            self.out_of_range.inc(model=record.name, version=record.version, feature=issue["field"])
        public = [{k: issue[k] for k in ("field", "error", "type")} for issue in issues]
        if issues and self.settings.range_policy.mode == "reject":
            return None, public, []
        return clean, [], public

    def score(self, handle: Any, record: ModelRecord, rows: List[Dict[str, Any]], endpoint: str) -> Tuple[np.ndarray, float]:
        """Run inference on validated rows; returns ``(proba, seconds)``."""
        matrix = rows_to_array(rows, record.metadata, dtype=self.backend.dtype)
        start = time.perf_counter()
        proba = self.backend.predict_proba(handle, matrix)
        elapsed = time.perf_counter() - start
        if not np.all(np.isfinite(proba)):
            raise HTTPException(status_code=500, detail="model returned non-finite probabilities")
        self.inference_latency.observe(
            elapsed, model=record.name, version=record.version, backend=self.backend.name, endpoint=endpoint
        )
        return proba, elapsed

    # -- shadow ------------------------------------------------------------ #

    def shadow_targets(self, record: ModelRecord) -> List[Tuple[ShadowRule, str]]:
        """Challenger refs whose champion resolves to the version just served."""
        targets: List[Tuple[ShadowRule, str]] = []
        for rule in self.shadow_rules:
            if rule.model != record.name:
                continue
            try:
                champion = self.registry.resolve_ref(rule.model, rule.champion)
                challenger = self.registry.resolve_ref(rule.model, rule.challenger)
            except RegistryError:
                self.shadow_errors.inc(model=rule.model, challenger=rule.challenger, reason="unresolvable")
                continue
            if champion == record.version and challenger != record.version:
                targets.append((rule, challenger))
        return targets

    def run_shadow(
        self,
        rule: ShadowRule,
        champion: ModelRecord,
        rows: List[Dict[str, Any]],
        champion_labels: np.ndarray,
        champion_positive: np.ndarray,
        request_id: str,
        endpoint: str,
    ) -> None:
        """Score ``rows`` with the challenger; record metrics + log. Never raises."""
        labels = {"model": champion.name, "champion": champion.version, "challenger": "?"}
        try:
            handle, challenger = self.backend.load(self.registry, rule.model, rule.challenger)
            labels["challenger"] = challenger.version
            request_model = self.request_model(challenger)
            for row in rows:  # the challenger may have a different contract
                request_model.model_validate(row)
            matrix = rows_to_array(rows, challenger.metadata, dtype=self.backend.dtype)
            start = time.perf_counter()
            proba = self.backend.predict_proba(handle, matrix)
            self.inference_latency.observe(
                time.perf_counter() - start,
                model=challenger.name,
                version=challenger.version,
                backend=self.backend.name,
                endpoint="shadow",
            )
            ch_labels, ch_positive, _ = summarize_proba(challenger, proba)
        except ValidationError:
            self.shadow_errors.inc(model=champion.name, challenger=rule.challenger, reason="contract_mismatch")
            return
        except Exception as exc:  # a broken challenger must never affect serving
            self.shadow_errors.inc(model=champion.name, challenger=rule.challenger, reason=type(exc).__name__)
            return

        diffs = np.abs(ch_positive - champion_positive)
        agree = ch_labels == champion_labels
        for diff in diffs:
            self.shadow_diff.observe(float(diff), **labels)
        self.shadow_predictions.inc(len(rows), **labels)
        self.shadow_disagreements.inc(int((~agree).sum()), **labels)
        self.log.write(
            {
                "ts": time.time(),
                "request_id": request_id,
                "event": "shadow",
                "source": endpoint,
                "model": champion.name,
                "champion_version": champion.version,
                "challenger_version": labels["challenger"],
                "input_hashes": [self.log.digest(r) for r in rows],
                "champion_probability": [float(p) for p in champion_positive],
                "challenger_probability": [float(p) for p in ch_positive],
                "abs_prob_diff": [float(d) for d in diffs],
                "agree": [bool(a) for a in agree],
                "backend": self.backend.name,
            }
        )

    def schedule_shadow(
        self,
        background: BackgroundTasks,
        record: ModelRecord,
        rows: List[Dict[str, Any]],
        labels: np.ndarray,
        positive: np.ndarray,
        request_id: str,
        endpoint: str,
    ) -> None:
        for rule, _ in self.shadow_targets(record):
            background.add_task(
                self.run_shadow, rule, record, rows, np.array(labels), np.array(positive), request_id, endpoint
            )


def format_validation_errors(exc: ValidationError) -> List[Dict[str, Any]]:
    """Turn a Pydantic error into a compact, field-named list for the client."""
    details = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        details.append({"field": loc, "error": err.get("msg"), "type": err.get("type")})
    return details


def _prediction(classes: List[int], label: Any, positive: float, proba_row: np.ndarray) -> Dict[str, Any]:
    return {
        "prediction": int(label),
        "probability": float(positive),
        "probabilities": {str(c): float(p) for c, p in zip(classes, proba_row)},
    }


class HealthResponse(BaseModel):
    status: str
    backend: str
    models: int


# --------------------------------------------------------------------------- #
# Application factory
# --------------------------------------------------------------------------- #


def create_app(
    backend: Any,
    settings: Optional[ServingSettings] = None,
    title: Optional[str] = None,
) -> FastAPI:
    """Build the serving application for ``backend`` (instance or ``"sklearn"``/``"onnx"``)."""
    backend = get_backend(backend)
    settings = settings or ServingSettings.from_env()
    state = ServingState(backend, settings)

    app = FastAPI(
        title=title or f"{SERVICE_NAME} ({backend.name})",
        version="2.0.0",
        description="Serve registered models with a metadata-derived contract, integrity "
        "checks, drift monitoring and Prometheus metrics.",
    )
    app.state.serving = state

    @app.middleware("http")
    async def instrument(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        code = "500"
        try:
            response = await call_next(request)
            code = str(response.status_code)
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            route = request.scope.get("route")
            template = getattr(route, "path", "unmatched")
            state.http_requests.inc(method=request.method, route=template, code=code)
            state.http_duration.observe(
                time.perf_counter() - start, method=request.method, route=template
            )

    @app.get("/")
    def root() -> Dict[str, Any]:
        return {
            "service": SERVICE_NAME,
            "backend": backend.name,
            "settings": settings.public(),
            "endpoints": [
                "/health",
                "/models",
                "/models/{model}/{version}/schema",
                "/predict/{model}/{version}",
                "/predict/{model}/{version}/batch",
                "/reload",
                "/metrics",
            ],
        }

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", backend=backend.name, models=len(state.registry.list_models()))

    @app.get("/models")
    def list_models() -> Dict[str, Any]:
        return {
            "models": state.registry.list_models(),
            "aliases": state.registry.aliases(),
            "shadow": [str(rule) for rule in state.shadow_rules],
        }

    @app.get("/models/{model}/{version}/schema")
    def model_schema(model: str, version: str) -> Dict[str, Any]:
        try:
            record = state.registry.resolve(model, version)
        except ModelNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        policy = settings.range_policy
        return {
            "model": record.name,
            "version": record.version,
            "input_schema": state.request_model(record).model_json_schema(),
            "range_policy": {"mode": policy.mode, "margin_std": policy.margin_std},
            "allowed_ranges": {
                name: {"min": low, "max": high}
                for name, (low, high) in allowed_ranges(record.metadata, policy.margin_std).items()
            },
        }

    @app.post("/predict/{model}/{version}")
    def predict(
        model: str,
        version: str,
        request: Request,
        background: BackgroundTasks,
        payload: Dict[str, Any] = Body(...),
    ) -> Dict[str, Any]:
        handle, record = state.load(model, version)  # verifies the artifact hash once, then cached
        clean, errors, warnings = state.validate(record, payload)
        if errors:
            state.rows.inc(model=record.name, version=record.version, endpoint="predict", outcome="rejected")
            raise HTTPException(status_code=422, detail=errors)

        proba, elapsed = state.score(handle, record, [clean], endpoint="predict")
        labels, positive, classes = summarize_proba(record, proba)
        response: Dict[str, Any] = {
            "model": record.name,
            "version": record.version,
            "backend": backend.name,
            **_prediction(classes, labels[0], positive[0], proba[0]),
            "latency_ms": round(elapsed * 1000.0, 3),
        }
        if warnings:
            response["warnings"] = warnings

        state.rows.inc(model=record.name, version=record.version, endpoint="predict", outcome="scored")
        state.monitor(record).observe(clean, latency_ms=elapsed * 1000.0)
        state.log.write(
            {
                "ts": time.time(),
                "request_id": request.state.request_id,
                "event": "predict",
                "model": record.name,
                "version": record.version,
                "requested_version": version,
                "input_hash": state.log.digest(clean),  # raw features are never logged
                "prediction": response["prediction"],
                "probability": response["probability"],
                "out_of_range": [w["field"] for w in warnings],
                "backend": backend.name,
            }
        )
        state.schedule_shadow(
            background, record, [clean], labels, positive, request.state.request_id, "predict"
        )
        return response

    @app.post("/predict/{model}/{version}/batch")
    def predict_batch(
        model: str,
        version: str,
        request: Request,
        background: BackgroundTasks,
        body: Dict[str, Any] = Body(...),
        strict: bool = False,
    ) -> Dict[str, Any]:
        instances = body.get("instances")
        unknown = sorted(set(body) - {"instances"})
        if unknown or not isinstance(instances, list):
            raise HTTPException(
                status_code=422,
                detail=[{"field": "instances", "error": "body must be {\"instances\": [ {...}, ... ]}"
                         + (f"; unknown keys {unknown}" if unknown else ""), "type": "batch_envelope"}],
            )
        if not instances:
            raise HTTPException(
                status_code=422,
                detail=[{"field": "instances", "error": "instances must not be empty", "type": "too_short"}],
            )
        if len(instances) > settings.max_batch_size:
            raise HTTPException(
                status_code=413,
                detail=f"batch of {len(instances)} instances exceeds MAX_BATCH_SIZE={settings.max_batch_size}",
            )

        handle, record = state.load(model, version)
        clean_rows: List[Dict[str, Any]] = []
        clean_index: List[int] = []
        row_warnings: Dict[int, List[Dict[str, Any]]] = {}
        errors: List[Dict[str, Any]] = []
        for index, instance in enumerate(instances):
            clean, problems, warnings = state.validate(record, instance)
            if problems:
                errors.append({"index": index, "errors": problems})
                continue
            clean_rows.append(clean)
            clean_index.append(index)
            if warnings:
                row_warnings[index] = warnings

        state.rows.inc(len(errors), model=record.name, version=record.version, endpoint="batch", outcome="rejected")
        if errors and strict:
            raise HTTPException(status_code=422, detail={"n_rejected": len(errors), "errors": errors})

        predictions: List[Dict[str, Any]] = []
        elapsed = 0.0
        if clean_rows:
            proba, elapsed = state.score(handle, record, clean_rows, endpoint="batch")
            labels, positive, classes = summarize_proba(record, proba)
            for j, index in enumerate(clean_index):
                item = {"index": index, **_prediction(classes, labels[j], positive[j], proba[j])}
                if index in row_warnings:
                    item["warnings"] = row_warnings[index]
                predictions.append(item)
            state.rows.inc(len(clean_rows), model=record.name, version=record.version, endpoint="batch", outcome="scored")
            state.monitor(record).observe_many(clean_rows, latency_ms=elapsed * 1000.0)
            state.log.write(
                {
                    "ts": time.time(),
                    "request_id": request.state.request_id,
                    "event": "batch",
                    "model": record.name,
                    "version": record.version,
                    "requested_version": version,
                    "rows": len(instances),
                    "scored": len(clean_rows),
                    "rejected": len(errors),
                    "input_hashes": [state.log.digest(r) for r in clean_rows],
                    "backend": backend.name,
                }
            )
            state.schedule_shadow(
                background, record, clean_rows, labels, positive, request.state.request_id, "batch"
            )

        return {
            "model": record.name,
            "version": record.version,
            "backend": backend.name,
            "n_instances": len(instances),
            "n_scored": len(predictions),
            "n_rejected": len(errors),
            "latency_ms": round(elapsed * 1000.0, 3),
            "predictions": predictions,
            "errors": errors,
        }

    @app.post("/reload")
    def reload() -> Dict[str, Any]:
        count = state.reload()
        return {"status": "reloaded", "versions": count}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return prometheus_exposition(state.monitors, state.metrics)

    @app.exception_handler(RegistryError)
    async def registry_error(_: Request, exc: RegistryError) -> JSONResponse:
        status = 404 if isinstance(exc, ModelNotFoundError) else 503
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    return app


def run_server(app: FastAPI, port_var: str, default_port: int) -> None:
    """``uvicorn.run`` with host/port from ``API_HOST`` and ``port_var``."""
    import uvicorn

    host = os.environ.get("API_HOST", "0.0.0.0")
    port = _env_int(os.environ, port_var, default_port)
    uvicorn.run(app, host=host, port=port)
