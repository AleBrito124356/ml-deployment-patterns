"""Drift monitoring with the Population Stability Index.

At training time we store, per feature, a set of bin edges (deciles) and the
reference proportion of data in each bin (see ``train_demo.py`` ->
``reference_distributions`` in metadata). At serving time each request's
feature values go into a rolling window. PSI compares the *live* bin
proportions against the *reference* proportions:

    PSI = sum( (live_i - ref_i) * ln(live_i / ref_i) )

Rule of thumb (finance-industry heritage):

    PSI < 0.10          no significant shift
    0.10 <= PSI < 0.25  moderate shift, investigate
    PSI >= 0.25         significant shift, likely retrain

``prometheus_exposition`` renders the numbers in the text format Prometheus
scrapes, so ``/metrics`` needs no client library.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Any, Deque, Dict, List, Mapping, Optional, Tuple

import numpy as np

# PSI interpretation thresholds (the industry-standard cut points).
PSI_NO_SHIFT = 0.10
PSI_SIGNIFICANT = 0.25


def population_stability_index(
    ref_freqs: Any, live_freqs: Any, eps: float = 1e-6
) -> float:
    """PSI between two discrete distributions given as per-bin proportions.

    Both inputs are clipped away from zero (empty live bins are common on small
    windows) and renormalized so the result is a proper divergence. Identical
    distributions return ~0.
    """
    ref = np.clip(np.asarray(ref_freqs, dtype=float), eps, None)
    live = np.clip(np.asarray(live_freqs, dtype=float), eps, None)
    if ref.shape != live.shape:
        raise ValueError(
            f"ref/live bin count mismatch: {ref.shape} vs {live.shape}"
        )
    ref = ref / ref.sum()
    live = live / live.sum()
    return float(np.sum((live - ref) * np.log(live / ref)))


def live_bin_edges(bin_edges: Any) -> np.ndarray:
    """Open the outer edges to +/- inf so out-of-range live values are counted.

    Reference proportions were computed on the training range; at serving time
    a value beyond that range is exactly the drift we want to catch, so it must
    land in the first/last bin rather than being dropped.
    """
    edges = np.array(bin_edges, dtype=float)
    if edges.size < 2:
        raise ValueError("need at least two bin edges")
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def bucket_freqs(values: Any, bin_edges: Any) -> np.ndarray:
    """Proportion of ``values`` falling in each bin defined by ``bin_edges``."""
    edges = live_bin_edges(bin_edges)
    counts, _ = np.histogram(np.asarray(values, dtype=float), bins=edges)
    total = counts.sum()
    if total == 0:
        return np.zeros(counts.shape[0], dtype=float)
    return counts / total


def interpret_psi(psi: float) -> str:
    """Map a PSI value to one of three human-readable statuses."""
    if psi < PSI_NO_SHIFT:
        return "no_shift"
    if psi < PSI_SIGNIFICANT:
        return "moderate_shift"
    return "significant_shift"


class DriftMonitor:
    """Thread-safe rolling-window drift tracker for one model version."""

    def __init__(
        self,
        metadata: Mapping[str, Any],
        window: int = 500,
        psi_threshold: float = PSI_SIGNIFICANT,
        min_samples: int = 30,
    ) -> None:
        self.name = metadata["name"]
        self.version = metadata["version"]
        self.features: List[str] = [f["name"] for f in metadata["features"]]
        self.reference: Dict[str, Any] = dict(metadata.get("reference_distributions", {}))
        self.window = window
        self.psi_threshold = psi_threshold
        self.min_samples = min_samples
        self._buffers: Dict[str, Deque[float]] = {
            f: deque(maxlen=window) for f in self.features
        }
        self.n_predictions = 0
        self.last_latency_ms = 0.0
        self._lock = threading.Lock()

    def observe(self, payload: Mapping[str, Any], latency_ms: Optional[float] = None) -> None:
        """Record one served request into the rolling window."""
        with self._lock:
            self.n_predictions += 1
            if latency_ms is not None:
                self.last_latency_ms = float(latency_ms)
            for feature in self.features:
                value = payload.get(feature)
                if value is None:
                    continue
                try:
                    self._buffers[feature].append(float(value))
                except (TypeError, ValueError):
                    continue

    def feature_psi(self, feature: str) -> Optional[float]:
        """PSI for one feature, or ``None`` if the window is too small."""
        reference = self.reference.get(feature)
        if not reference:
            return None
        with self._lock:
            values = list(self._buffers[feature])
        if len(values) < self.min_samples:
            return None
        live = bucket_freqs(values, reference["bin_edges"])
        return population_stability_index(reference["ref_freqs"], live)

    def sample_count(self, feature: str) -> int:
        with self._lock:
            return len(self._buffers[feature])

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        """Per-feature PSI, sample count and status for reports and metrics."""
        result: Dict[str, Dict[str, Any]] = {}
        for feature in self.features:
            psi = self.feature_psi(feature)
            result[feature] = {
                "psi": psi,
                "samples": self.sample_count(feature),
                "status": interpret_psi(psi) if psi is not None else "insufficient_data",
                "alert": bool(psi is not None and psi >= self.psi_threshold),
            }
        return result

    def features_in_drift(self) -> int:
        return sum(1 for v in self.snapshot().values() if v["alert"])


def _fmt(value: float) -> str:
    return repr(round(float(value), 6))


def prometheus_exposition(monitors: Mapping[Tuple[str, str], DriftMonitor]) -> str:
    """Render every monitor's metrics in Prometheus text exposition format."""
    lines: List[str] = []

    lines.append("# HELP ml_model_info Registered model served by this process.")
    lines.append("# TYPE ml_model_info gauge")
    for (name, version), mon in monitors.items():
        lines.append(f'ml_model_info{{model="{name}",version="{version}"}} 1')

    lines.append("# HELP ml_predictions_total Predictions served since start.")
    lines.append("# TYPE ml_predictions_total counter")
    for (name, version), mon in monitors.items():
        lines.append(
            f'ml_predictions_total{{model="{name}",version="{version}"}} {mon.n_predictions}'
        )

    lines.append("# HELP ml_prediction_latency_ms Last observed prediction latency.")
    lines.append("# TYPE ml_prediction_latency_ms gauge")
    for (name, version), mon in monitors.items():
        lines.append(
            f'ml_prediction_latency_ms{{model="{name}",version="{version}"}} '
            f"{_fmt(mon.last_latency_ms)}"
        )

    lines.append("# HELP ml_feature_psi Population Stability Index vs training reference.")
    lines.append("# TYPE ml_feature_psi gauge")
    for (name, version), mon in monitors.items():
        for feature, info in mon.snapshot().items():
            if info["psi"] is None:
                continue
            lines.append(
                f'ml_feature_psi{{model="{name}",version="{version}",feature="{feature}"}} '
                f"{_fmt(info['psi'])}"
            )

    lines.append("# HELP ml_feature_samples Samples in the rolling window per feature.")
    lines.append("# TYPE ml_feature_samples gauge")
    for (name, version), mon in monitors.items():
        for feature in mon.features:
            lines.append(
                f'ml_feature_samples{{model="{name}",version="{version}",feature="{feature}"}} '
                f"{mon.sample_count(feature)}"
            )

    lines.append("# HELP ml_feature_drift_alert 1 when feature PSI exceeds threshold.")
    lines.append("# TYPE ml_feature_drift_alert gauge")
    for (name, version), mon in monitors.items():
        for feature, info in mon.snapshot().items():
            lines.append(
                f'ml_feature_drift_alert{{model="{name}",version="{version}",feature="{feature}"}} '
                f"{1 if info['alert'] else 0}"
            )

    lines.append("# HELP ml_features_in_drift Number of features currently over threshold.")
    lines.append("# TYPE ml_features_in_drift gauge")
    for (name, version), mon in monitors.items():
        lines.append(
            f'ml_features_in_drift{{model="{name}",version="{version}"}} '
            f"{mon.features_in_drift()}"
        )

    return "\n".join(lines) + "\n"
