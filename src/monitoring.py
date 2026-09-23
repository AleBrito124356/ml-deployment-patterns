"""Drift monitoring (PSI) and a dependency-free Prometheus exposition.

Drift
-----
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

Sampling noise matters: with ``k`` bins and ``n`` live samples drawn from the
*same* distribution, PSI is roughly ``(k - 1) / n`` on average. With 10 bins
that is 0.30 at n=30 (a false "significant" alert from noise alone), 0.045
at n=200 and 0.018 at n=500. Hence ``DEFAULT_MIN_SAMPLES = 200``: below it a
feature reports ``insufficient_data`` instead of a PSI.

Metrics
-------
``Counter``, ``Histogram`` and ``MetricsRegistry`` implement the small subset
of the Prometheus text format this service needs (labels, cumulative
``_bucket``/``_sum``/``_count`` histograms, label-value escaping), so
``/metrics`` needs no client library. ``parse_exposition`` reads the format
back, which the tests and the demo use to assert on real scrape output.
"""

from __future__ import annotations

import math
import re
import threading
from collections import deque
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# PSI interpretation thresholds (the industry-standard cut points).
PSI_NO_SHIFT = 0.10
PSI_SIGNIFICANT = 0.25
DEFAULT_MIN_SAMPLES = 200

# Latency buckets in seconds: 0.25 ms .. 2.5 s.
LATENCY_BUCKETS: Tuple[float, ...] = (
    0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5,
)
# Buckets for |p_champion - p_challenger| in shadow mode.
PROB_DIFF_BUCKETS: Tuple[float, ...] = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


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
        min_samples: int = DEFAULT_MIN_SAMPLES,
    ) -> None:
        self.name = metadata["name"]
        self.version = metadata["version"]
        self.features: List[str] = [f["name"] for f in metadata["features"]]
        self.reference: Dict[str, Any] = dict(metadata.get("reference_distributions", {}))
        self.window = window
        self.psi_threshold = psi_threshold
        # A window smaller than min_samples could never report a PSI.
        self.min_samples = min(min_samples, window)
        self._buffers: Dict[str, Deque[float]] = {
            f: deque(maxlen=window) for f in self.features
        }
        self.n_predictions = 0
        self.last_latency_ms = 0.0
        self._lock = threading.Lock()

    def observe(self, payload: Mapping[str, Any], latency_ms: Optional[float] = None) -> None:
        """Record one served request into the rolling window."""
        self.observe_many([payload], latency_ms=latency_ms)

    def observe_many(
        self, payloads: Iterable[Mapping[str, Any]], latency_ms: Optional[float] = None
    ) -> None:
        """Record several served rows (e.g. one batch request) into the window."""
        with self._lock:
            if latency_ms is not None:
                self.last_latency_ms = float(latency_ms)
            for payload in payloads:
                self.n_predictions += 1
                for feature in self.features:
                    value = payload.get(feature)
                    if value is None:
                        continue
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(number):
                        self._buffers[feature].append(number)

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


# --------------------------------------------------------------------------- #
# Prometheus primitives
# --------------------------------------------------------------------------- #

_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")


def escape_label_value(value: Any) -> str:
    """Escape a label value per the Prometheus text format (\\, \" and newline)."""
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _fmt(value: float) -> str:
    value = float(value)
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    if math.isnan(value):
        return "NaN"
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return repr(round(value, 9))


def _labels(pairs: Sequence[Tuple[str, Any]]) -> str:
    if not pairs:
        return ""
    body = ",".join(f'{k}="{escape_label_value(v)}"' for k, v in pairs)
    return "{" + body + "}"


class _Metric:
    kind = "untyped"

    def __init__(self, name: str, documentation: str, labelnames: Sequence[str]) -> None:
        if not _NAME_RE.match(name):
            raise ValueError(f"invalid metric name {name!r}")
        self.name = name
        self.documentation = documentation
        self.labelnames = tuple(labelnames)
        self._lock = threading.Lock()

    def _key(self, labels: Mapping[str, Any]) -> Tuple[str, ...]:
        extra = set(labels) - set(self.labelnames)
        missing = set(self.labelnames) - set(labels)
        if extra or missing:
            raise ValueError(
                f"{self.name}: labels must be exactly {self.labelnames}, got {sorted(labels)}"
            )
        return tuple(str(labels[n]) for n in self.labelnames)

    def header(self) -> List[str]:
        return [f"# HELP {self.name} {self.documentation}", f"# TYPE {self.name} {self.kind}"]


class Counter(_Metric):
    """Monotonic counter with labels."""

    kind = "counter"

    def __init__(self, name: str, documentation: str, labelnames: Sequence[str] = ()) -> None:
        super().__init__(name, documentation, labelnames)
        self._values: Dict[Tuple[str, ...], float] = {}

    def inc(self, amount: float = 1.0, **labels: Any) -> None:
        if amount < 0:
            raise ValueError("counters can only increase")
        key = self._key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def value(self, **labels: Any) -> float:
        with self._lock:
            return self._values.get(self._key(labels), 0.0)

    def render(self) -> List[str]:
        lines = self.header()
        with self._lock:
            items = sorted(self._values.items())
        for key, value in items:
            lines.append(f"{self.name}{_labels(list(zip(self.labelnames, key)))} {_fmt(value)}")
        return lines


class Histogram(_Metric):
    """Cumulative histogram rendered as ``_bucket`` / ``_sum`` / ``_count``."""

    kind = "histogram"

    def __init__(
        self,
        name: str,
        documentation: str,
        labelnames: Sequence[str] = (),
        buckets: Sequence[float] = LATENCY_BUCKETS,
    ) -> None:
        super().__init__(name, documentation, labelnames)
        if "le" in self.labelnames:
            raise ValueError("'le' is reserved for histogram buckets")
        self.buckets = tuple(sorted(float(b) for b in buckets))
        self._counts: Dict[Tuple[str, ...], List[int]] = {}
        self._sums: Dict[Tuple[str, ...], float] = {}
        self._totals: Dict[Tuple[str, ...], int] = {}

    def observe(self, value: float, **labels: Any) -> None:
        key = self._key(labels)
        value = float(value)
        with self._lock:
            counts = self._counts.setdefault(key, [0] * len(self.buckets))
            for i, bound in enumerate(self.buckets):
                if value <= bound:
                    counts[i] += 1
                    break
            self._sums[key] = self._sums.get(key, 0.0) + value
            self._totals[key] = self._totals.get(key, 0) + 1

    def count(self, **labels: Any) -> int:
        with self._lock:
            return self._totals.get(self._key(labels), 0)

    def sum(self, **labels: Any) -> float:
        with self._lock:
            return self._sums.get(self._key(labels), 0.0)

    def render(self) -> List[str]:
        lines = self.header()
        with self._lock:
            keys = sorted(self._totals)
            snapshot = {k: (list(self._counts[k]), self._sums[k], self._totals[k]) for k in keys}
        for key in keys:
            counts, total_sum, total = snapshot[key]
            base = list(zip(self.labelnames, key))
            cumulative = 0
            for bound, n in zip(self.buckets, counts):
                cumulative += n
                lines.append(f"{self.name}_bucket{_labels(base + [('le', _fmt(bound))])} {cumulative}")
            lines.append(f"{self.name}_bucket{_labels(base + [('le', '+Inf')])} {total}")
            lines.append(f"{self.name}_sum{_labels(base)} {_fmt(total_sum)}")
            lines.append(f"{self.name}_count{_labels(base)} {total}")
        return lines


class MetricsRegistry:
    """Holds metrics in registration order and renders them together."""

    def __init__(self) -> None:
        self._metrics: Dict[str, _Metric] = {}

    def _register(self, metric: _Metric) -> Any:
        if metric.name in self._metrics:
            raise ValueError(f"metric {metric.name} already registered")
        self._metrics[metric.name] = metric
        return metric

    def counter(self, name: str, documentation: str, labelnames: Sequence[str] = ()) -> Counter:
        return self._register(Counter(name, documentation, labelnames))

    def histogram(
        self,
        name: str,
        documentation: str,
        labelnames: Sequence[str] = (),
        buckets: Sequence[float] = LATENCY_BUCKETS,
    ) -> Histogram:
        return self._register(Histogram(name, documentation, labelnames, buckets))

    def render(self) -> str:
        lines: List[str] = []
        for metric in self._metrics.values():
            lines.extend(metric.render())
        return "\n".join(lines) + "\n" if lines else ""


def prometheus_exposition(
    monitors: Mapping[Tuple[str, str], DriftMonitor],
    registry: Optional[MetricsRegistry] = None,
) -> str:
    """Render drift monitors (and optional request/latency metrics) as Prometheus text."""
    lines: List[str] = []
    items = list(monitors.items())
    snapshots = {key: mon.snapshot() for key, mon in items}

    def lbl(*pairs: Tuple[str, Any]) -> str:
        return _labels(list(pairs))

    lines.append("# HELP ml_model_info Registered model served by this process.")
    lines.append("# TYPE ml_model_info gauge")
    for (name, version), _ in items:
        lines.append(f"ml_model_info{lbl(('model', name), ('version', version))} 1")

    lines.append("# HELP ml_predictions_total Predictions served since start (or last reload).")
    lines.append("# TYPE ml_predictions_total counter")
    for (name, version), mon in items:
        lines.append(
            f"ml_predictions_total{lbl(('model', name), ('version', version))} {mon.n_predictions}"
        )

    lines.append("# HELP ml_feature_psi Population Stability Index vs training reference.")
    lines.append("# TYPE ml_feature_psi gauge")
    for (name, version), _ in items:
        for feature, info in snapshots[(name, version)].items():
            if info["psi"] is None:
                continue
            lines.append(
                f"ml_feature_psi{lbl(('model', name), ('version', version), ('feature', feature))} "
                f"{_fmt(info['psi'])}"
            )

    lines.append("# HELP ml_feature_samples Samples in the rolling window per feature.")
    lines.append("# TYPE ml_feature_samples gauge")
    for (name, version), _ in items:
        for feature, info in snapshots[(name, version)].items():
            lines.append(
                f"ml_feature_samples{lbl(('model', name), ('version', version), ('feature', feature))} "
                f"{info['samples']}"
            )

    lines.append("# HELP ml_feature_drift_alert 1 when feature PSI exceeds threshold.")
    lines.append("# TYPE ml_feature_drift_alert gauge")
    for (name, version), _ in items:
        for feature, info in snapshots[(name, version)].items():
            lines.append(
                f"ml_feature_drift_alert{lbl(('model', name), ('version', version), ('feature', feature))} "
                f"{1 if info['alert'] else 0}"
            )

    lines.append("# HELP ml_features_in_drift Number of features currently over threshold.")
    lines.append("# TYPE ml_features_in_drift gauge")
    for (name, version), _ in items:
        in_drift = sum(1 for v in snapshots[(name, version)].values() if v["alert"])
        lines.append(f"ml_features_in_drift{lbl(('model', name), ('version', version))} {in_drift}")

    text = "\n".join(lines) + "\n"
    if registry is not None:
        text += registry.render()
    return text


# --------------------------------------------------------------------------- #
# Reading the format back (tests, demo, ad-hoc checks)
# --------------------------------------------------------------------------- #

_SAMPLE_RE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(.*)\})?\s+(\S+)$')
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def _unescape(value: str) -> str:
    out, i = [], 0
    while i < len(value):
        ch = value[i]
        if ch == "\\" and i + 1 < len(value):
            nxt = value[i + 1]
            out.append({"n": "\n", "\\": "\\", '"': '"'}.get(nxt, nxt))
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_exposition(text: str) -> List[Tuple[str, Dict[str, str], float]]:
    """Parse Prometheus text format into ``(name, labels, value)`` samples."""
    samples: List[Tuple[str, Dict[str, str], float]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE_RE.match(line)
        if not match:
            raise ValueError(f"unparseable metrics line: {raw!r}")
        name, _, body, value = match.groups()
        labels = {k: _unescape(v) for k, v in _LABEL_RE.findall(body or "")}
        samples.append((name, labels, float(value.replace("+Inf", "inf").replace("-Inf", "-inf"))))
    return samples


def find_samples(
    samples: Sequence[Tuple[str, Dict[str, str], float]], name: str, **labels: str
) -> List[Tuple[Dict[str, str], float]]:
    """Samples called ``name`` whose labels include every ``labels`` pair."""
    return [
        (lab, value)
        for (n, lab, value) in samples
        if n == name and all(lab.get(k) == str(v) for k, v in labels.items())
    ]
