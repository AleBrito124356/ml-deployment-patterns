"""Prometheus primitives: histogram semantics, escaping, round-trip parsing."""

import pytest

from src.monitoring import (
    DriftMonitor,
    MetricsRegistry,
    escape_label_value,
    find_samples,
    parse_exposition,
    prometheus_exposition,
)

METADATA = {
    "name": "credit",
    "version": "v1",
    "features": [{"name": "age"}],
    "reference_distributions": {"age": {"bin_edges": [0.0, 1.0, 2.0], "ref_freqs": [0.5, 0.5]}},
}


def test_histogram_is_cumulative_with_sum_and_count():
    registry = MetricsRegistry()
    hist = registry.histogram("demo_seconds", "demo", ("route",), buckets=(0.1, 0.5, 1.0))
    for value in (0.05, 0.2, 0.2, 0.7, 3.0):
        hist.observe(value, route="/x")
    samples = parse_exposition(registry.render())
    buckets = {lab["le"]: v for lab, v in find_samples(samples, "demo_seconds_bucket", route="/x")}
    assert buckets == {"0.1": 1, "0.5": 3, "1": 4, "+Inf": 5}
    assert find_samples(samples, "demo_seconds_count", route="/x")[0][1] == 5
    assert find_samples(samples, "demo_seconds_sum", route="/x")[0][1] == pytest.approx(4.15)
    assert hist.count(route="/x") == 5


def test_counter_rejects_negative_and_wrong_labels():
    registry = MetricsRegistry()
    counter = registry.counter("demo_total", "demo", ("code",))
    counter.inc(code="200")
    counter.inc(2, code="200")
    assert counter.value(code="200") == 3
    with pytest.raises(ValueError):
        counter.inc(-1, code="200")
    with pytest.raises(ValueError):
        counter.inc(route="/x")
    with pytest.raises(ValueError):
        registry.counter("demo_total", "again")


def test_label_values_are_escaped_and_round_trip():
    registry = MetricsRegistry()
    counter = registry.counter("demo_total", "demo", ("feature",))
    nasty = 'a"b\\c\nd'
    counter.inc(feature=nasty)
    text = registry.render()
    assert escape_label_value(nasty) == 'a\\"b\\\\c\\nd'
    assert 'feature="a\\"b\\\\c\\nd"' in text
    ((labels, value),) = find_samples(parse_exposition(text), "demo_total")
    assert labels["feature"] == nasty and value == 1


def test_exposition_parses_and_includes_drift_gauges():
    monitor = DriftMonitor(METADATA, window=50, min_samples=10)
    for i in range(20):
        monitor.observe({"age": 0.5 if i % 2 else 1.5})
    monitor.observe({"age": float("nan")})  # non-finite values never enter the window
    samples = parse_exposition(prometheus_exposition({("credit", "v1"): monitor}, MetricsRegistry()))
    assert find_samples(samples, "ml_feature_samples", feature="age")[0][1] == 20
    assert find_samples(samples, "ml_feature_psi", feature="age")[0][1] == pytest.approx(0.0, abs=1e-9)
    assert find_samples(samples, "ml_predictions_total")[0][1] == 21


def test_small_windows_report_insufficient_data():
    monitor = DriftMonitor(METADATA)  # default min_samples=200
    for _ in range(199):
        monitor.observe({"age": 0.5})
    assert monitor.snapshot()["age"]["status"] == "insufficient_data"
    monitor.observe({"age": 0.5})
    assert monitor.snapshot()["age"]["status"] == "significant_shift"
