"""Latency shootout: joblib server vs ONNX server.

Fires schema-valid payloads at both servers under up to three load profiles
and reports p50/p95/p99, request throughput and row throughput as a markdown
table:

* ``sequential``  one request at a time (pure per-request latency),
* ``concurrent``  ``--concurrency`` requests in flight (queueing under load),
* ``batch``       sequential calls to ``/predict/.../batch`` with
  ``--batch-size`` rows each (only when ``--batch-size`` > 0).

The payload is built from the model's feature means (from metadata) so it is
always schema-valid.

Both servers must be running, e.g.::

    MODEL_ROOT=models uvicorn src.serve_fastapi:app --port 8000
    MODEL_ROOT=models uvicorn src.serve_onnx:app   --port 8001

Then::

    python -m src.benchmark --requests 500 --concurrency 16 --batch-size 256

Read the concurrent row with care: a single uvicorn worker runs sync
endpoints in a thread pool, and CPU-bound inference holds the GIL, so more
in-flight requests mostly means longer queues, not more throughput. Scale
with ``--workers`` (or ``WEB_CONCURRENCY``) and with the batch endpoint.
Numbers are machine-dependent: report your own, do not trust anyone else's.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import httpx
import numpy as np

from src.registry import ModelRegistry

PROFILES = ("sequential", "concurrent", "batch")


def build_payload(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """A schema-valid payload from feature means (ints cast to int)."""
    payload: Dict[str, Any] = {}
    for feature in metadata["features"]:
        mean = float(feature["mean"])
        payload[feature["name"]] = int(round(mean)) if feature["dtype"].startswith("int") else mean
    return payload


def percentiles(latencies: List[float]) -> Dict[str, float]:
    if not latencies:
        return {"p50": float("nan"), "p95": float("nan"), "p99": float("nan"), "mean": float("nan")}
    arr = np.asarray(latencies, dtype=float)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(np.mean(arr)),
    }


async def _one(client: httpx.AsyncClient, url: str, payload: Dict[str, Any]) -> float:
    start = time.perf_counter()
    resp = await client.post(url, json=payload)
    resp.raise_for_status()
    return (time.perf_counter() - start) * 1000.0


def _finish(latencies: List[float], n: int, wall: float, rows_per_request: int) -> Dict[str, float]:
    result = percentiles(latencies)
    result["throughput_rps"] = n / wall if wall > 0 else float("nan")
    result["rows_per_s"] = result["throughput_rps"] * rows_per_request
    result["rows_per_request"] = rows_per_request
    return result


async def run_sequential(
    client: httpx.AsyncClient, url: str, payload: Dict[str, Any], n: int, rows_per_request: int = 1
) -> Dict[str, float]:
    latencies: List[float] = []
    wall_start = time.perf_counter()
    for _ in range(n):
        latencies.append(await _one(client, url, payload))
    return _finish(latencies, n, time.perf_counter() - wall_start, rows_per_request)


async def run_concurrent(
    client: httpx.AsyncClient, url: str, payload: Dict[str, Any], n: int, concurrency: int
) -> Dict[str, float]:
    semaphore = asyncio.Semaphore(concurrency)
    latencies: List[float] = []

    async def worker() -> None:
        async with semaphore:
            latencies.append(await _one(client, url, payload))

    wall_start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(n)))
    return _finish(latencies, n, time.perf_counter() - wall_start, 1)


async def warmup(client: httpx.AsyncClient, url: str, payload: Dict[str, Any], n: int = 20) -> None:
    for _ in range(n):
        await _one(client, url, payload)


async def benchmark_target(
    name: str,
    base_url: str,
    path: str,
    payload: Dict[str, Any],
    requests: int,
    concurrency: int,
    batch_size: int = 0,
) -> Optional[Dict[str, Dict[str, float]]]:
    url = base_url.rstrip("/") + path
    results: Dict[str, Dict[str, float]] = {}
    limits = httpx.Limits(max_connections=max(concurrency, 1), max_keepalive_connections=max(concurrency, 1))
    async with httpx.AsyncClient(timeout=60.0, limits=limits) as client:
        try:
            await warmup(client, url, payload)
        except httpx.HTTPError as exc:
            print(f"  [{name}] not usable at {url}: {exc}")
            return None
        print(f"  [{name}] sequential x{requests} ...")
        results["sequential"] = await run_sequential(client, url, payload, requests)
        print(f"  [{name}] concurrent x{requests} (c={concurrency}) ...")
        results["concurrent"] = await run_concurrent(client, url, payload, requests, concurrency)
        if batch_size > 0:
            batch_url = url + "/batch"
            batch_payload = {"instances": [payload] * batch_size}
            n_batches = max(10, requests // 10)
            await warmup(client, batch_url, batch_payload, n=3)
            print(f"  [{name}] batch x{n_batches} ({batch_size} rows each) ...")
            results["batch"] = await run_sequential(
                client, batch_url, batch_payload, n_batches, rows_per_request=batch_size
            )
    return results


def render_markdown(results: Dict[str, Dict[str, Dict[str, float]]], meta: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"# Latency benchmark: {meta['model']}_{meta['version']}")
    lines.append("")
    lines.append(
        f"- requests: {meta['requests']}  concurrency: {meta['concurrency']}  "
        f"batch size: {meta.get('batch_size') or 'off'}"
    )
    lines.append("- payload: feature means from metadata")
    lines.append("- latencies in milliseconds per HTTP request, client-side, machine-dependent")
    lines.append(
        "- one uvicorn worker per server unless stated otherwise: the concurrent row "
        "shows queueing, not scaling"
    )
    lines.append("")
    lines.append("| backend | profile | p50 | p95 | p99 | mean | requests/s | rows/s |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for backend, profiles in results.items():
        for profile in PROFILES:
            if profile not in profiles:
                continue
            r = profiles[profile]
            label = profile
            if profile == "concurrent":
                label = f"concurrent c={meta['concurrency']}"
            elif profile == "batch":
                label = f"batch x{int(r['rows_per_request'])}"
            lines.append(
                f"| {backend} | {label} | {r['p50']:.2f} | {r['p95']:.2f} | "
                f"{r['p99']:.2f} | {r['mean']:.2f} | {r['throughput_rps']:.0f} | {r['rows_per_s']:.0f} |"
            )
    lines.append("")
    return "\n".join(lines)


async def _main_async(args) -> int:
    registry = ModelRegistry(root=args.root)
    record = registry.resolve(args.model, args.version)
    payload = build_payload(record.metadata)
    path = f"/predict/{record.name}/{args.version}"

    targets = {"joblib": args.joblib_url, "onnx": args.onnx_url}
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name, base_url in targets.items():
        if not base_url:
            continue
        print(f"Benchmarking {name} at {base_url} ...")
        outcome = await benchmark_target(
            name, base_url, path, payload, args.requests, args.concurrency, args.batch_size
        )
        if outcome is not None:
            results[name] = outcome

    if not results:
        print("\nNo servers responded. Start the servers first (see module docstring).")
        return 1

    meta = {
        "model": record.name,
        "version": record.version,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "batch_size": args.batch_size,
    }
    markdown = render_markdown(results, meta)
    print("\n" + markdown)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark joblib vs ONNX serving latency.")
    parser.add_argument("--root", default="models")
    parser.add_argument("--model", default="credit")
    parser.add_argument("--version", default="latest", help="version or alias to hit")
    parser.add_argument("--joblib-url", default="http://localhost:8000", help="'' to skip")
    parser.add_argument("--onnx-url", default="http://localhost:8001", help="'' to skip")
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument(
        "--batch-size", type=int, default=0, help="rows per /batch request; 0 skips the batch profile"
    )
    parser.add_argument("--out", default="results/benchmark.md")
    args = parser.parse_args(argv)
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    sys.exit(main())
